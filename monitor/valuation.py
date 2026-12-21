"""Phase 3: Native Forward P/E, Implied Forward EPS, ERP & Long-Cycle Shiller CAPE module.

Integrates the methodology & historical anchor data from `05_forwardPE跟踪` and
`06_forward_pe_ERP-valuation`:
- Reconstructs strictly causal daily Forward P/E, Implied Forward EPS (and 63d EPS revision momentum),
  and Forward ERP Proxy (`100 / Forward_PE - DGS10` & Real ERP vs `DFII10`) for SPY, QQQ, SMH, IWM.
- Supports online incremental anchor refresh (SSGA official FY1 P/E for SPY + constituent weighted
  harmonic Forward P/E via yfinance for SMH/QQQ + optional sync via `FORWARD_PE_OUTPUT_DIR` env var).
- Builds strictly causal 1990-present daily S&P 500 Shiller CAPE & Excess CAPE Yield (shifting monthly
  Shiller earnings base by 1 month to prevent intra-month lookahead) to power 2000 & 2008 replays.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from . import config

VAL_DATA_DIR = config.MONITOR_DIR / "data" / "valuation"
VAL_CACHE_DIR = config.MONITOR_DIR / "cache" / "valuation"
LONG_CYCLE_CACHE_DIR = config.MONITOR_DIR / "cache" / "long_cycle"
LIVE_ANCHORS_PATH = VAL_CACHE_DIR / "live_anchors.csv"
_ext_val_env = os.environ.get("FORWARD_PE_OUTPUT_DIR", "").strip()
EXTERNAL_VAL_OUTPUT: Optional[Path] = Path(_ext_val_env) if _ext_val_env else None

Tracked_VAL_ETFS: Tuple[str, ...] = ("SPY", "QQQ", "SMH", "IWM")

# Official VanEck SMH weights & Nasdaq-100 top weights (matching 05_forwardPE跟踪/etf_forward_pe.mjs)
SMH_WEIGHTS: Dict[str, float] = {
    "NVDA": 22.34, "TSM": 9.41, "AVGO": 5.93, "MU": 5.40, "AMD": 5.30,
    "ASML": 5.20, "AMAT": 4.62, "LRCX": 4.42, "ADI": 4.40, "TXN": 4.39,
    "MRVL": 4.35, "KLAC": 4.06, "INTC": 4.01, "QCOM": 3.84, "CDNS": 2.11,
    "SNPS": 1.89, "TER": 1.37, "MPWR": 1.34, "NXPI": 1.08, "ARM": 0.96,
}

QQQ_TOP_WEIGHTS: Dict[str, float] = {
    "AAPL": 8.90, "NVDA": 8.50, "MSFT": 7.90, "AMZN": 5.40, "AVGO": 4.60,
    "META": 3.80, "TSLA": 3.50, "GOOGL": 2.80, "GOOG": 2.70, "COST": 2.60,
    "NFLX": 2.30, "AMD": 1.90, "TMUS": 1.70, "CSCO": 1.50, "LIN": 1.40,
    "PEP": 1.35, "ISRG": 1.30, "ADBE": 1.25, "QCOM": 1.20, "TXN": 1.15,
}

ERP_ZONES: List[Tuple[Optional[float], str]] = [
    (0.0, "极端预警 (<0%)"),
    (0.5, "溢价很低 (0–0.5%)"),
    (1.5, "溢价偏低 (0.5–1.5%)"),
    (None, "溢价正常 (≥1.5%)"),
]


@dataclass
class ValuationBundle:
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)  # SPY_FPE, QQQ_FPE, SMH_FPE, SPY_ERP, QQQ_ERP, SPY_REAL_ERP, *_FEPS_63D, CAPE, ECY
    current: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # per-ticker summary & percentiles
    cape_current: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def classify_erp_zone(erp_pp: Optional[float]) -> str:
    if erp_pp is None or pd.isna(erp_pp):
        return "暂缺"
    val = float(erp_pp)
    for ceiling, label in ERP_ZONES:
        if ceiling is None or val < ceiling:
            return label
    return ERP_ZONES[-1][1]


def _normalize_series(s: Optional[pd.Series]) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime(s.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = pd.Series(pd.to_numeric(s.values, errors="coerce"), index=idx.normalize(), dtype="float64")
    out = out[out.index.notna()].dropna()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _fetch_ssga_spy_fy1_pe() -> Optional[Tuple[str, float]]:
    """Fetch official SPY FY1 Forward P/E from State Street Global Advisors page."""
    url = "https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    idx = resp.text.find("Fund Characteristics")
    if idx < 0:
        return None
    sec = resp.text[idx : idx + 35000]
    m_pe = re.search(r"Price/Earnings Ratio FY1[\s\S]*?<td class=\"data\">\s*([0-9,.]+)", sec, re.I)
    if not m_pe:
        return None
    pe = float(m_pe.group(1).replace(",", ""))
    if pe <= 0 or pe > 120:
        return None
    m_dt = re.search(r'class="date"[^>]*>\s*as of\s+([^<]+)', sec, re.I)
    if m_dt:
        try:
            dt_str = pd.to_datetime(m_dt.group(1).strip()).strftime("%Y-%m-%d")
        except Exception:
            dt_str = datetime.now().strftime("%Y-%m-%d")
    else:
        dt_str = datetime.now().strftime("%Y-%m-%d")
    return dt_str, round(pe, 4)


def _fetch_harmonic_fpe_yf(weights: Dict[str, float]) -> Optional[Tuple[float, float]]:
    """Compute weighted harmonic Forward P/E across constituent weights via yfinance fast quote info."""
    import yfinance as yf

    covered_w = 0.0
    inv_pe_sum = 0.0
    total_w = sum(weights.values())
    for sym, w in weights.items():
        try:
            info = yf.Ticker(sym).info
            fpe = info.get("forwardPE")
            if fpe is not None and isinstance(fpe, (int, float)) and 1.0 < float(fpe) < 300.0:
                covered_w += w
                inv_pe_sum += w / float(fpe)
        except Exception:
            continue
    if total_w <= 0 or covered_w / total_w < 0.55 or inv_pe_sum <= 0:
        return None
    harmonic_pe = covered_w / inv_pe_sum
    return round(harmonic_pe, 4), round(covered_w / total_w * 100.0, 1)


def _load_anchor_series(
    ticker: str,
    price_series: pd.Series,
    data_dir: Path = VAL_DATA_DIR,
    live_path: Path = LIVE_ANCHORS_PATH,
) -> pd.DataFrame:
    """Merge seed anchors, point-in-time observations, optional external output, and local live anchors."""
    rows: List[Tuple[pd.Timestamp, float, Optional[float], str]] = []

    def _ingest_anchor_csv(p: Path) -> None:
        if not p.exists():
            return
        try:
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                dt = pd.to_datetime(r.get("date") or r.get("as_of"), errors="coerce")
                fpe = pd.to_numeric(r.get("forward_pe"), errors="coerce")
                feps = pd.to_numeric(r.get("implied_forward_eps"), errors="coerce")
                if pd.notna(dt) and pd.notna(fpe) and float(fpe) > 0:
                    rows.append((dt.normalize(), float(fpe), None if pd.isna(feps) else float(feps), str(r.get("source_type", "anchor"))))
        except Exception:
            pass

    _ingest_anchor_csv(data_dir / f"{ticker}_etf_forward_pe_anchors.csv")

    # Optional automatic sync with external FORWARD_PE_OUTPUT_DIR if configured and readable
    if EXTERNAL_VAL_OUTPUT is not None:
        try:
            ext_p = EXTERNAL_VAL_OUTPUT / f"{ticker}_etf_forward_pe_anchors.csv"
            if ext_p.exists():
                _ingest_anchor_csv(ext_p)
        except Exception:
            pass

    # Merge observations log
    for obs_p in (data_dir / "etf_forward_pe_observations.csv", live_path):
        if not obs_p.exists():
            continue
        try:
            df = pd.read_csv(obs_p)
            sub = df[df["ticker"].astype(str) == ticker]
            for _, r in sub.iterrows():
                dt = pd.to_datetime(r.get("as_of") or r.get("date"), errors="coerce")
                fpe = pd.to_numeric(r.get("forward_pe"), errors="coerce")
                if pd.notna(dt) and pd.notna(fpe) and float(fpe) > 0:
                    rows.append((dt.normalize(), float(fpe), None, str(r.get("method", "live"))))
        except Exception:
            pass

    if not rows:
        return pd.DataFrame(columns=["forward_pe", "implied_eps", "source_type"])

    adf = pd.DataFrame(rows, columns=["date", "forward_pe", "implied_eps", "source_type"])
    adf = adf.sort_values("date").drop_duplicates(subset=["date"], keep="last").set_index("date")

    # Fill missing implied_eps using nearest prior/equal close price / forward_pe
    if not price_series.empty:
        union_px = price_series.reindex(price_series.index.union(adf.index)).sort_index().ffill()
        px_at_anchor = union_px.reindex(adf.index)
        calc_eps = px_at_anchor / adf["forward_pe"]
        adf["implied_eps"] = adf["implied_eps"].where(adf["implied_eps"].notna() & (adf["implied_eps"] > 0), calc_eps)

    return adf.dropna(subset=["forward_pe", "implied_eps"])


def refresh_live_anchors(
    asof_date: str,
    offline: bool = True,
    live_path: Path = LIVE_ANCHORS_PATH,
) -> List[str]:
    """Incrementally refresh SPY (SSGA) and SMH/QQQ (Yahoo harmonic) Forward P/E anchors at most once per 2 days."""
    warnings: List[str] = []
    if offline:
        return warnings

    live_path.parent.mkdir(parents=True, exist_ok=True)
    asof_ts = pd.Timestamp(asof_date).normalize()
    existing_df = pd.read_csv(live_path) if live_path.exists() else pd.DataFrame(columns=["as_of", "ticker", "forward_pe", "method"])

    def _is_fresh(tkr: str, max_age_days: int = 2) -> bool:
        if existing_df.empty:
            return False
        sub = existing_df[existing_df["ticker"].astype(str) == tkr]
        if sub.empty:
            return False
        last_dt = pd.to_datetime(sub["as_of"], errors="coerce").max()
        if pd.isna(last_dt):
            return False
        age = (asof_ts - last_dt.normalize()).days
        # Negative age = future-dated anchor (Beijing stamp); never fresh.
        return 0 <= age <= max_age_days

    new_rows: List[Dict[str, Any]] = []

    if not _is_fresh("SPY", max_age_days=0):
        try:
            spy_res = _fetch_ssga_spy_fy1_pe()
            if spy_res:
                new_rows.append({"as_of": spy_res[0], "ticker": "SPY", "forward_pe": spy_res[1], "method": "ssga_fy1_live"})
        except Exception as exc:
            warnings.append(f"val_spy_live_skip:{type(exc).__name__}")

    # Refresh SMH & QQQ constituent harmonic P/E weekly / every 3 days to stay fast and avoid Yahoo rate limits
    for tkr, w_map in (("SMH", SMH_WEIGHTS), ("QQQ", QQQ_TOP_WEIGHTS)):
        if not _is_fresh(tkr, max_age_days=3):
            try:
                h_res = _fetch_harmonic_fpe_yf(w_map)
                if h_res:
                    new_rows.append(
                        {"as_of": asof_ts.strftime("%Y-%m-%d"), "ticker": tkr, "forward_pe": h_res[0], "method": f"yf_harmonic_{h_res[1]}pct"}
                    )
            except Exception as exc:
                warnings.append(f"val_{tkr.lower()}_live_skip:{type(exc).__name__}")

    if new_rows:
        merged = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
        merged = merged.drop_duplicates(subset=["as_of", "ticker"], keep="last").sort_values(["as_of", "ticker"])
        merged.to_csv(live_path, index=False)

    return warnings


def build_causal_shiller_cape(
    gspc_daily: pd.Series,
    dgs10_daily: pd.Series,
    dfii10_daily: Optional[pd.Series] = None,
    shiller_csv: Path = VAL_DATA_DIR / "sp500_shiller_raw.csv",
) -> Tuple[pd.Series, pd.Series]:
    """Construct strictly causal daily S&P 500 CAPE & Excess CAPE Yield (ECY) from 1990 to present.

    Shifts monthly Shiller 10Y real earnings base (`SP500 / PE10`) forward by 1 month-end so day `t`
    only uses prior completed month's CPI/earnings anchor, scaled by daily `GSPC[t]`.
    """
    if gspc_daily.empty or not shiller_csv.exists():
        empty = pd.Series(dtype="float64", index=gspc_daily.index)
        return empty, empty

    try:
        df = pd.read_csv(shiller_csv)
        df["dt"] = pd.to_datetime(df["Date"], errors="coerce")
        df["sp"] = pd.to_numeric(df["SP500"], errors="coerce")
        df["pe10"] = pd.to_numeric(df["PE10"], errors="coerce")
        df["cpi"] = pd.to_numeric(df["Consumer Price Index"], errors="coerce")
        df = df.dropna(subset=["dt", "sp", "pe10"]).sort_values("dt")
        df = df[(df["sp"] > 0) & (df["pe10"] > 0) & (df["dt"] >= "1985-01-01")]
    except Exception:
        empty = pd.Series(dtype="float64", index=gspc_daily.index)
        return empty, empty

    # Effective visibility date = end of that month + 1 day (strictly causal: month M used in month M+1)
    df["avail_dt"] = (df["dt"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).dt.normalize()
    df["denom_10y"] = df["sp"] / df["pe10"]
    df["cpi_yoy"] = df["cpi"].pct_change(12) * 100.0
    monthly = df.set_index("avail_dt")[["denom_10y", "cpi_yoy"]]
    monthly = monthly[~monthly.index.duplicated(keep="last")].sort_index()

    cal = gspc_daily.index
    union_idx = cal.union(monthly.index).sort_values()
    denom_daily = monthly["denom_10y"].reindex(union_idx).ffill().reindex(cal)
    cpi_yoy_daily = monthly["cpi_yoy"].reindex(union_idx).ffill().reindex(cal)

    daily_cape = gspc_daily / denom_daily.replace(0.0, np.nan)

    dgs10_al = dgs10_daily.reindex(cal.union(dgs10_daily.index)).sort_index().ffill(limit=10).reindex(cal) if not dgs10_daily.empty else pd.Series(np.nan, index=cal)
    if dfii10_daily is not None and not dfii10_daily.empty:
        dfii_al = dfii10_daily.reindex(cal.union(dfii10_daily.index)).sort_index().ffill(limit=10).reindex(cal)
    else:
        dfii_al = pd.Series(np.nan, index=cal)

    # Real 10Y yield: prefer TIPS DFII10 (2003+), fallback to DGS10 - trailing CPI YoY (1990-2002)
    real_10y = dfii_al.where(dfii_al.notna(), dgs10_al - cpi_yoy_daily.fillna(2.5))
    ecy = (100.0 / daily_cape.replace(0.0, np.nan)) - real_10y
    return daily_cape, ecy


def build_valuation_bundle(
    calendar: pd.DatetimeIndex,
    prices: Dict[str, pd.Series],
    fred_panel: pd.DataFrame,
    asof_date: str,
    offline: bool = True,
    data_dir: Path = VAL_DATA_DIR,
    live_path: Path = LIVE_ANCHORS_PATH,
) -> ValuationBundle:
    """Assemble causal daily Forward P/E, Implied Forward EPS revisions, ERP, and Shiller CAPE on NY trading calendar."""
    vb = ValuationBundle()
    vb.warnings.extend(refresh_live_anchors(asof_date=asof_date, offline=offline, live_path=live_path))

    out_df = pd.DataFrame(index=calendar, dtype="float64")

    dgs10_raw = _normalize_series(fred_panel["dgs10"]) if ("dgs10" in fred_panel.columns) else pd.Series(dtype="float64")
    dfii10_raw = _normalize_series(fred_panel["dfii10"]) if ("dfii10" in fred_panel.columns) else pd.Series(dtype="float64")
    dgs10 = dgs10_raw.reindex(calendar.union(dgs10_raw.index)).sort_index().ffill(limit=10).reindex(calendar) if not dgs10_raw.empty else pd.Series(np.nan, index=calendar)
    dfii10 = dfii10_raw.reindex(calendar.union(dfii10_raw.index)).sort_index().ffill(limit=10).reindex(calendar) if not dfii10_raw.empty else pd.Series(np.nan, index=calendar)
    out_df["DGS10"] = dgs10
    out_df["DFII10"] = dfii10

    for tkr in Tracked_VAL_ETFS:
        px = _normalize_series(prices.get(tkr)).reindex(calendar).ffill(limit=5)
        if px.dropna().empty:
            continue
        adf = _load_anchor_series(tkr, px, data_dir=data_dir, live_path=live_path)
        if adf.empty:
            continue

        # Strictly causal carried-forward implied_eps. No bfill and no
        # interpolation: pre-first-anchor history is NaN, charts use the
        # same causal series as scoring (deep_audit valuation lookahead).
        # Anchors dated after the calendar end are not yet visible.
        adf = adf[adf.index <= calendar[-1]]
        if adf.empty:
            continue
        union_idx = calendar.union(adf.index).sort_values()
        eps_causal = adf["implied_eps"].reindex(union_idx).ffill().reindex(calendar)
        eps_interp = eps_causal

        fpe_causal = px / eps_causal.replace(0.0, np.nan)
        fpe_chart = px / eps_interp.replace(0.0, np.nan)

        out_df[f"{tkr}_FPE"] = fpe_causal
        out_df[f"{tkr}_FPE_CHART"] = fpe_chart
        out_df[f"{tkr}_FEPS"] = eps_causal
        out_df[f"{tkr}_FEPS_63D"] = eps_causal.pct_change(63, fill_method=None) * 100.0

        if tkr in ("SPY", "QQQ"):
            out_df[f"{tkr}_ERP"] = (100.0 / fpe_causal.replace(0.0, np.nan)) - dgs10
            out_df[f"{tkr}_ERP_CHART"] = (100.0 / fpe_chart.replace(0.0, np.nan)) - dgs10
            out_df[f"{tkr}_REAL_ERP"] = (100.0 / fpe_causal.replace(0.0, np.nan)) - dfii10

        valid_fpe = fpe_causal.dropna()
        if not valid_fpe.empty:
            cur_fpe = float(valid_fpe.iloc[-1])
            pct_5y = float((valid_fpe <= cur_fpe).mean() * 100.0)
            feps_63 = out_df[f"{tkr}_FEPS_63D"].dropna()
            erp_s = out_df[f"{tkr}_ERP"].dropna() if f"{tkr}_ERP" in out_df.columns else pd.Series(dtype="float64")
            cur_erp = float(erp_s.iloc[-1]) if not erp_s.empty else None
            erp_pct = float((erp_s <= cur_erp).mean() * 100.0) if (cur_erp is not None and len(erp_s) > 20) else None
            anchor_age = int((calendar[-1] - adf.index[-1]).days)
            anchor_stale = anchor_age < 0 or anchor_age > config.VALUATION_ANCHOR_MAX_AGE_DAYS
            if anchor_stale:
                vb.warnings.append(f"val_anchor_stale:{tkr}:{anchor_age}d")
            subset_note = None
            if tkr == "QQQ":
                subset_note = f"前20大成分子集（权重合计{sum(QQQ_TOP_WEIGHTS.values()):.1f}%），非全成分"
            elif tkr == "SMH":
                subset_note = f"前20大成分子集（权重合计{sum(SMH_WEIGHTS.values()):.1f}%），非全成分"
            vb.current[tkr] = {
                "ticker": tkr,
                "anchor_age_days": anchor_age,
                "anchor_stale": anchor_stale,
                "subset_note": subset_note,
                "date": valid_fpe.index[-1].strftime("%Y-%m-%d"),
                "forward_pe": round(cur_fpe, 2),
                "fpe_5y_pct": round(pct_5y, 1),
                "implied_eps": round(float(eps_causal.dropna().iloc[-1]), 2),
                "feps_63d_chg": round(float(feps_63.iloc[-1]), 2) if not feps_63.empty else None,
                "erp_pp": round(cur_erp, 2) if cur_erp is not None else None,
                "erp_5y_pct": round(erp_pct, 1) if erp_pct is not None else None,
                "erp_zone": classify_erp_zone(cur_erp) if cur_erp is not None else None,
                "last_anchor_date": adf.index[-1].strftime("%Y-%m-%d"),
                "anchor_count": int(len(adf)),
            }

    # Long-cycle Shiller CAPE & Excess CAPE Yield on NY trading calendar
    gspc = _normalize_series(prices.get("SPX") if "SPX" in prices else prices.get("^GSPC"))
    if gspc.empty and "SPY" in prices:
        gspc = _normalize_series(prices["SPY"]) * 10.0
    gspc_cal = gspc.reindex(calendar).ffill(limit=5)
    cape_s, ecy_s = build_causal_shiller_cape(gspc_cal, dgs10_raw, dfii10_raw, shiller_csv=data_dir / "sp500_shiller_raw.csv")
    out_df["CAPE"] = cape_s
    out_df["ECY"] = ecy_s

    if not cape_s.dropna().empty:
        c_now = float(cape_s.dropna().iloc[-1])
        e_now = float(ecy_s.dropna().iloc[-1]) if not ecy_s.dropna().empty else None
        vb.cape_current = {
            "cape": round(c_now, 2),
            "cape_pct_since_2010": round(float((cape_s.dropna() <= c_now).mean() * 100.0), 1),
            "ecy_pp": round(e_now, 2) if e_now is not None else None,
        }

    vb.daily = out_df
    return vb
