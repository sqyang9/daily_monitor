"""Market data fetcher & CSV cache (yfinance + CBOE/01 liquidity cache merge)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from . import config

NY_TZ = ZoneInfo("America/New_York")
YAHOO_CHART_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


@dataclass
class MarketData:
    series: Dict[str, pd.Series] = field(default_factory=dict)
    last_dates: Dict[str, Optional[str]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _normalize_series(s: pd.Series) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime(s.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    out = pd.Series(pd.to_numeric(s.values, errors="coerce"), index=idx, dtype="float64")
    out = out[out.index.notna()]
    out = out.dropna()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _cache_path(ticker: str, cache_dir: Path = config.MARKET_CACHE_DIR) -> Path:
    return cache_dir / f"{config.safe_ticker_name(ticker)}.csv"


def _read_cache(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype="float64")
    try:
        df = pd.read_csv(path)
        if df.empty or "date" not in df.columns or "value" not in df.columns:
            return pd.Series(dtype="float64")
        s = pd.Series(df["value"].values, index=pd.to_datetime(df["date"], errors="coerce"))
        return _normalize_series(s)
    except Exception:
        return pd.Series(dtype="float64")


def _write_cache(path: Path, s: pd.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _normalize_series(s)
    df = pd.DataFrame({"date": clean.index.strftime("%Y-%m-%d"), "value": clean.values})
    df.to_csv(path, index=False)


def last_completed_ny_close_date(now_utc: Optional[datetime] = None) -> pd.Timestamp:
    """Return the latest NY calendar date whose 16:00 ET regular market session has closed.

    - At 12:00 Beijing Time in winter (23:00 EST same NY day), 23:00 >= 16:10 -> that NY day IS closed.
    - At 23:55 Beijing Time (10:55 EST next NY day, market open intraday), 10:55 < 16:10 -> cap at prior NY day.
    """
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    ny_now = ref.astimezone(NY_TZ)
    if (ny_now.hour, ny_now.minute) < (16, 10):
        cutoff_d: date = ny_now.date() - timedelta(days=1)
    else:
        cutoff_d = ny_now.date()
    return pd.Timestamp(cutoff_d)


def extract_adjusted_close_from_df(hist: pd.DataFrame) -> pd.Series:
    """Extract adjusted close series without dropping a completed bar whose Adj Close is still NaN pre-midnight ET."""
    if hist is None or hist.empty:
        return pd.Series(dtype="float64")

    close_col = hist["Close"] if "Close" in hist.columns else hist.iloc[:, 0]
    if isinstance(close_col, pd.DataFrame):
        close_col = close_col.iloc[:, 0]
    close = pd.to_numeric(close_col, errors="coerce")

    if "Adj Close" in hist.columns:
        adj_col = hist["Adj Close"]
        if isinstance(adj_col, pd.DataFrame):
            adj_col = adj_col.iloc[:, 0]
        adj = pd.to_numeric(adj_col, errors="coerce")
        ratio = (adj / close.replace(0.0, np.nan)).ffill().fillna(1.0)
        merged = adj.where(adj.notna() & (adj > 0), close * ratio)
    else:
        merged = close

    return _normalize_series(merged)


def parse_yahoo_v8_payload(
    payload: Dict[str, Any],
    max_close_dt: Optional[pd.Timestamp] = None,
    apply_ny_cutoff: bool = True,
) -> pd.Series:
    """Parse Yahoo v8 chart JSON, bridging unsettled pre-midnight ETF close from `meta.regularMarketPrice`."""
    chart_res = (payload or {}).get("chart", {}).get("result") or []
    if not chart_res:
        return pd.Series(dtype="float64")
    res0 = chart_res[0]
    timestamps = res0.get("timestamp") or []
    quotes = (res0.get("indicators", {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    adj_list = ((res0.get("indicators", {}).get("adjclose") or [{}])[0]).get("adjclose") or []

    rows: Dict[pd.Timestamp, float] = {}
    last_ratio = 1.0
    for idx_i, ts in enumerate(timestamps):
        c_val = closes[idx_i] if idx_i < len(closes) else None
        a_val = adj_list[idx_i] if idx_i < len(adj_list) else None
        if c_val is None or not np.isfinite(float(c_val)) or float(c_val) <= 0:
            continue
        c_f = float(c_val)
        dt_ny = pd.Timestamp(datetime.fromtimestamp(int(ts), tz=NY_TZ).date())
        if apply_ny_cutoff and max_close_dt is not None and dt_ny > max_close_dt:
            continue
        if a_val is not None and np.isfinite(float(a_val)) and float(a_val) > 0:
            a_f = float(a_val)
            last_ratio = a_f / c_f
        else:
            a_f = c_f * last_ratio
        rows[dt_ny] = a_f

    # Pre-midnight EST guard (e.g. 12:00 Beijing Time = 23:00 EST in winter):
    # If regular session closed (meta_dt <= max_close_dt) but Yahoo hasn't rolled ETF candle into timestamp[] yet
    meta = res0.get("meta") or {}
    rm_price = meta.get("regularMarketPrice")
    rm_time = meta.get("regularMarketTime")
    if rm_price is not None and rm_time is not None:
        try:
            rm_p = float(rm_price)
            rm_ny = datetime.fromtimestamp(int(rm_time), tz=NY_TZ)
            rm_dt = pd.Timestamp(rm_ny.date())
            is_closed_bar = (not apply_ny_cutoff) or (
                max_close_dt is not None and rm_dt <= max_close_dt and (rm_ny.hour, rm_ny.minute) >= (15, 55)
            )
            if rm_p > 0 and is_closed_bar and rm_dt not in rows:
                rows[rm_dt] = rm_p * last_ratio
        except Exception:
            pass

    if not rows:
        return pd.Series(dtype="float64")
    s = pd.Series(rows, dtype="float64").sort_index()
    return _normalize_series(s)


def _fetch_yahoo_v8_recent(
    ticker: str,
    max_close_dt: pd.Timestamp,
    apply_ny_cutoff: bool = True,
) -> pd.Series:
    enc = quote(ticker, safe="")
    for host in YAHOO_CHART_HOSTS:
        url = f"{host}/v8/finance/chart/{enc}?range=1mo&interval=1d&includeAdjustedClose=true"
        try:
            resp = requests.get(url, headers=_HTTP_HEADERS, timeout=15)
            if resp.status_code == 200:
                s = parse_yahoo_v8_payload(resp.json(), max_close_dt=max_close_dt, apply_ny_cutoff=apply_ny_cutoff)
                if not s.empty:
                    return s
        except Exception:
            continue
    return pd.Series(dtype="float64")


def _fetch_yf_ticker(
    ticker: str,
    start_date: str,
    now_utc: Optional[datetime] = None,
) -> pd.Series:
    import yfinance as yf  # local import so offline/unit tests stay fast

    max_close_dt = last_completed_ny_close_date(now_utc)
    apply_ny_cutoff = not ticker.endswith("=X")

    s_yf = pd.Series(dtype="float64")
    try:
        hist = yf.Ticker(ticker).history(start=start_date, auto_adjust=False, actions=False)
        s_yf = extract_adjusted_close_from_df(hist)
        if apply_ny_cutoff and not s_yf.empty:
            s_yf = s_yf[s_yf.index <= max_close_dt]
    except Exception:
        s_yf = pd.Series(dtype="float64")

    # Supplement recent 1mo via direct Yahoo v8 chart if yfinance is empty or lags max_close_dt (e.g. winter 23:00 EST ETF delay)
    if s_yf.empty or (apply_ny_cutoff and s_yf.index.max() < max_close_dt):
        s_v8 = _fetch_yahoo_v8_recent(ticker, max_close_dt=max_close_dt, apply_ny_cutoff=apply_ny_cutoff)
        if not s_v8.empty:
            s_yf = _merge_newer(s_yf, s_v8) if not s_yf.empty else s_v8

    return _normalize_series(s_yf)


def _merge_newer(base: pd.Series, supplement: pd.Series) -> pd.Series:
    base_clean = _normalize_series(base)
    supp_clean = _normalize_series(supplement)
    if supp_clean.empty:
        return base_clean
    if base_clean.empty:
        return supp_clean
    last_base = base_clean.index.max()
    newer = supp_clean[supp_clean.index > last_base]
    if newer.empty:
        return base_clean
    combined = pd.concat([base_clean, newer])
    return _normalize_series(combined)


def _load_cboe_csv(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype="float64")
    try:
        df = pd.read_csv(path)
        if df.empty or "date" not in df.columns or "value" not in df.columns:
            return pd.Series(dtype="float64")
        return _normalize_series(pd.Series(df["value"].values, index=pd.to_datetime(df["date"], errors="coerce")))
    except Exception:
        return pd.Series(dtype="float64")


def _load_latest_liq_vix(project_root: Path) -> pd.Series:
    outputs_dir = project_root / "01_liquidity_monitor" / "outputs"
    if not outputs_dir.exists():
        return pd.Series(dtype="float64")
    candidates = sorted(outputs_dir.glob("reports_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for rep in candidates:
        panel_path = rep / "data" / "data_panel.csv"
        if panel_path.exists():
            try:
                df = pd.read_csv(panel_path, index_col=0)
                if "VIX" in df.columns:
                    return _normalize_series(df["VIX"])
            except Exception:
                continue
    return pd.Series(dtype="float64")


def fetch_market(
    offline: bool = False,
    tickers: Optional[List[str]] = None,
    cache_dir: Path = config.MARKET_CACHE_DIR,
    project_root: Path = config.PROJECT_ROOT,
) -> MarketData:
    """Fetch or load cached market series, merging newer CBOE/01 caches for VIX/VVIX/SKEW."""
    tickers = list(tickers or config.MARKET_TICKERS)
    cache_dir.mkdir(parents=True, exist_ok=True)
    result = MarketData()

    for ticker in tickers:
        cpath = _cache_path(ticker, cache_dir)
        cached = _read_cache(cpath)

        if offline:
            if cached.empty:
                result.warnings.append(f"market_cache_missing:{ticker}")
            series = cached
        else:
            if cached.empty:
                start_str = config.MARKET_START_DATE
            else:
                start_dt = cached.index.max() - timedelta(days=config.MARKET_INCREMENTAL_OVERLAP_DAYS)
                start_str = start_dt.strftime("%Y-%m-%d")
            try:
                fresh = _fetch_yf_ticker(ticker, start_str)
                if fresh.empty:
                    result.warnings.append(f"yfinance_empty:{ticker}")
                    series = cached
                else:
                    if cached.empty:
                        series = fresh
                    else:
                        combined = pd.concat([cached, fresh])
                        series = _normalize_series(combined)
                    _write_cache(cpath, series)
            except Exception as exc:
                result.warnings.append(f"yfinance_failed:{ticker}:{type(exc).__name__}")
                series = cached

        result.series[ticker] = series

    # Merge 02 CBOE caches if newer for ^VVIX and ^SKEW
    opt_cache = project_root / "02_option_risk" / "cache" / "data"
    if "^VVIX" in result.series:
        vvix_cboe = _load_cboe_csv(opt_cache / "vvix_cboe.csv")
        result.series["^VVIX"] = _merge_newer(result.series["^VVIX"], vvix_cboe)
    if "^SKEW" in result.series:
        skew_cboe = _load_cboe_csv(opt_cache / "skew_cboe.csv")
        result.series["^SKEW"] = _merge_newer(result.series["^SKEW"], skew_cboe)
    if "^VIX" in result.series:
        liq_vix = _load_latest_liq_vix(project_root)
        result.series["^VIX"] = _merge_newer(result.series["^VIX"], liq_vix)

    # Safety bridge: if ^GSPC advanced to a new completed NY trading day while SPY still lagged by 1 day,
    # synthesize SPY's latest close from ^GSPC's daily return so the master NY trading calendar never freezes.
    spy_s = result.series.get("SPY", pd.Series(dtype="float64"))
    gspc_s = result.series.get("^GSPC", pd.Series(dtype="float64"))
    if not spy_s.empty and len(gspc_s) >= 2 and gspc_s.index.max() > spy_s.index.max():
        spy_last_dt = spy_s.index.max()
        newer_gspc = gspc_s[gspc_s.index > spy_last_dt]
        if spy_last_dt in gspc_s.index and len(newer_gspc) <= 3:
            base_gspc = float(gspc_s.at[spy_last_dt])
            base_spy = float(spy_s.at[spy_last_dt])
            if base_gspc > 0 and base_spy > 0:
                bridged = pd.Series(
                    {dt: base_spy * (float(val) / base_gspc) for dt, val in newer_gspc.items()},
                    dtype="float64",
                )
                result.series["SPY"] = _merge_newer(spy_s, bridged)
                if not offline:
                    _write_cache(_cache_path("SPY", cache_dir), result.series["SPY"])
                result.warnings.append(f"spy_bridged_from_gspc:{newer_gspc.index.max().strftime('%Y-%m-%d')}")

    # Keep long-cycle 1990+ GSPC/VIX caches topped up automatically when online
    if not offline:
        lc_dir = config.MONITOR_DIR / "cache" / "long_cycle"
        if lc_dir.exists():
            for sym, fn in (("^GSPC", "GSPC_1990.csv"), ("^VIX", "VIX_1990.csv")):
                cur_s = result.series.get(sym, pd.Series(dtype="float64"))
                lc_p = lc_dir / fn
                if not cur_s.empty and lc_p.exists():
                    lc_old = _read_cache(lc_p)
                    if not lc_old.empty and cur_s.index.max() > lc_old.index.max():
                        _write_cache(lc_p, _merge_newer(lc_old, cur_s))

    for ticker, s in result.series.items():
        result.last_dates[ticker] = s.index.max().strftime("%Y-%m-%d") if not s.empty else None

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Market cache refresher")
    parser.add_argument("--refresh", action="store_true", help="Online incremental refresh via yfinance")
    parser.add_argument("--offline", action="store_true", help="Read cache only")
    args = parser.parse_args()

    offline = args.offline and not args.refresh
    md = fetch_market(offline=offline)
    print(f"Fetched {len(md.series)} tickers (offline={offline}):")
    for t in config.MARKET_TICKERS:
        s = md.series.get(t, pd.Series(dtype="float64"))
        last_dt = md.last_dates.get(t) or "MISSING"
        first_dt = s.index.min().strftime("%Y-%m-%d") if not s.empty else "MISSING"
        print(f"  {t:10s}  n={len(s):5d}  {first_dt} .. {last_dt}")
    if md.warnings:
        print("Warnings:")
        for w in md.warnings:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
