"""Native FRED macro/liquidity fetcher with incremental CSV cache & LSI computation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from . import config

FRED_CACHE_DIR = config.MONITOR_DIR / "cache" / "fred"
FRED_START_DATE = "2010-01-01"
FRED_INCREMENTAL_OVERLAP_DAYS = 21

FRED_SERIES: Dict[str, str] = {
    "walcl": "WALCL",          # Fed total assets (millions USD, weekly)
    "rrp": "RRPONTSYD",        # Overnight RRP (billions USD, daily)
    "tga": "D2WLTGAL",         # Treasury General Account (millions USD, weekly)
    "reserves": "WRESBAL",     # Bank reserves (millions USD, weekly)
    "sofr": "SOFR",            # Secured Overnight Financing Rate (%, daily)
    "iorb": "IORB",            # Interest on Reserve Balances (%, daily)
    "hy_oas": "BAMLH0A0HYM2",  # ICE BofA US High Yield OAS (%, daily)
    # Phase 3: Valuation rates, granular credit quality & long-cycle financial conditions
    "dgs10": "DGS10",          # 10-Year Treasury Constant Maturity Rate (%, daily, 1990+)
    "dfii10": "DFII10",        # 10-Year TIPS Real Yield (%, daily, 2003+)
    "t10y2y": "T10Y2Y",        # 10Y-2Y Treasury Yield Spread (%, daily, 1990+)
    "nfci": "NFCI",            # Chicago Fed National Financial Conditions Index (weekly, 1990+)
    "baa10y": "BAA10Y",        # Moody's Baa Corporate Bond Spread over 10Y (%, daily, 1990+)
    "aaa10y": "AAA10Y",        # Moody's Aaa Corporate Bond Spread over 10Y (%, daily, 1990+)
    "ig_oas": "BAMLC0A0CM",    # ICE BofA US Corporate IG OAS (%, daily)
    "ccc_oas": "BAMLH0A3HYC",  # ICE BofA US HY CCC & Lower OAS (%, daily)
    "bb_oas": "BAMLH0A1HYBB",  # ICE BofA US HY BB OAS (%, daily)
}

FRED_SERIES_START: Dict[str, str] = {
    "dgs10": "1990-01-01",
    "dfii10": "2003-01-01",
    "t10y2y": "1990-01-01",
    "nfci": "1990-01-01",
    "baa10y": "1990-01-01",
    "aaa10y": "1990-01-01",
}


@dataclass
class FredData:
    series: Dict[str, pd.Series] = field(default_factory=dict)
    lsi_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    last_dates: Dict[str, Optional[str]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _get_fred_api_key(project_root: Path = config.PROJECT_ROOT) -> Optional[str]:
    env_key = os.environ.get("FRED_API_KEY", "").strip().strip('"').strip("'")
    if env_key:
        return env_key
    for path in (
        project_root / ".env",
        project_root / "01_liquidity_monitor" / ".env",
        project_root / "02_option_risk" / ".env",
    ):
        if path.exists():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if line.startswith("FRED_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


def _normalize(s: pd.Series) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime(s.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = pd.Series(pd.to_numeric(s.values, errors="coerce"), index=idx.normalize(), dtype="float64")
    out = out[out.index.notna()].dropna()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _read_cache(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype="float64")
    try:
        df = pd.read_csv(path)
        if df.empty or "date" not in df.columns or "value" not in df.columns:
            return pd.Series(dtype="float64")
        return _normalize(pd.Series(df["value"].values, index=pd.to_datetime(df["date"], errors="coerce")))
    except Exception:
        return pd.Series(dtype="float64")


def _write_cache(path: Path, s: pd.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _normalize(s)
    pd.DataFrame({"date": clean.index.strftime("%Y-%m-%d"), "value": clean.values}).to_csv(path, index=False)


def _fetch_fred_api(series_id: str, api_key: str, start_date: str) -> pd.Series:
    resp = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": start_date,
        },
        timeout=20,
    )
    resp.raise_for_status()
    obs = resp.json().get("observations", [])
    dates, vals = [], []
    for item in obs:
        v = item.get("value")
        if v is None or v == ".":
            continue
        try:
            vals.append(float(v))
            dates.append(item["date"])
        except (ValueError, KeyError):
            continue
    if not dates:
        return pd.Series(dtype="float64")
    return _normalize(pd.Series(vals, index=pd.to_datetime(dates)))


def _compute_lsi_df(series: Dict[str, pd.Series]) -> pd.DataFrame:
    """Compute net_liq_bil = WALCL/1000 - RRP - TGA/1000 and 750-day rolling LSI z-score."""
    walcl = series.get("walcl", pd.Series(dtype="float64"))
    rrp = series.get("rrp", pd.Series(dtype="float64"))
    tga = series.get("tga", pd.Series(dtype="float64"))
    if walcl.empty or tga.empty:
        return pd.DataFrame()

    start = max(walcl.index.min(), tga.index.min())
    end = max(walcl.index.max(), tga.index.max(), rrp.index.max() if not rrp.empty else walcl.index.max())
    cal = pd.bdate_range(start, end)
    union = cal.union(walcl.index).union(tga.index).union(rrp.index).sort_values()

    w_bil = (walcl.reindex(union).ffill(limit=10) / 1000.0).reindex(cal)
    t_bil = (tga.reindex(union).ffill(limit=10) / 1000.0).reindex(cal)
    r_bil = (rrp.reindex(union).ffill(limit=5).fillna(0.0)).reindex(cal) if not rrp.empty else pd.Series(0.0, index=cal)

    net_liq = w_bil - r_bil - t_bil
    # Rolling 750 trading day z-score (matching 01_liquidity_monitor/lsi_core.py)
    mean = net_liq.rolling(750, min_periods=250).mean()
    std = net_liq.rolling(750, min_periods=250).std(ddof=1)
    lsi = (net_liq - mean) / std.replace(0.0, np.nan)

    df = pd.DataFrame(
        {
            "walcl_bil": w_bil,
            "rrp_bil": r_bil,
            "tga_bil": t_bil,
            "net_liq_bil": net_liq,
            "LSI": lsi,
        },
        index=cal,
    )
    # Truncate trailing dates beyond the latest actual walcl/tga/rrp observation
    return df.dropna(subset=["net_liq_bil"])


def fetch_fred(
    offline: bool = False,
    cache_dir: Path = FRED_CACHE_DIR,
    project_root: Path = config.PROJECT_ROOT,
) -> FredData:
    """Fetch or load cached FRED liquidity/credit series directly without invoking legacy 01."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    res = FredData()
    api_key = None if offline else _get_fred_api_key(project_root)

    if not offline and not api_key:
        res.warnings.append("fred_api_key_missing:using_cache")

    for name, sid in FRED_SERIES.items():
        cpath = cache_dir / f"{name}.csv"
        cached = _read_cache(cpath)

        if offline or not api_key:
            if cached.empty:
                res.warnings.append(f"fred_cache_missing:{name}")
            s = cached
        else:
            if cached.empty:
                start_str = FRED_SERIES_START.get(name, FRED_START_DATE)
            else:
                start_str = (cached.index.max() - timedelta(days=FRED_INCREMENTAL_OVERLAP_DAYS)).strftime("%Y-%m-%d")
            try:
                fresh = _fetch_fred_api(sid, api_key, start_str)
                if fresh.empty:
                    res.warnings.append(f"fred_empty:{name}")
                    s = cached
                else:
                    s = _normalize(pd.concat([cached, fresh])) if not cached.empty else fresh
                    _write_cache(cpath, s)
            except Exception as exc:
                res.warnings.append(f"fred_failed:{name}:{type(exc).__name__}")
                s = cached

        res.series[name] = s
        res.last_dates[name] = s.index.max().strftime("%Y-%m-%d") if not s.empty else None

    res.lsi_df = _compute_lsi_df(res.series)
    return res


if __name__ == "__main__":
    fd = fetch_fred(offline=False)
    for k, s in fd.series.items():
        first = s.index.min().strftime("%Y-%m-%d") if not s.empty else "MISSING"
        last = fd.last_dates.get(k) or "MISSING"
        print(f"  FRED {k:10s} ({FRED_SERIES[k]:12s}) n={len(s):5d}  {first} .. {last}")
    if not fd.lsi_df.empty:
        print(f"  Computed LSI: n={len(fd.lsi_df)} last={fd.lsi_df.index[-1].strftime('%Y-%m-%d')} net_liq={fd.lsi_df['net_liq_bil'].iloc[-1]:.1f}B LSI={fd.lsi_df['LSI'].iloc[-1]:+.2f}")
    if fd.warnings:
        print("Warnings:", fd.warnings)
