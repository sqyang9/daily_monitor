"""Native FRED macro/liquidity fetcher with incremental CSV cache & LSI computation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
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


# Plausible value ranges per series (native units). Deliberately wide so
# genuine crisis prints pass, but unit changes / 100x mirror errors fail.
SERIES_RANGES: Dict[str, tuple] = {
    "walcl": (100_000.0, 30_000_000.0),     # millions USD
    "tga": (0.0, 5_000_000.0),              # millions USD
    "reserves": (0.0, 10_000_000.0),        # millions USD
    "rrp": (0.0, 5_000.0),                  # billions USD
    "sofr": (-1.0, 25.0),                   # %
    "iorb": (-1.0, 25.0),                   # %
    "hy_oas": (0.0, 50.0),                  # %
    "ig_oas": (0.0, 25.0),                  # %
    "ccc_oas": (0.0, 80.0),                 # %
    "bb_oas": (0.0, 50.0),                  # %
    "baa10y": (0.0, 25.0),                  # %
    "aaa10y": (0.0, 25.0),                  # %
    "dgs10": (-2.0, 25.0),                  # %
    "dfii10": (-5.0, 15.0),                 # %
    "t10y2y": (-5.0, 5.0),                  # %
    "nfci": (-5.0, 15.0),                   # index
}

# Max plausible single-step absolute jump for rate/index series (pp).
SERIES_MAX_JUMP: Dict[str, float] = {
    "sofr": 5.0, "iorb": 5.0, "dgs10": 5.0, "dfii10": 5.0,
    "hy_oas": 15.0, "ig_oas": 10.0, "nfci": 4.0, "t10y2y": 3.0,
}
# Max plausible single-step relative jump for balance-sheet levels.
SERIES_MAX_REL_JUMP: Dict[str, float] = {
    "walcl": 0.5, "reserves": 0.75, "tga": 3.0,
}


def _validate_fresh(
    name: str,
    fresh: pd.Series,
    cached: pd.Series,
    full_history: bool = False,
) -> Optional[str]:
    """Validate freshly fetched data before it may touch the cache.

    Returns None if acceptable, else a short rejection reason. Guards
    against mirror unit changes, truncation and stale replays silently
    poisoning the only local history copy (deep_audit fatal-4).
    """
    fresh = _normalize(fresh)
    if fresh.empty:
        return "empty"
    lo_hi = SERIES_RANGES.get(name)
    if lo_hi is not None:
        lo, hi = lo_hi
        if float(fresh.min()) < lo or float(fresh.max()) > hi:
            return f"range:{float(fresh.min()):.4g}..{float(fresh.max()):.4g}"
    today = pd.Timestamp.today().normalize()
    if fresh.index.max() > today + pd.Timedelta(days=2):
        return f"future_date:{fresh.index.max().date()}"
    # Jump checks look only at the newest steps: full-history series
    # legitimately contain crisis jumps (e.g. TGA refills, 2008 WALCL),
    # so scanning all history would false-reject good data.
    tail = fresh.tail(6)
    max_jump = SERIES_MAX_JUMP.get(name)
    if max_jump is not None and len(tail) > 1:
        if float(tail.diff().abs().max()) > max_jump:
            return "jump"
    max_rel = SERIES_MAX_REL_JUMP.get(name)
    if max_rel is not None and len(tail) > 1:
        rel = (tail / tail.shift(1) - 1.0).abs()
        if float(rel.max()) > max_rel:
            return "rel_jump"
    if cached is not None and not cached.empty:
        if fresh.index.max() < cached.index.max() - pd.Timedelta(days=14):
            return f"date_regression:{fresh.index.max().date()}<{cached.index.max().date()}"
        if full_history and len(fresh) < 0.5 * len(cached):
            return f"row_shrink:{len(fresh)}<{len(cached)}"
        overlap = fresh.index.intersection(cached.index)
        if len(overlap) >= 20:
            diff = (fresh.loc[overlap] - cached.loc[overlap]).abs()
            scale = float(cached.loc[overlap].abs().median())
            floor = 0.05 if lo_hi and lo_hi[1] <= 100 else 0.0
            if float(diff.median()) > max(0.25 * scale, floor):
                return "overlap_deviation"
    return None


def _write_cache(path: Path, s: pd.Series) -> None:
    """Atomically replace cache CSV, keeping the previous file as .bak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _normalize(s)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame({"date": clean.index.strftime("%Y-%m-%d"), "value": clean.values}).to_csv(tmp, index=False)
    with open(tmp, "ab") as fh:
        fh.flush()
        os.fsync(fh.fileno())
    if path.exists():
        backup = path.with_suffix(path.suffix + ".bak")
        backup.write_bytes(path.read_bytes())
    os.replace(tmp, path)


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


def _connector_helper() -> Optional[Path]:
    """Muse custom.fred helper, when present. Credential stays in Secure Vault."""
    env = os.environ.get("FRED_CONNECTOR_HELPER", "").strip()
    candidates = [Path(env)] if env else [Path.home() / "workspace/custom-connectors/custom.fred/bin/fred.py"]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _fetch_fred_connector(series_id: str, start_date: str) -> pd.Series:
    helper = _connector_helper()
    if helper is None:
        return pd.Series(dtype="float64")
    out = subprocess.run(
        [sys.executable, str(helper), "observations", series_id, "--start", start_date],
        capture_output=True, text=True, timeout=120, check=True,
    )
    obs = json.loads(out.stdout).get("observations", [])
    if not obs:
        return pd.Series(dtype="float64")
    return _normalize(pd.Series([o["value"] for o in obs], index=pd.to_datetime([o["date"] for o in obs])))


def _compute_lsi_df(series: Dict[str, pd.Series]) -> pd.DataFrame:
    """Compute net_liq_bil = WALCL/1000 - RRP - TGA/1000 and 750-day rolling LSI z-score."""
    walcl = series.get("walcl", pd.Series(dtype="float64"))
    rrp = series.get("rrp", pd.Series(dtype="float64"))
    tga = series.get("tga", pd.Series(dtype="float64"))
    # RRP missing entirely -> no net liquidity at all. Never fill 0:
    # that fabricates a full-RRP liquidity jump (deep_audit fatal-3).
    if walcl.empty or tga.empty or rrp.empty:
        return pd.DataFrame()

    start = max(walcl.index.min(), tga.index.min(), rrp.index.min())
    # Observation end is the OLDEST component, not the freshest: the
    # composite is only as current as its stalest input.
    end = min(walcl.index.max(), tga.index.max(), rrp.index.max())
    if end <= start:
        return pd.DataFrame()
    cal = pd.bdate_range(start, end)
    union = cal.union(walcl.index).union(tga.index).union(rrp.index).sort_values()

    w_bil = (walcl.reindex(union).ffill(limit=10) / 1000.0).reindex(cal)
    t_bil = (tga.reindex(union).ffill(limit=10) / 1000.0).reindex(cal)
    # RRP gaps beyond the 5-day ffill stay NaN -> net_liq NaN -> dropped
    # below, degrading L1/L2 instead of inventing liquidity.
    r_bil = rrp.reindex(union).ffill(limit=5).reindex(cal)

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


# ---------------------------------------------------------------------------
# Keyless fallback sources (no FRED API key required)
#
# Official sources first, same underlying series as FRED where possible:
#   walcl/reserves/tga : Federal Reserve H.4.1 full-history SDMX XML zip
#                        (RESPPMA_N.WW / RESH4R_XAW_N.WW / RESPPLLDT_N.WW,
#                        millions USD, Wednesday level / week average)
#   rrp                : NY Fed Markets API, ON RRP operations accepted total
#                        (billions USD; same concept as FRED RRPONTSYD)
#   sofr               : NY Fed Markets API reference rates
#   iorb               : Federal Reserve DDP Policy Rates package (RESBM_N.D)
#   nfci               : Chicago Fed NFCI data-series CSV
# Third-party mirror (labelled, FRED-sourced, ICE BofA licensing limits
# keyless history to ~3 years; yields ~10 years):
#   hy_oas/ig_oas/dfii10/dgs10/t10y2y : dollarliquidity.com public CSV API
#                        (hy/ig in bp -> converted to %; t10y2y = ust10y-ust2y)
# Not covered keyless: baa10y/aaa10y/ccc_oas/bb_oas (PFSO extensions only).
# ---------------------------------------------------------------------------

import io
import zipfile
import xml.etree.ElementTree as ET

_H41_CACHE: Dict[str, pd.Series] = {}
_H41_SERIES = {
    "walcl": "RESPPMA_N.WW",
    "reserves": "RESH4R_XAW_N.WW",
    "tga": "RESPPLLDT_N.WW",
}
_DL_SLUGS = {
    "hy_oas": ("hy-spread", 0.01),
    "ig_oas": ("ig-spread", 0.01),
    "dfii10": ("real-yield-10y", 1.0),
    "dgs10": ("ust-10y", 1.0),
}


def _get(url: str, timeout: int = 30) -> requests.Response:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "daily_monitor/2.5"})
    resp.raise_for_status()
    return resp


def _fetch_h41() -> Dict[str, pd.Series]:
    if _H41_CACHE:
        return _H41_CACHE
    resp = _get("https://www.federalreserve.gov/releases/h41/data/FRB_h41_xml.zip", timeout=60)
    wanted = {v: k for k, v in _H41_SERIES.items()}
    out: Dict[str, pd.Series] = {}
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("H41_data.xml") as fh:
            for _event, elem in ET.iterparse(fh, events=("end",)):
                if elem.tag.endswith("}Series"):
                    name = wanted.get(elem.get("SERIES_NAME") or "")
                    if name:
                        dates, vals = [], []
                        for obs in elem.iter():
                            if obs.tag.endswith("}Obs"):
                                try:
                                    vals.append(float(obs.get("OBS_VALUE")))
                                    dates.append(obs.get("TIME_PERIOD"))
                                except (TypeError, ValueError):
                                    continue
                        out[name] = _normalize(pd.Series(vals, index=pd.to_datetime(dates)))
                    elem.clear()
    _H41_CACHE.update(out)
    return out


def _fetch_nyfed_rrp() -> pd.Series:
    rows: Dict[pd.Timestamp, float] = {}
    today = pd.Timestamp.today().normalize()
    for year in range(2013, today.year + 1):
        start = f"{year}-01-01"
        end = min(pd.Timestamp(f"{year}-12-31"), today).strftime("%Y-%m-%d")
        resp = _get(
            "https://markets.newyorkfed.org/api/rp/results/search.json"
            f"?startDate={start}&endDate={end}",
            timeout=60,
        )
        ops = resp.json().get("repo", {}).get("operations", [])
        for op in ops:
            if op.get("operationType") != "Reverse Repo" or op.get("term") != "Overnight":
                continue
            d = pd.Timestamp(op["operationDate"]).normalize()
            rows[d] = rows.get(d, 0.0) + float(op.get("totalAmtAccepted") or 0.0) / 1e9
    if not rows:
        return pd.Series(dtype="float64")
    return _normalize(pd.Series(rows))


def _fetch_nyfed_sofr() -> pd.Series:
    rows: Dict[str, float] = {}
    today = pd.Timestamp.today().normalize()
    for year in range(2018, today.year + 1):
        start = f"{year}-01-01"
        end = min(pd.Timestamp(f"{year}-12-31"), today).strftime("%Y-%m-%d")
        resp = _get(
            "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"
            f"?startDate={start}&endDate={end}",
            timeout=60,
        )
        for item in resp.json().get("refRates", []):
            rows[item["effectiveDate"]] = float(item["percentRate"])
    if not rows:
        return pd.Series(dtype="float64")
    return _normalize(pd.Series(rows.values(), index=pd.to_datetime(list(rows.keys()))))


def _fetch_iorb() -> pd.Series:
    resp = _get(
        "https://www.federalreserve.gov/datadownload/Output.aspx?rel=PRATES"
        "&series=c27939ee810cb2e929a920a6bd77d9f6&filetype=csv"
        "&label=include&layout=seriescolumn&type=package",
        timeout=60,
    )
    df = pd.read_csv(io.StringIO(resp.text), skiprows=5)
    col = [c for c in df.columns if "RESBM_N" in str(c)]
    if not col:
        return pd.Series(dtype="float64")
    s = pd.Series(pd.to_numeric(df[col[0]], errors="coerce").values,
                  index=pd.to_datetime(df.iloc[:, 0], errors="coerce"))
    return _normalize(s)


def _fetch_nfci() -> pd.Series:
    # Chicago Fed CSV carries full history but lagged badly in Dec 2026
    # (stopped 2026-04-24); splice the labelled MacroFinance mirror of the
    # same Chicago Fed/FRED series (last 5 years) on top.
    resp = _get("https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv")
    df = pd.read_csv(io.StringIO(resp.text))
    s = _normalize(pd.Series(pd.to_numeric(df["NFCI"], errors="coerce").values,
                             index=pd.to_datetime(df["Friday_of_Week"], errors="coerce")))
    try:
        resp2 = _get("https://macrofinance.ai/united-states/financial-conditions-index/?data=csv&s=nfci")
        text2 = resp2.text
        if text2.lstrip().startswith('"#'):
            text2 = text2.split("\n", 1)[1]
        df2 = pd.read_csv(io.StringIO(text2), comment="#")
        s2 = _normalize(pd.Series(pd.to_numeric(df2["NFCI"], errors="coerce").values,
                                  index=pd.to_datetime(df2["date"], errors="coerce")))
        if not s2.empty:
            s = _normalize(pd.concat([s, s2]))
    except Exception:
        pass
    return s


def _fetch_dollarliquidity(slug: str, scale: float) -> pd.Series:
    resp = _get(f"https://dollarliquidity.com/api/series/{slug}?days=10000&format=csv")
    df = pd.read_csv(io.StringIO(resp.text))
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").values * scale,
                  index=pd.to_datetime(df["date"], errors="coerce"))
    return _normalize(s)


def _fetch_keyless(name: str) -> pd.Series:
    if name in _H41_SERIES:
        return _fetch_h41().get(name, pd.Series(dtype="float64"))
    if name == "rrp":
        return _fetch_nyfed_rrp()
    if name == "sofr":
        return _fetch_nyfed_sofr()
    if name == "iorb":
        return _fetch_iorb()
    if name == "nfci":
        return _fetch_nfci()
    if name in _DL_SLUGS:
        slug, scale = _DL_SLUGS[name]
        return _fetch_dollarliquidity(slug, scale)
    if name == "t10y2y":
        y10 = _fetch_dollarliquidity("ust-10y", 1.0)
        y2 = _fetch_dollarliquidity("ust-2y", 1.0)
        both = pd.concat([y10.rename("a"), y2.rename("b")], axis=1).dropna()
        return _normalize(both["a"] - both["b"])
    return pd.Series(dtype="float64")


KEYLESS_COVERED = set(_H41_SERIES) | {"rrp", "sofr", "iorb", "nfci", "t10y2y"} | set(_DL_SLUGS)


def fetch_fred(
    offline: bool = False,
    cache_dir: Path = FRED_CACHE_DIR,
    project_root: Path = config.PROJECT_ROOT,
) -> FredData:
    """Fetch or load cached FRED liquidity/credit series directly without invoking legacy 01."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    res = FredData()
    api_key = None if offline else _get_fred_api_key(project_root)
    use_connector = (not offline) and (not api_key) and (_connector_helper() is not None)

    if not offline and not api_key and not use_connector:
        res.warnings.append("fred_api_key_missing:using_keyless_sources")

    for name, sid in FRED_SERIES.items():
        cpath = cache_dir / f"{name}.csv"
        cached = _read_cache(cpath)

        if offline:
            if cached.empty:
                res.warnings.append(f"fred_cache_missing:{name}")
            s = cached
        elif not api_key and not use_connector:
            # Keyless fallback: official sources / labelled mirror (see above).
            if name not in KEYLESS_COVERED:
                res.warnings.append(f"fred_keyless_uncovered:{name}")
                s = cached
            else:
                try:
                    fresh = _fetch_keyless(name)
                    if fresh.empty:
                        res.warnings.append(f"fred_keyless_empty:{name}")
                        s = cached
                    else:
                        reason = _validate_fresh(name, fresh, cached, full_history=True)
                        if reason is not None:
                            # Bad response must not overwrite good cache.
                            res.warnings.append(f"fred_validation_rejected:{name}:{reason}")
                            s = cached
                        else:
                            s = _normalize(pd.concat([cached, fresh])) if not cached.empty else fresh
                            _write_cache(cpath, s)
                            res.warnings.append(f"fred_keyless_source:{name}")
                except Exception as exc:
                    res.warnings.append(f"fred_keyless_failed:{name}:{type(exc).__name__}")
                    s = cached
        else:
            if cached.empty:
                start_str = FRED_SERIES_START.get(name, FRED_START_DATE)
            else:
                start_str = (cached.index.max() - timedelta(days=FRED_INCREMENTAL_OVERLAP_DAYS)).strftime("%Y-%m-%d")
            try:
                fresh = _fetch_fred_connector(sid, start_str) if use_connector else _fetch_fred_api(sid, api_key, start_str)
                if fresh.empty:
                    res.warnings.append(f"fred_empty:{name}")
                    s = cached
                else:
                    reason = _validate_fresh(name, fresh, cached, full_history=cached.empty)
                    if reason is not None:
                        res.warnings.append(f"fred_validation_rejected:{name}:{reason}")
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
