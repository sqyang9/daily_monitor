"""Real constituent-level MA20/MA50/MA100 breadth for SPX, NDX, IXIC, IWM (RUT) + history ledger."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from . import config

BREADTH_CACHE_DIR = config.MONITOR_DIR / "cache" / "breadth"
CONSTITUENT_CACHE_PATH = BREADTH_CACHE_DIR / "constituent_latest.json"
CONSTITUENT_HISTORY_PATH = config.STATE_DIR / "constituent_breadth_history.csv"

TV_SCANNER_URL = "https://scanner.tradingview.com/america/scan"

INDEX_UNIVERSE: List[tuple[str, str, str]] = [
    ("SPX", "标普500", "SYML:SP;SPX"),
    ("NDX", "纳斯达克100", "SYML:NASDAQ;NDX"),
    ("IXIC", "纳斯达克综合", "SYML:NASDAQ;IXIC"),
    ("IWM", "罗素2000 (RUT)", "SYML:TVC;RUT"),
]


@dataclass
class ConstituentBreadth:
    asof_date: str
    fetched_at: str
    indices: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    avg_ma20: Optional[float] = None
    avg_ma50: Optional[float] = None
    avg_ma100: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


def _query_tv_index(symset: str) -> Dict[str, Any]:
    payload = {
        "symbols": {"symbolset": [symset]},
        "columns": ["close", "SMA20", "SMA50", "SMA100"],
        "range": [0, 5000],
    }
    resp = requests.post(TV_SCANNER_URL, json=payload, timeout=15)
    resp.raise_for_status()
    rows = resp.json().get("data", [])

    def _pct(col_idx: int) -> tuple[Optional[float], int, int]:
        above = 0
        valid = 0
        for row in rows:
            d = row.get("d", [])
            if len(d) > col_idx and d[0] is not None and d[col_idx] is not None:
                valid += 1
                if float(d[0]) > float(d[col_idx]):
                    above += 1
        return (round(above / valid * 100.0, 1) if valid > 0 else None), above, valid

    p20, a20, v20 = _pct(1)
    p50, a50, v50 = _pct(2)
    p100, a100, v100 = _pct(3)
    return {
        "total": len(rows),
        "ma20_pct": p20,
        "ma20_above": a20,
        "ma20_valid": v20,
        "ma50_pct": p50,
        "ma50_above": a50,
        "ma50_valid": v50,
        "ma100_pct": p100,
        "ma100_above": a100,
        "ma100_valid": v100,
    }


def _upsert_history(cb: ConstituentBreadth, path: Path = CONSTITUENT_HISTORY_PATH) -> None:
    if not cb.indices:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    row: Dict[str, Any] = {
        "date": cb.asof_date,
        "avg_ma20": cb.avg_ma20,
        "avg_ma50": cb.avg_ma50,
        "avg_ma100": cb.avg_ma100,
    }
    for code, _, _ in INDEX_UNIVERSE:
        info = cb.indices.get(code, {})
        row[f"{code}_ma20"] = info.get("ma20_pct")
        row[f"{code}_ma50"] = info.get("ma50_pct")
        row[f"{code}_ma100"] = info.get("ma100_pct")

    new_df = pd.DataFrame([row])
    if path.exists():
        try:
            old = pd.read_csv(path)
            old = old[old["date"].astype(str) != str(cb.asof_date)]
            combined = pd.concat([old, new_df], ignore_index=True)
        except Exception:
            combined = new_df
    else:
        combined = new_df
    combined.sort_values("date").to_csv(path, index=False)


def _compute_avgs(cb: ConstituentBreadth) -> None:
    for field_name, key in (("avg_ma20", "ma20_pct"), ("avg_ma50", "ma50_pct"), ("avg_ma100", "ma100_pct")):
        vals = [info[key] for info in cb.indices.values() if info.get(key) is not None]
        setattr(cb, field_name, round(sum(vals) / len(vals), 1) if vals else None)


def ny_completed_close_date(now: Optional[datetime] = None) -> str:
    """Last completed NY trading date (weekday approximation): before
    16:00 ET the latest completed close is the prior weekday."""
    ny = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    d = ny.date()
    if ny.hour < 16:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def fetch_constituent_breadth(
    asof_date: str,
    offline: bool = False,
    cache_path: Path = CONSTITUENT_CACHE_PATH,
    history_path: Path = CONSTITUENT_HISTORY_PATH,
) -> ConstituentBreadth:
    """Fetch exact % of constituents above MA20/MA50/MA100 for SPX, NDX, IXIC, IWM(RUT).

    asof is clamped to the last completed NY close: a Beijing-date stamp
    must not label an intraday snapshot as a close (deep_audit)."""
    asof_date = min(asof_date, ny_completed_close_date())
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if offline or (raw.get("asof_date") == asof_date and len(raw.get("indices", {})) == len(INDEX_UNIVERSE)):
                cb = ConstituentBreadth(
                    asof_date=raw.get("asof_date", asof_date),
                    fetched_at=raw.get("fetched_at", ""),
                    indices=raw.get("indices", {}),
                )
                _compute_avgs(cb)
                if len(cb.indices) < len(INDEX_UNIVERSE):
                    cb.warnings.append(f"breadth_partial:{len(cb.indices)}/{len(INDEX_UNIVERSE)}")
                try:
                    age = (pd.Timestamp(asof_date) - pd.Timestamp(cb.asof_date)).days
                    if age > 7:
                        cb.warnings.append(f"breadth_cache_stale:{age}d")
                except Exception:
                    pass
                return cb
        except Exception:
            pass
    if offline:
        return ConstituentBreadth(asof_date=asof_date, fetched_at="", warnings=["constituent_breadth_cache_missing"])

    now_iso = datetime.now(timezone.utc).astimezone().isoformat()
    cb = ConstituentBreadth(asof_date=asof_date, fetched_at=now_iso)

    for code, name_cn, symset in INDEX_UNIVERSE:
        try:
            stats = _query_tv_index(symset)
            stats["name_cn"] = name_cn
            cb.indices[code] = stats
        except Exception as exc:
            cb.warnings.append(f"breadth_fetch_failed:{code}:{type(exc).__name__}")

    if cb.indices:
        _compute_avgs(cb)
        if len(cb.indices) < len(INDEX_UNIVERSE):
            cb.warnings.append(f"breadth_partial:{len(cb.indices)}/{len(INDEX_UNIVERSE)}")
        payload = {
            "asof_date": cb.asof_date,
            "fetched_at": cb.fetched_at,
            "avg_ma20": cb.avg_ma20,
            "avg_ma50": cb.avg_ma50,
            "avg_ma100": cb.avg_ma100,
            "indices": cb.indices,
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Partial breadth (missing indices) never enters the history ledger.
        if len(cb.indices) == len(INDEX_UNIVERSE):
            _upsert_history(cb, path=history_path)
    elif cache_path.exists():
        # Fall back to cache on total network error
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            cb.indices = raw.get("indices", {})
            cb.asof_date = raw.get("asof_date", asof_date)
            _compute_avgs(cb)
            cb.warnings.append("constituent_breadth_used_cache")
        except Exception:
            pass

    return cb


if __name__ == "__main__":
    cb = fetch_constituent_breadth(asof_date=datetime.now().strftime("%Y-%m-%d"), offline=False)
    for code, info in cb.indices.items():
        print(
            f"  {code:4s} ({info.get('name_cn','')}) n={info['total']:4d} | "
            f">MA20={info['ma20_pct']}% | >MA50={info['ma50_pct']}% | >MA100={info['ma100_pct']}%"
        )
    print(f"  4-Index Avg: >MA20={cb.avg_ma20}% | >MA50={cb.avg_ma50}% | >MA100={cb.avg_ma100}%")
