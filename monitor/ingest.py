"""Native data ingestion (FRED + SqueezeMetrics GEX + Constituent Breadth + optional 04 whale)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from . import breadth, config, fred, gex, valuation


@dataclass
class Sources:
    liq_panel: pd.DataFrame = field(default_factory=pd.DataFrame)
    lsi: pd.DataFrame = field(default_factory=pd.DataFrame)
    yen: pd.DataFrame = field(default_factory=pd.DataFrame)
    opt_panel: pd.DataFrame = field(default_factory=pd.DataFrame)
    liq_source_dates: Dict[str, str] = field(default_factory=dict)
    constituent_breadth: Optional[breadth.ConstituentBreadth] = None
    whale_trades: List[Dict[str, Any]] = field(default_factory=list)
    whale_stats: Dict[str, Any] = field(default_factory=dict)
    module_runs: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _latest_report_dir(module_root: Path) -> Optional[Path]:
    outputs_dir = module_root / "outputs"
    if not outputs_dir.exists():
        return None
    candidates = sorted(outputs_dir.glob("reports_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _read_dated_csv(path: Path, index_col: int = 0) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=index_col)
        idx = pd.to_datetime(df.index, errors="coerce")
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        df.index = idx.normalize()
        df = df[df.index.notna()]
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df
    except Exception:
        return pd.DataFrame()


def run_whale_refresh(
    asof: str,
    run_id: str,
    log_dir: Path,
    project_root: Path = config.PROJECT_ROOT,
) -> Dict[str, Any]:
    """Run lightweight 04_whale_monitor refresh only (skips slow legacy 01/02 report generators)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    name = "04_whale_monitor"
    module_root = project_root / name
    wrapper = module_root / "run_with_adapter.command"
    log_path = log_dir / f"{name}.log"
    if not wrapper.exists():
        return {"name": name, "exit_code": -1, "seconds": 0.0, "log_path": str(log_path)}

    cmd = [
        "/bin/bash",
        str(wrapper),
        "--run-id",
        run_id,
        "--asof-date",
        asof,
        "--data-version",
        _now_iso(),
    ]
    t0 = time.monotonic()
    try:
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=str(module_root), stdout=fh, stderr=subprocess.STDOUT, timeout=60, check=False)
        rc = proc.returncode
    except Exception as exc:
        log_path.write_text(f"Failed to launch {name}: {exc}\n", encoding="utf-8")
        rc = -2
    return {"name": name, "exit_code": rc, "seconds": round(time.monotonic() - t0, 2), "log_path": str(log_path)}


def _load_whale_trades(db_path: Path, asof: Optional[str] = None, days: int = 30, limit: int = 15) -> List[Dict[str, Any]]:
    if not db_path.exists():
        return []
    ref_dt = pd.to_datetime(asof) if asof else pd.Timestamp.today().normalize()
    cutoff = (ref_dt - timedelta(days=days)).strftime("%Y-%m-%d")
    asof_str = ref_dt.strftime("%Y-%m-%d")
    conn = None
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT politician_name, ticker, transaction_type, trade_date,
                   published_date, filed_after_days, amount_range_text,
                   whale_score, url
            FROM trades
            WHERE published_date IS NOT NULL
              AND substr(published_date, 1, 10) >= ?
              AND substr(published_date, 1, 10) <= ?
            ORDER BY COALESCE(whale_score, 0) DESC, published_date DESC
            LIMIT ?
            """,
            (cutoff, asof_str, limit),
        )
        return [dict(row) for row in cur.fetchall()]
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def _load_whale_stats(whale_root: Path) -> Dict[str, Any]:
    artifacts_dir = whale_root / "artifacts"
    if not artifacts_dir.exists():
        return {}
    latest_path = artifacts_dir / "latest.json"
    summary_path: Optional[Path] = None
    if latest_path.exists():
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
            rid = latest.get("run_id")
            if rid and (artifacts_dir / rid / "summary.json").exists():
                summary_path = artifacts_dir / rid / "summary.json"
        except Exception:
            pass
    if summary_path is None:
        candidates = sorted(artifacts_dir.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            summary_path = candidates[0]
    if summary_path is None:
        return {}
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        stats = summary.get("stats")
        return dict(stats) if isinstance(stats, dict) else {}
    except Exception:
        return {}


def load_sources(
    project_root: Path = config.PROJECT_ROOT,
    asof: Optional[str] = None,
    offline: bool = True,
    module_runs: Optional[List[Dict[str, Any]]] = None,
) -> Sources:
    """Load native FRED, GEX, constituent breadth, and whale appendix (with legacy fallback if native cache empty)."""
    asof_str = asof or datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
    src = Sources(module_runs=list(module_runs or []))

    # 1. Native FRED macro & liquidity (falls back to legacy 01 CSV if native cache missing)
    t0 = time.monotonic()
    fd = fred.fetch_fred(offline=offline, project_root=project_root)
    src.warnings.extend(fd.warnings)
    if not offline:
        src.module_runs.append(
            {"name": "monitor.fred (原生FRED)", "exit_code": 0 if not fd.lsi_df.empty else 1, "seconds": round(time.monotonic() - t0, 2), "log_path": "monitor/cache/fred/"}
        )

    if any(not s.empty for s in fd.series.values()):
        src.liq_panel = pd.DataFrame({k: v for k, v in fd.series.items() if not v.empty}).sort_index()
        src.lsi = fd.lsi_df
        src.liq_source_dates = {k: v for k, v in fd.last_dates.items() if v}
    else:
        # Legacy 01 fallback
        liq_dir = _latest_report_dir(project_root / "01_liquidity_monitor")
        if liq_dir is not None:
            data_dir = liq_dir / "data"
            src.liq_panel = _read_dated_csv(data_dir / "data_panel.csv")
            src.lsi = _read_dated_csv(data_dir / "lsi_data.csv")
            src.yen = _read_dated_csv(data_dir / "yen_carry_data.csv")
            sig_path = data_dir / "current_signal.json"
            if sig_path.exists():
                try:
                    sig = json.loads(sig_path.read_text(encoding="utf-8"))
                    if isinstance(sig.get("source_latest_dates"), dict):
                        src.liq_source_dates = {str(k): str(v) for k, v in sig["source_latest_dates"].items()}
                except Exception:
                    pass

    # 2. Native SqueezeMetrics GEX
    t1 = time.monotonic()
    gd = gex.fetch_gex(offline=offline, target_date=asof_str)
    src.warnings.extend(gd.warnings)
    if not offline:
        src.module_runs.append(
            {"name": "monitor.gex (原生SqueezeMetrics)", "exit_code": 0 if not gd.gex.empty else 1, "seconds": round(time.monotonic() - t1, 2), "log_path": "monitor/cache/gex/"}
        )
    if not gd.gex.empty:
        src.opt_panel = pd.DataFrame({"gex": gd.gex})
        if not gd.dix.empty:
            src.opt_panel["dix"] = gd.dix

    # 3. Real constituent-level MA20/MA50/MA100 breadth (SPX / NDX / IXIC / IWM)
    t2 = time.monotonic()
    cb = breadth.fetch_constituent_breadth(asof_date=asof_str, offline=offline)
    src.constituent_breadth = cb
    src.warnings.extend(cb.warnings)
    if not offline:
        src.module_runs.append(
            {"name": "monitor.breadth (四大指数成分股广度)", "exit_code": 0 if cb.indices else 1, "seconds": round(time.monotonic() - t2, 2), "log_path": "monitor/cache/breadth/"}
        )

    # 3.5 Native Forward P/E & ERP anchor refresh (SSGA + Yahoo harmonic)
    t_val = time.monotonic()
    val_warns = valuation.refresh_live_anchors(asof_date=asof_str, offline=offline)
    src.warnings.extend(val_warns)
    if not offline:
        src.module_runs.append(
            {
                "name": "monitor.valuation (Forward PE与ERP锚点)",
                "exit_code": 0,
                "seconds": round(time.monotonic() - t_val, 2),
                "log_path": "monitor/cache/valuation/",
            }
        )

    # 4. Whale monitor appendix (sqlite DB)
    whale_root = project_root / "04_whale_monitor"
    whale_db = whale_root / "output" / "whale_monitor.db"
    if not whale_db.exists():
        src.warnings.append("04_whale_monitor:db_missing")
    else:
        src.whale_trades = _load_whale_trades(whale_db, asof=asof_str, days=30, limit=15)
    src.whale_stats = _load_whale_stats(whale_root)

    return src
