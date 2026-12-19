"""Native SqueezeMetrics DIX/GEX fetcher (reuses Playwright #fileRequest CSV click, skips legacy 02)."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import config

GEX_CACHE_DIR = config.MONITOR_DIR / "cache" / "gex"
GEX_CSV_PATH = GEX_CACHE_DIR / "sqzme_dix_gex.csv"
_LEGACY_PROFILE_DIR = config.OPT_ROOT / "cache" / "playwright" / "sqzme-profile"
GEX_PROFILE_DIR = _LEGACY_PROFILE_DIR if _LEGACY_PROFILE_DIR.exists() else (GEX_CACHE_DIR / "playwright-profile")
_BUNDLED_GEX_SCRIPT = config.MONITOR_DIR / "scripts" / "fetch_sqzme_browser.js"
_LEGACY_GEX_SCRIPT = config.OPT_ROOT / "scripts" / "fetch_sqzme_browser.js"
GEX_SCRIPT_PATH = _BUNDLED_GEX_SCRIPT if _BUNDLED_GEX_SCRIPT.exists() else _LEGACY_GEX_SCRIPT


@dataclass
class GexData:
    gex: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    dix: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    last_date: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


def _read_gex_csv(path: Path) -> tuple[pd.Series, pd.Series]:
    if not path.exists():
        return pd.Series(dtype="float64"), pd.Series(dtype="float64")
    try:
        df = pd.read_csv(path)
        cols = {c.strip().lower(): c for c in df.columns}
        if "date" not in cols or "gex" not in cols:
            return pd.Series(dtype="float64"), pd.Series(dtype="float64")
        idx = pd.to_datetime(df[cols["date"]], errors="coerce").dt.normalize()
        gex = pd.Series(pd.to_numeric(df[cols["gex"]], errors="coerce").values, index=idx, dtype="float64")
        gex = gex[gex.index.notna()].dropna()
        gex = gex[~gex.index.duplicated(keep="last")].sort_index()

        dix = pd.Series(dtype="float64")
        if "dix" in cols:
            dix = pd.Series(pd.to_numeric(df[cols["dix"]], errors="coerce").values, index=idx, dtype="float64")
            dix = dix[dix.index.notna()].dropna()
            dix = dix[~dix.index.duplicated(keep="last")].sort_index()
        return gex, dix
    except Exception:
        return pd.Series(dtype="float64"), pd.Series(dtype="float64")


def _find_node_and_node_path() -> tuple[Optional[str], Optional[str]]:
    node = shutil.which("node")
    if not node:
        for cand in (
            Path.home() / ".nvm" / "versions" / "node" / "v22.21.1" / "bin" / "node",
            Path("/opt/homebrew/bin/node"),
            Path("/usr/local/bin/node"),
        ):
            if cand.exists():
                node = str(cand)
                break
    if not node:
        return None, None
    node_path = os.environ.get("NODE_PATH")
    if not node_path:
        # Derive sibling lib/node_modules from node binary
        candidate = Path(node).resolve().parent.parent / "lib" / "node_modules"
        if candidate.exists():
            node_path = str(candidate)
    return node, node_path


def _is_already_fresh(last_ts: Optional[pd.Timestamp], target_date: Optional[str] = None) -> bool:
    if last_ts is None or pd.isna(last_ts):
        return False
    ref = pd.Timestamp(target_date).normalize() if target_date else pd.Timestamp.today().normalize()
    # US market closes Tue-Sat morning Beijing time; 1-2 calendar days lag on Mon/weekend is already fresh
    wd = ref.weekday()  # Mon=0 .. Sun=6
    max_fresh_lag = 3 if wd == 0 else (2 if wd == 6 else 1)
    return (ref - last_ts).days <= max_fresh_lag


def fetch_gex(
    offline: bool = False,
    target_date: Optional[str] = None,
    force: bool = False,
    csv_path: Path = GEX_CSV_PATH,
) -> GexData:
    """Load cached GEX or refresh directly from SqueezeMetrics CSV button via Playwright."""
    res = GexData()
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Seed from 02_option_risk cache if newer
    legacy_export = config.OPT_ROOT / "cache" / "data" / "sqzme_spx_export.txt"
    gex_c, dix_c = _read_gex_csv(csv_path)
    if legacy_export.exists():
        gex_l, dix_l = _read_gex_csv(legacy_export)
        if not gex_l.empty and (gex_c.empty or gex_l.index.max() > gex_c.index.max()):
            shutil.copy2(legacy_export, csv_path)
            gex_c, dix_c = gex_l, dix_l

    last_ts = gex_c.index.max() if not gex_c.empty else None
    need_fetch = (not offline) and (force or not _is_already_fresh(last_ts, target_date))

    if need_fetch:
        node, node_path = _find_node_and_node_path()
        if not node or not GEX_SCRIPT_PATH.exists():
            res.warnings.append("gex_playwright_unavailable:using_cache")
        else:
            env = dict(os.environ)
            if node_path:
                env["NODE_PATH"] = node_path
            GEX_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            cmd = [
                node,
                str(GEX_SCRIPT_PATH),
                "--output",
                str(csv_path),
                "--user-data-dir",
                str(GEX_PROFILE_DIR),
                "--headless",
                "1",
            ]
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=75, check=False)
                if proc.returncode == 0:
                    gex_c, dix_c = _read_gex_csv(csv_path)
                else:
                    res.warnings.append(f"gex_browser_fetch_failed:rc={proc.returncode}")
            except Exception as exc:
                res.warnings.append(f"gex_browser_fetch_error:{type(exc).__name__}")

    res.gex = gex_c
    res.dix = dix_c
    res.last_date = gex_c.index.max().strftime("%Y-%m-%d") if not gex_c.empty else None
    return res
