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


def _validate_gex(
    gex: pd.Series,
    dix: pd.Series,
    cached_gex: pd.Series,
) -> Optional[str]:
    """Validate a freshly downloaded GEX/DIX payload before cache replace.

    Returns None if acceptable, else a rejection reason. A garbage or
    truncated response must never destroy the good cache
    (deep_audit fatal-4).
    """
    if gex is None or gex.empty:
        return "empty"
    if float(gex.abs().max()) > 2e11:
        return "gex_range"
    if dix is not None and not dix.empty:
        if float(dix.min()) < 0.0 or float(dix.max()) > 1.0:
            return "dix_range"
    today = pd.Timestamp.today().normalize()
    if gex.index.max() > today + pd.Timedelta(days=2):
        return f"future_date:{gex.index.max().date()}"
    if cached_gex is not None and not cached_gex.empty:
        if len(gex) < 0.5 * len(cached_gex):
            return f"row_shrink:{len(gex)}<{len(cached_gex)}"
        if gex.index.max() < cached_gex.index.max() - pd.Timedelta(days=7):
            return f"date_regression:{gex.index.max().date()}<{cached_gex.index.max().date()}"
        overlap = gex.index.intersection(cached_gex.index)
        if len(overlap) >= 20:
            diff = (gex.loc[overlap] - cached_gex.loc[overlap]).abs()
            scale = float(cached_gex.loc[overlap].abs().median())
            if scale > 0 and float(diff.median()) > 0.5 * scale:
                return "overlap_deviation"
    return None


def _atomic_replace_bytes(path: Path, content: bytes) -> None:
    """Write via temp file + fsync + rename, keeping previous as .bak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    with open(tmp, "ab") as fh:
        fh.flush()
        os.fsync(fh.fileno())
    if path.exists():
        path.with_suffix(path.suffix + ".bak").write_bytes(path.read_bytes())
    os.replace(tmp, path)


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
            reason = _validate_gex(gex_l, dix_l, gex_c)
            if reason is None:
                _atomic_replace_bytes(csv_path, legacy_export.read_bytes())
                gex_c, dix_c = gex_l, dix_l
            else:
                res.warnings.append(f"gex_validation_rejected:legacy:{reason}")

    last_ts = gex_c.index.max() if not gex_c.empty else None
    need_fetch = (not offline) and (force or not _is_already_fresh(last_ts, target_date))

    if need_fetch:
        # Keyless direct CSV from SqueezeMetrics (same file the Playwright
        # click downloads); fall through to the browser path on failure.
        try:
            import requests as _requests

            resp = _requests.get(
                "https://squeezemetrics.com/monitor/static/DIX.csv",
                timeout=30,
                headers={"User-Agent": "daily_monitor/2.5"},
            )
            resp.raise_for_status()
            if b"date" in resp.content[:64].lower() and b"gex" in resp.content[:64].lower():
                # Parse + validate the payload in a temp file first; only
                # a valid payload may replace the good cache.
                tmp_path = csv_path.with_suffix(csv_path.suffix + ".candidate")
                tmp_path.write_bytes(resp.content)
                try:
                    gex_new, dix_new = _read_gex_csv(tmp_path)
                    reason = _validate_gex(gex_new, dix_new, gex_c)
                    if reason is not None:
                        res.warnings.append(f"gex_validation_rejected:{reason}")
                    else:
                        _atomic_replace_bytes(csv_path, resp.content)
                        gex_c, dix_c = gex_new, dix_new
                        last_ts = gex_c.index.max() if not gex_c.empty else None
                        need_fetch = force or not _is_already_fresh(last_ts, target_date)
                        if not need_fetch:
                            res.warnings.append("gex_direct_csv_source:squeezemetrics")
                finally:
                    tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            res.warnings.append(f"gex_direct_csv_failed:{type(exc).__name__}")

    if need_fetch:
        node, node_path = _find_node_and_node_path()
        if not node or not GEX_SCRIPT_PATH.exists():
            res.warnings.append("gex_playwright_unavailable:using_cache")
        else:
            env = dict(os.environ)
            if node_path:
                env["NODE_PATH"] = node_path
            GEX_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            # Browser downloads to a candidate file; validate before it
            # may replace the good cache.
            candidate = csv_path.with_suffix(csv_path.suffix + ".candidate")
            cmd = [
                node,
                str(GEX_SCRIPT_PATH),
                "--output",
                str(candidate),
                "--user-data-dir",
                str(GEX_PROFILE_DIR),
                "--headless",
                "1",
            ]
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=75, check=False)
                if proc.returncode == 0 and candidate.exists():
                    gex_new, dix_new = _read_gex_csv(candidate)
                    reason = _validate_gex(gex_new, dix_new, gex_c)
                    if reason is not None:
                        res.warnings.append(f"gex_validation_rejected:browser:{reason}")
                    else:
                        _atomic_replace_bytes(csv_path, candidate.read_bytes())
                        gex_c, dix_c = gex_new, dix_new
                else:
                    res.warnings.append(f"gex_browser_fetch_failed:rc={proc.returncode}")
            except Exception as exc:
                res.warnings.append(f"gex_browser_fetch_error:{type(exc).__name__}")
            finally:
                candidate.unlink(missing_ok=True)

    res.gex = gex_c
    res.dix = dix_c
    res.last_date = gex_c.index.max().strftime("%Y-%m-%d") if not gex_c.empty else None
    return res
