"""Historical evidence layer: forward returns, regime bucket stats, historical analogs, pillar IC."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config


def compute_forward_returns(
    prices: Dict[str, pd.Series],
    horizons: Sequence[int] = config.FWD_HORIZONS,
) -> Dict[str, pd.DataFrame]:
    """Compute forward returns fwd_{h}d and 63d forward max drawdown mdd63 per asset."""
    result: Dict[str, pd.DataFrame] = {}
    for asset, close in prices.items():
        if close is None or close.empty:
            result[asset] = pd.DataFrame()
            continue
        s = pd.to_numeric(close, errors="coerce").astype("float64")
        df = pd.DataFrame(index=s.index)
        for h in horizons:
            df[f"fwd_{h}d"] = s.shift(-h) / s - 1.0
        # 63d forward max drawdown: min(close[t+1..t+63]) / close[t] - 1, capped at 0 if never dips below close[t]
        future_min = s.shift(-1).iloc[::-1].rolling(63, min_periods=63).min().iloc[::-1]
        df["mdd63"] = (future_min / s - 1.0).clip(upper=0.0)
        result[asset] = df
    return result


def _summarize_series(s: pd.Series) -> Dict[str, Optional[float]]:
    clean = s.dropna()
    n = int(len(clean))
    if n == 0:
        return {"n": 0, "median": None, "mean": None, "win_rate": None, "p10": None}
    return {
        "n": n,
        "median": float(clean.median()),
        "mean": float(clean.mean()),
        "win_rate": float((clean > 0).mean()),
        "p10": float(clean.quantile(0.10)),
    }


def regime_bucket_stats(
    history: pd.DataFrame,
    fwd_map: Dict[str, pd.DataFrame],
    assets: Sequence[str] = ("SPY", "QQQ", "SMH"),
    horizons: Sequence[int] = config.FWD_HORIZONS,
) -> List[Dict[str, Any]]:
    """Compute forward return statistics grouped by regime_raw (composite valid & >= 4 pillars) + full benchmark."""
    valid_mask = (
        history["composite"].notna()
        & (history["available_pillars"] >= 4)
        & history["regime_raw"].notna()
    )
    base_idx = history.index[valid_mask]
    regimes = history.loc[base_idx, "regime_raw"]

    rows: List[Dict[str, Any]] = []
    buckets: List[tuple[str, pd.DatetimeIndex]] = []
    for reg in config.REGIME_ORDER:
        buckets.append((reg, base_idx[regimes == reg]))
    buckets.append(("全样本基准", base_idx))

    for label, idx in buckets:
        row: Dict[str, Any] = {"bucket": label, "n_days": int(len(idx)), "assets": {}}
        for asset in assets:
            fdf = fwd_map.get(asset)
            asset_stats: Dict[str, Any] = {}
            if fdf is None or fdf.empty or len(idx) == 0:
                for h in horizons:
                    asset_stats[f"fwd_{h}d"] = _summarize_series(pd.Series(dtype="float64"))
                asset_stats["mdd63_mean"] = None
            else:
                sub = fdf.reindex(idx)
                for h in horizons:
                    asset_stats[f"fwd_{h}d"] = _summarize_series(sub[f"fwd_{h}d"])
                mdd_clean = sub["mdd63"].dropna()
                asset_stats["mdd63_mean"] = float(mdd_clean.mean()) if len(mdd_clean) > 0 else None
            row["assets"][asset] = asset_stats
        rows.append(row)

    return rows


def find_historical_analogs(
    history: pd.DataFrame,
    fwd_map: Dict[str, pd.DataFrame],
    current_pillars: Dict[str, Optional[float]],
    eval_date: Optional[str] = None,
    top_k: int = config.ANALOG_TOP_K,
    exclude_recent: int = config.ANALOG_EXCLUDE_RECENT_DAYS,
    min_spacing: int = config.ANALOG_MIN_SPACING_DAYS,
) -> Dict[str, Any]:
    """Find top-K historical dates closest to the current 5-pillar vector by Euclidean distance."""
    p_cols = [f"pillar_{p}" for p in config.CORE_PILLARS]
    cur_vec = [current_pillars.get(p) for p in config.CORE_PILLARS]
    if any(v is None or pd.isna(v) for v in cur_vec):
        return {"analogs": [], "summary": {}, "note": "当前五支柱数据不全，无法计算历史类比"}

    cur_arr = np.array([float(v) for v in cur_vec], dtype="float64")
    if eval_date:
        hist_sub = history[history.index <= pd.Timestamp(eval_date)]
    else:
        hist_sub = history

    if len(hist_sub) <= exclude_recent:
        return {"analogs": [], "summary": {}, "note": "历史样本不足以排除近126个交易日"}

    cand_df = hist_sub.iloc[:-exclude_recent]
    valid_mask = cand_df[p_cols].notna().all(axis=1)
    valid_df = cand_df.loc[valid_mask]
    if valid_df.empty:
        return {"analogs": [], "summary": {}, "note": "无完整五支柱历史样本"}

    mat = valid_df[p_cols].to_numpy(dtype="float64")
    dists = np.linalg.norm(mat - cur_arr[None, :], axis=1)
    order = np.argsort(dists)

    # Map each date to integer trading-day position in hist_sub
    pos_map = {dt: i for i, dt in enumerate(hist_sub.index)}
    selected_positions: List[int] = []
    analogs: List[Dict[str, Any]] = []

    spy_fwd = fwd_map.get("SPY", pd.DataFrame())
    smh_fwd = fwd_map.get("SMH", pd.DataFrame())

    for idx_i in order:
        dt = valid_df.index[idx_i]
        pos = pos_map[dt]
        if any(abs(pos - prev_pos) < min_spacing for prev_pos in selected_positions):
            continue
        selected_positions.append(pos)

        def _val(df: pd.DataFrame, col: str) -> Optional[float]:
            if df.empty or dt not in df.index or col not in df.columns:
                return None
            v = df.at[dt, col]
            return None if pd.isna(v) else float(v)

        analogs.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "distance": round(float(dists[idx_i]), 3),
                "regime_raw": valid_df.at[dt, "regime_raw"],
                "composite": None if pd.isna(valid_df.at[dt, "composite"]) else float(valid_df.at[dt, "composite"]),
                "spy_fwd21": _val(spy_fwd, "fwd_21d"),
                "spy_fwd63": _val(spy_fwd, "fwd_63d"),
                "spy_mdd63": _val(spy_fwd, "mdd63"),
                "smh_fwd21": _val(smh_fwd, "fwd_21d"),
                "smh_fwd63": _val(smh_fwd, "fwd_63d"),
                "smh_mdd63": _val(smh_fwd, "mdd63"),
            }
        )
        if len(analogs) >= top_k:
            break

    def _agg(field_name: str) -> Dict[str, Optional[float]]:
        vals = [a[field_name] for a in analogs if a[field_name] is not None]
        if not vals:
            return {"n": 0, "median": None, "win_rate": None}
        arr = np.array(vals, dtype="float64")
        return {
            "n": len(vals),
            "median": float(np.median(arr)),
            "win_rate": float(np.mean(arr > 0)),
        }

    summary = {
        "n": len(analogs),
        "spy_fwd21": _agg("spy_fwd21"),
        "spy_fwd63": _agg("spy_fwd63"),
        "spy_mdd63_median": (
            float(np.median([a["spy_mdd63"] for a in analogs if a["spy_mdd63"] is not None]))
            if any(a["spy_mdd63"] is not None for a in analogs)
            else None
        ),
        "smh_fwd21": _agg("smh_fwd21"),
        "smh_fwd63": _agg("smh_fwd63"),
        "smh_mdd63_median": (
            float(np.median([a["smh_mdd63"] for a in analogs if a["smh_mdd63"] is not None]))
            if any(a["smh_mdd63"] is not None for a in analogs)
            else None
        ),
    }
    return {"analogs": analogs, "summary": summary}


def compute_pillar_ic(
    history: pd.DataFrame,
    spy_close: pd.Series,
    step: int = config.IC_STEP_DAYS,
    recent_window: int = config.IC_RECENT_WINDOW,
) -> List[Dict[str, Any]]:
    """Non-overlapping (every `step` trading days) Spearman IC of each pillar & composite vs SPY fwd21."""
    fwd21 = (spy_close.shift(-21) / spy_close - 1.0).reindex(history.index)
    targets = [(p, f"pillar_{p}", config.PILLAR_NAMES[p]) for p in config.CORE_PILLARS] + [
        ("COMPOSITE", "composite", "综合分")
    ]

    def _calc(x: pd.Series, y: pd.Series) -> Dict[str, Optional[float]]:
        df = pd.DataFrame({"x": x, "y": y}).dropna()
        n = int(len(df))
        if n < 5:
            return {"n": n, "ic": None, "p_value": None}
        res = spearmanr(df["x"].to_numpy(), df["y"].to_numpy())
        ic = None if pd.isna(res.statistic) else float(res.statistic)
        pval = None if pd.isna(res.pvalue) else float(res.pvalue)
        return {"n": n, "ic": ic, "p_value": pval}

    rows: List[Dict[str, Any]] = []
    full_idx = history.index[::step]
    recent_base = history.index[-recent_window:] if len(history) > recent_window else history.index
    recent_idx = recent_base[::step]

    for code, col, name_cn in targets:
        if col not in history.columns:
            continue
        full_res = _calc(history.loc[full_idx, col], fwd21.loc[full_idx])
        recent_res = _calc(history.loc[recent_idx, col], fwd21.loc[recent_idx])
        rows.append(
            {
                "id": code,
                "name_cn": name_cn,
                "full_ic": full_res["ic"],
                "full_p": full_res["p_value"],
                "full_n": full_res["n"],
                "recent_ic": recent_res["ic"],
                "recent_p": recent_res["p_value"],
                "recent_n": recent_res["n"],
            }
        )
    return rows


def phase_bucket_stats(
    history: pd.DataFrame,
    fwd_map: Dict[str, pd.DataFrame],
    assets: Sequence[str] = ("SPY", "SMH"),
) -> List[Dict[str, Any]]:
    """Compare forward returns across cycle phases (especially 低位恶化 vs 低位修复)."""
    if "phase" not in history.columns:
        return []
    valid_mask = (
        history["composite"].notna()
        & (history["available_pillars"] >= 4)
        & history["phase"].notna()
    )
    base_idx = history.index[valid_mask]
    phases = history.loc[base_idx, "phase"]
    order = ["低位恶化", "低位修复", "高位转弱", "平稳震荡", "顺风扩张"]
    rows: List[Dict[str, Any]] = []
    for ph in order:
        idx = base_idx[phases == ph]
        row: Dict[str, Any] = {"phase": ph, "n_days": int(len(idx)), "assets": {}}
        for asset in assets:
            fdf = fwd_map.get(asset)
            if fdf is None or fdf.empty or len(idx) == 0:
                row["assets"][asset] = {
                    "fwd_21d": _summarize_series(pd.Series(dtype="float64")),
                    "fwd_63d": _summarize_series(pd.Series(dtype="float64")),
                    "mdd63_mean": None,
                }
            else:
                sub = fdf.reindex(idx)
                mdd = sub["mdd63"].dropna()
                row["assets"][asset] = {
                    "fwd_21d": _summarize_series(sub["fwd_21d"]),
                    "fwd_63d": _summarize_series(sub["fwd_63d"]),
                    "mdd63_mean": float(mdd.mean()) if len(mdd) > 0 else None,
                }
        rows.append(row)
    return rows


def build_evidence(
    history: pd.DataFrame,
    prices: Dict[str, pd.Series],
    current_pillars: Dict[str, Optional[float]],
    eval_date: str,
) -> Dict[str, Any]:
    """Assemble full evidence bundle: forward returns, bucket stats, phase stats, analogs, pillar IC."""
    fwd_map = compute_forward_returns(prices)
    buckets = regime_bucket_stats(history, fwd_map)
    phases = phase_bucket_stats(history, fwd_map)
    analogs = find_historical_analogs(history, fwd_map, current_pillars, eval_date=eval_date)
    spy_close = prices.get("SPY", pd.Series(dtype="float64"))
    ic_table = compute_pillar_ic(history, spy_close) if not spy_close.empty else []
    return {
        "buckets": buckets,
        "phases": phases,
        "analogs": analogs,
        "ic": ic_table,
    }
