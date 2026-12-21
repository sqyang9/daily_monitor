"""Phase 1 & Phase 3: Validation framework, v2.4-vs-v2.5 ablation check, and 1999-2026 Long-Cycle Replay.

Evaluates:
1. High-Position Risk Alerts vs conditional same-high baseline (P_price >= 55, no alert) & pro-cyclical baseline.
2. Low-Position Opportunity Alerts vs conditional same-low baseline (P_price <= 42, no alert) & legacy '防守' bucket.
3. Incremental Information Ablation (v2.4 pure price/cross-asset vs v2.5 +Forward PE/ERP + NFCI/credit + O SNR smoothing).
4. Full 1999-2026 Historical Cycle Replay unlocking 2000 Dot-Com Bubble & 2007-2009 Global Financial Crisis
   via causal 1990+ macro-valuation series (^GSPC, ^VIX, DGS10, BAA10Y, AAA10Y, NFCI, T10Y2Y, Shiller CAPE).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import config, valuation
from .indicators import IndicatorBundle
from .pfso import (
    OPP_LEVEL_LABELS,
    PFSOResult,
    RISK_LEVEL_LABELS,
    _row_mean_min_valid,
    causal_rolling_pct,
    compute_pfso,
)
from .scoring import ScoringResult, rolling_z

MODERN_REPLAY_WINDOWS: List[Tuple[str, str, str]] = [
    ("2015–2016 盈利与汇率冲击", "2015-05-01", "2016-04-29"),
    ("2018 Q4 联储缩表流动性冲击", "2018-08-15", "2019-02-28"),
    ("2020 Q1 疫情流动性危机与出清", "2020-01-15", "2020-05-29"),
    ("2021 Q4–2022 高通胀加息熊市", "2021-11-01", "2022-11-30"),
    ("2023 Q1 硅谷银行局部信用冲击", "2023-01-15", "2023-05-31"),
    ("2024 Q3 日元套息平仓闪崩", "2024-06-15", "2024-09-30"),
    ("2025–2026 关税与AI高波样本", "2025-01-02", "2026-12-31"),
]

LONG_CYCLE_REPLAY_WINDOWS: List[Tuple[str, str, str]] = [
    ("2000–2002 互联网泡沫破灭", "1999-10-01", "2002-11-29"),
    ("2007–2009 全球金融危机", "2007-07-01", "2009-05-29"),
]


def compute_excursion_metrics(close: pd.Series) -> pd.DataFrame:
    """Forward metrics with causal t+1 entry (fatal-1): entry at t+1 close."""
    s = pd.to_numeric(close, errors="coerce").astype("float64")
    df = pd.DataFrame(index=s.index)
    entry = s.shift(-1)
    for h in (5, 21, 63, 126):
        df[f"fwd_{h}d"] = s.shift(-1 - h) / entry - 1.0

    fut_min63 = s.shift(-2).iloc[::-1].rolling(63, min_periods=63).min().iloc[::-1]
    fut_max63 = s.shift(-2).iloc[::-1].rolling(63, min_periods=63).max().iloc[::-1]
    fut_min126 = s.shift(-2).iloc[::-1].rolling(126, min_periods=126).min().iloc[::-1]
    df["mae_63d"] = (fut_min63 / entry - 1.0).clip(upper=0.0)
    df["mfe_63d"] = (fut_max63 / entry - 1.0).clip(lower=0.0)
    df["mae_126d"] = (fut_min126 / entry - 1.0).clip(upper=0.0)
    return df


def extract_signal_episodes(
    level_series: pd.Series,
    min_level: int = 1,
    cooldown: int = config.VAL_SIGNAL_COOLDOWN_DAYS,
) -> pd.DatetimeIndex:
    """De-cluster consecutive daily alert flags into independent onset episodes spaced >= `cooldown` trading days."""
    active = (level_series >= min_level).fillna(False).to_numpy(dtype=bool)
    idx = level_series.index
    picked: List[pd.Timestamp] = []
    last_pos = -cooldown - 1
    for i, flag in enumerate(active):
        if flag and (i - last_pos) >= cooldown:
            picked.append(idx[i])
            last_pos = i
    return pd.DatetimeIndex(picked)


def _block_bootstrap_lift_ci(
    alert_hits: np.ndarray,
    base_hits: np.ndarray,
    n_boot: int = config.VAL_BOOTSTRAP_BLOCKS,
    block_len: int = config.VAL_BOOTSTRAP_BLOCK_LEN,
) -> Tuple[Optional[float], Optional[float]]:
    na, nb = len(alert_hits), len(base_hits)
    if na < 8 or nb < 20:
        return None, None
    rng = np.random.default_rng(2026)

    def _sample_mean(arr: np.ndarray) -> float:
        n = len(arr)
        bl = min(block_len, max(1, n // 3))
        n_blocks = max(1, int(np.ceil(n / bl)))
        starts = rng.integers(0, max(1, n - bl + 1), size=n_blocks)
        chunks = [arr[s : s + bl] for s in starts]
        samp = np.concatenate(chunks)[:n]
        return float(np.mean(samp))

    lifts: List[float] = []
    for _ in range(n_boot):
        pa = _sample_mean(alert_hits)
        pb = _sample_mean(base_hits)
        if pb > 1e-6:
            lifts.append(pa / pb)
    if len(lifts) < 20:
        return None, None
    arr_l = np.array(lifts, dtype="float64")
    return float(np.quantile(arr_l, 0.05)), float(np.quantile(arr_l, 0.95))


def find_major_drawdown_peaks(
    spy_close: pd.Series,
    valid_start: pd.Timestamp,
    dd_thresh: float = config.VAL_DRAWDOWN_SEVERE_THRESH,
    min_gap: int = 126,
) -> List[Dict[str, Any]]:
    """Identify distinct major market drawdown episodes (peak-to-trough <= -10%) within valid scoring window."""
    s = spy_close.loc[spy_close.index >= valid_start].dropna()
    if len(s) < 126:
        return []

    roll_max = s.rolling(252, min_periods=63).max()
    dd = s / roll_max - 1.0

    episodes: List[Dict[str, Any]] = []
    last_trough_pos = -min_gap - 1

    i = 0
    while i < len(s):
        if dd.iloc[i] <= dd_thresh and (i - last_trough_pos) >= min_gap:
            end_search = min(len(s), i + 160)
            trough_rel = int(np.argmin(dd.iloc[i:end_search].to_numpy()))
            trough_pos = i + trough_rel
            pk_start = max(0, i - 180)
            peak_rel = int(np.argmax(s.iloc[pk_start : trough_pos + 1].to_numpy()))
            peak_pos = pk_start + peak_rel
            peak_px = float(s.iloc[peak_pos])

            cross5_pos = trough_pos
            for k in range(peak_pos + 1, trough_pos + 1):
                if float(s.iloc[k]) / peak_px - 1.0 <= -0.05:
                    cross5_pos = k
                    break

            episodes.append(
                {
                    "peak_date": s.index[peak_pos],
                    "peak_pos": peak_pos,
                    "cross5_date": s.index[cross5_pos],
                    "cross5_pos": cross5_pos,
                    "trough_date": s.index[trough_pos],
                    "trough_pos": trough_pos,
                    "max_dd": float(s.iloc[trough_pos] / peak_px - 1.0),
                }
            )
            last_trough_pos = trough_pos
            i = trough_pos + 42
        else:
            i += 1
    return episodes


def validate_risk_alerts(
    pfso_res: PFSOResult,
    scoring_res: ScoringResult,
    spy_close: pd.Series,
    spy_exc: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate High-Position Risk Alerts against same-high non-alert baseline & pro-cyclical baseline."""
    ph = pfso_res.history
    p_ref_col = "P_price" if ("P_price" in ph.columns and ph["P_price"].notna().any()) else "P"
    valid_mask = ph[p_ref_col].notna() & ph["F"].notna() & spy_exc["mae_63d"].notna()
    sub_ph = ph.loc[valid_mask]
    sub_exc = spy_exc.loc[valid_mask]

    if sub_ph.empty:
        return {"rows": [], "major_events": {}}

    high_no_alert = (sub_ph[p_ref_col] >= config.RISK_ALERT_L1_MIN_P) & (sub_ph["risk_level"] == 0)
    base_mae63 = sub_exc.loc[high_no_alert, "mae_63d"]
    base_mae126 = sub_exc.loc[high_no_alert, "mae_126d"].dropna()
    base_hit5 = float((base_mae63 <= config.VAL_DRAWDOWN_MOD_THRESH).mean()) if len(base_mae63) > 0 else None
    base_hit10_126 = float((base_mae126 <= config.VAL_DRAWDOWN_SEVERE_THRESH).mean()) if len(base_mae126) > 0 else None
    base_arr5 = (base_mae63 <= config.VAL_DRAWDOWN_MOD_THRESH).to_numpy(dtype="float64")

    comp_valid = scoring_res.history["composite"].reindex(sub_ph.index)
    procyc_mask = comp_valid <= -0.25

    def _eval_group(label: str, day_mask: pd.Series, level_for_ep: Optional[int] = None) -> Dict[str, Any]:
        days_idx = sub_ph.index[day_mask]
        if level_for_ep is not None:
            ep_idx = extract_signal_episodes(sub_ph["risk_level"], min_level=level_for_ep)
        else:
            ep_idx = extract_signal_episodes(day_mask.astype(int), min_level=1)

        mae63_days = sub_exc.loc[days_idx, "mae_63d"]
        mae63_eps = sub_exc.reindex(ep_idx)["mae_63d"].dropna()
        mae126_eps = sub_exc.reindex(ep_idx)["mae_126d"].dropna()
        use_mae63 = mae63_eps if len(mae63_eps) >= 3 else mae63_days
        use_mae126 = mae126_eps if len(mae126_eps) >= 3 else sub_exc.loc[days_idx, "mae_126d"].dropna()

        n_ep = int(len(mae63_eps))
        n_days = int(len(mae63_days))
        if len(use_mae63) == 0:
            return {
                "group": label,
                "n_episodes": n_ep,
                "n_days": n_days,
                "mae63_median": None,
                "hit_5pct": None,
                "hit_10pct": None,
                "false_alarm": None,
                "lift_10pct": None,
                "lift_ci": None,
            }

        hit5 = float((use_mae63 <= config.VAL_DRAWDOWN_MOD_THRESH).mean())
        hit10 = float((use_mae126 <= config.VAL_DRAWDOWN_SEVERE_THRESH).mean()) if len(use_mae126) else None
        fa = float(1.0 - hit5)
        lift_5 = (hit5 / base_hit5) if (base_hit5 and base_hit5 > 1e-6) else None
        ci_lo, ci_hi = _block_bootstrap_lift_ci(
            (mae63_days <= config.VAL_DRAWDOWN_MOD_THRESH).to_numpy(dtype="float64"),
            base_arr5,
        )
        return {
            "group": label,
            "n_episodes": n_ep,
            "n_days": n_days,
            "mae63_median": float(use_mae63.median()),
            "hit_5pct": hit5,
            "hit_10pct": hit10,
            "false_alarm": fa,
                "lift_5pct": lift_5,
            "lift_10pct": lift_5,  # legacy alias; value is the 5% lift
            "lift_ci": (ci_lo, ci_hi) if (ci_lo is not None and ci_hi is not None) else None,
        }

    rows = [
        _eval_group("高位风险预警 · 二级（结构背离）", sub_ph["risk_level"] >= 2, level_for_ep=2),
        _eval_group("高位风险预警 · 一级及以上（全部预警）", sub_ph["risk_level"] >= 1, level_for_ep=1),
        {
            "group": "同高位未预警基准（P_price≥55 且无预警）",
            "n_episodes": 0,
            "n_days": int(high_no_alert.sum()),
            "mae63_median": float(base_mae63.median()) if len(base_mae63) else None,
            "hit_5pct": base_hit5,
            "hit_10pct": base_hit10_126,
            "false_alarm": float(1.0 - base_hit5) if base_hit5 is not None else None,
            "lift_10pct": 1.0,
            "lift_ci": None,
        },
        _eval_group("原顺周期谨慎/防守触发（综合≤-0.25）", procyc_mask, level_for_ep=None),
    ]

    valid_start = sub_ph.index[0]
    s_sub = spy_close.loc[spy_close.index >= valid_start].dropna()
    major_peaks = find_major_drawdown_peaks(spy_close, valid_start)
    detected = 0
    lead_days_list: List[int] = []
    procyc_leads: List[int] = []

    rl_aligned = ph["risk_level"].reindex(s_sub.index).fillna(0)
    comp_aligned = scoring_res.history["composite"].reindex(s_sub.index)

    for ep in major_peaks:
        c5 = ep["cross5_pos"]
        pk = ep["peak_pos"]
        win_lo = max(0, pk - 63)
        alert_slice = rl_aligned.iloc[win_lo : c5 + 1]
        hit_positions = np.where(alert_slice.to_numpy() >= 1)[0]
        if len(hit_positions) > 0:
            detected += 1
            first_alert_pos = win_lo + int(hit_positions[0])
            lead_days_list.append(int(c5 - first_alert_pos))

        pc_slice = comp_aligned.iloc[pk : ep["trough_pos"] + 1]
        pc_hits = np.where((pc_slice <= -0.25).fillna(False).to_numpy())[0]
        if len(pc_hits) > 0:
            first_pc_pos = pk + int(pc_hits[0])
            procyc_leads.append(int(c5 - first_pc_pos))

    n_major = len(major_peaks)
    major_info = {
        "n_major_drawdowns": n_major,
        "detected_before_5pct": detected,
        "miss_rate": float(1.0 - detected / n_major) if n_major > 0 else None,
        "median_lead_days_vs_5pct": float(np.median(lead_days_list)) if lead_days_list else None,
        "procyc_median_lead_days_vs_5pct": float(np.median(procyc_leads)) if procyc_leads else None,
    }
    return {"rows": rows, "major_events": major_info}


def validate_opportunity_alerts(
    pfso_res: PFSOResult,
    scoring_res: ScoringResult,
    spy_exc: pd.DataFrame,
    smh_exc: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Evaluate Low-Position Opportunity Alerts vs same-low non-alert baseline & legacy '防守' bucket."""
    ph = pfso_res.history
    p_ref_col = "P_price" if ("P_price" in ph.columns and ph["P_price"].notna().any()) else "P"
    valid_mask = ph[p_ref_col].notna() & ph["O"].notna() & spy_exc["fwd_63d"].notna()
    sub_ph = ph.loc[valid_mask]
    sub_spy = spy_exc.loc[valid_mask]
    sub_smh = smh_exc.reindex(sub_ph.index) if (smh_exc is not None and not smh_exc.empty) else pd.DataFrame(index=sub_ph.index)

    if sub_ph.empty:
        return {"rows": []}

    low_no_alert = (sub_ph[p_ref_col] <= config.OPP_ALERT_L1_MAX_P) & (sub_ph["opp_level"] == 0)
    base_63_med = float(sub_spy.loc[low_no_alert, "fwd_63d"].median()) if low_no_alert.sum() > 0 else None
    defensive_mask = (scoring_res.history["composite"].reindex(sub_ph.index) <= -0.75).fillna(False)

    def _summarize_opp(label: str, mask: pd.Series, level_for_ep: Optional[int] = None, is_base: bool = False) -> Dict[str, Any]:
        days_idx = sub_ph.index[mask]
        if is_base:
            ep_idx = pd.DatetimeIndex([])
        elif level_for_ep is not None:
            ep_idx = extract_signal_episodes(sub_ph["opp_level"], min_level=level_for_ep)
        else:
            ep_idx = extract_signal_episodes(mask.astype(int), min_level=1)

        sp = sub_spy.loc[days_idx]
        sm = sub_smh.loc[days_idx] if "fwd_63d" in sub_smh.columns else pd.DataFrame()

        def _med(df: pd.DataFrame, col: str) -> Optional[float]:
            if df.empty or col not in df.columns:
                return None
            c = df[col].dropna()
            return float(c.median()) if len(c) else None

        f21 = sp["fwd_21d"].dropna() if not sp.empty else pd.Series(dtype="float64")
        f63 = sp["fwd_63d"].dropna() if not sp.empty else pd.Series(dtype="float64")
        f126 = sp["fwd_126d"].dropna() if not sp.empty else pd.Series(dtype="float64")
        mae63 = sp["mae_63d"].dropna() if not sp.empty else pd.Series(dtype="float64")
        mfe63 = sp["mfe_63d"].dropna() if not sp.empty else pd.Series(dtype="float64")

        med63 = float(f63.median()) if len(f63) else None
        excess63 = (med63 - base_63_med) if (med63 is not None and base_63_med is not None and not is_base) else (0.0 if is_base else None)

        return {
            "group": label,
            "n_episodes": int(len(ep_idx)),
            "n_days": int(len(days_idx)),
            "fwd21_med": float(f21.median()) if len(f21) else None,
            "fwd63_med": med63,
            "win63": float((f63 > 0).mean()) if len(f63) else None,
            "fwd126_med": float(f126.median()) if len(f126) else None,
            "win126": float((f126 > 0).mean()) if len(f126) else None,
            "mae63_med": float(mae63.median()) if len(mae63) else None,
            "mfe63_med": float(mfe63.median()) if len(mfe63) else None,
            "p10_63": float(f63.quantile(0.10)) if len(f63) else None,
            "excess63_vs_low_base": excess63,
            "smh63_med": _med(sm, "fwd_63d"),
        }

    rows = [
        _summarize_opp("低位机会预警 · 二级（出清修复）", sub_ph["opp_level"] >= 2, level_for_ep=2),
        _summarize_opp("低位机会预警 · 一级及以上（全部机会）", sub_ph["opp_level"] >= 1, level_for_ep=1),
        _summarize_opp("同低位未触发基准（P_price≤42 且无机会信号）", low_no_alert, is_base=True),
        _summarize_opp("原顺周期「防守」桶（综合≤-0.75）", defensive_mask, level_for_ep=None),
    ]
    return {"rows": rows}


def _read_simple_csv(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype="float64")
    try:
        df = pd.read_csv(path)
        if df.empty or "date" not in df.columns or "value" not in df.columns:
            return pd.Series(dtype="float64")
        s = pd.Series(pd.to_numeric(df["value"], errors="coerce").values, index=pd.to_datetime(df["date"], errors="coerce"))
        s = s[s.index.notna()].dropna()
        return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        return pd.Series(dtype="float64")


def build_long_cycle_macro_replay(
    lc_dir: Path = valuation.LONG_CYCLE_CACHE_DIR,
    fred_dir: Path = config.MONITOR_DIR / "cache" / "fred",
    shiller_csv: Path = valuation.VAL_DATA_DIR / "sp500_shiller_raw.csv",
) -> List[Dict[str, Any]]:
    """Run strictly causal 1990-2012 Macro-Valuation P/F/S/O replay for 2000 Dot-Com & 2007-2009 GFC."""
    gspc = _read_simple_csv(lc_dir / "GSPC_1990.csv")
    vix = _read_simple_csv(lc_dir / "VIX_1990.csv")
    dgs10 = _read_simple_csv(fred_dir / "dgs10.csv")
    dfii10 = _read_simple_csv(fred_dir / "dfii10.csv")
    baa10y = _read_simple_csv(fred_dir / "baa10y.csv")
    aaa10y = _read_simple_csv(fred_dir / "aaa10y.csv")
    nfci = _read_simple_csv(fred_dir / "nfci.csv")
    t10y2y = _read_simple_csv(fred_dir / "t10y2y.csv")

    if gspc.empty or vix.empty or dgs10.empty or baa10y.empty or gspc.index.min().year > 1995:
        return []

    cal = gspc.index
    def _al(s: pd.Series, lim: int = 10) -> pd.Series:
        if s.empty:
            return pd.Series(np.nan, index=cal, dtype="float64")
        return s.reindex(cal.union(s.index)).sort_index().ffill(limit=lim).reindex(cal)

    vix_a = _al(vix, 5)
    dgs_a = _al(dgs10, 10)
    baa_a = _al(baa10y, 10)
    qual_a = baa_a - _al(aaa10y, 10)
    nfci_a = _al(nfci, 15)
    curve_a = _al(t10y2y, 10)
    cape, ecy = valuation.build_causal_shiller_cape(gspc, dgs10, dfii10, shiller_csv=shiller_csv)
    nom_erp = (100.0 / cape.replace(0.0, np.nan)) - dgs_a

    # 1. Long-cycle P (Price + CAPE/ERP Valuation)
    t1_lc = (gspc / gspc.rolling(200, min_periods=150).mean() - 1.0) * 100.0
    t2_lc = gspc.pct_change(63, fill_method=None) * 100.0
    t5_lc = (gspc / gspc.rolling(252, min_periods=63).max() - 1.0) * 100.0
    rv20_lc = np.log(gspc / gspc.shift(1)).rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0) * 100.0

    P_price_lc = _row_mean_min_valid(
        [
            causal_rolling_pct(t5_lc, 756, 252),
            causal_rolling_pct(t1_lc, 756, 252),
            causal_rolling_pct(t2_lc / rv20_lc.clip(lower=5.0), 756, 252),
        ],
        min_valid=2,
    )
    P_val_lc = _row_mean_min_valid(
        [
            causal_rolling_pct(cape, 1764, 504),
            causal_rolling_pct(-nom_erp, 1764, 504),
            causal_rolling_pct(-ecy, 1764, 504),
        ],
        min_valid=1,
    )
    P_lc = 0.60 * P_price_lc + 0.40 * P_val_lc.fillna(50.0)

    # 2. Long-cycle S (Stress composite)
    z_vix = rolling_z(np.log(vix_a.where(vix_a > 0)), 756, 252, sign=-1)
    z_vrp = rolling_z(vix_a - rv20_lc, 756, 252, sign=+1)
    z_baa_lvl = rolling_z(baa_a, 756, 252, sign=-1)
    z_baa20 = rolling_z(baa_a.diff(20), 756, 252, sign=-1)
    z_qual20 = rolling_z(qual_a.diff(20), 756, 252, sign=-1)
    z_nfci = _row_mean_min_valid([rolling_z(nfci_a, 756, 252, sign=-1), rolling_z(nfci_a.diff(20), 756, 252, sign=-1)], 1)
    z_t1 = rolling_z(t1_lc, 756, 252, sign=+1)
    z_t2 = rolling_z(t2_lc, 756, 252, sign=+1)
    z_rate21 = rolling_z(dgs_a.diff(21), 756, 252, sign=-1)

    comp_lc = (
        0.28 * _row_mean_min_valid([z_vix, z_vrp], 1)
        + 0.27 * _row_mean_min_valid([z_baa_lvl, z_baa20, z_qual20], 1)
        + 0.25 * _row_mean_min_valid([z_t1, z_t2], 1)
        + 0.20 * _row_mean_min_valid([z_nfci, z_rate21], 1)
    )
    S_lc = pd.Series(ndtr(-comp_lc.to_numpy(dtype="float64") / 0.65) * 100.0, index=cal)

    # 3. Long-cycle F (Credit, NFCI, ERP/Rate compression & negative-ERP bubble stretch)
    z_cred_lc = _row_mean_min_valid([z_baa20, z_qual20, z_baa_lvl], 1)
    rho_c = z_t2.rolling(252, min_periods=63).corr(z_cred_lc).clip(0.15, 0.85).fillna(0.45)
    div_cred = rho_c * z_t2 - z_cred_lc
    div_fci = np.maximum(0.40 * z_t2.clip(lower=0.0), 0.35 * z_t2) - z_nfci
    erp_comp = rolling_z((-nom_erp).diff(42), 1260, 252, sign=+1) * ((P_val_lc - 45.0) / 40.0).clip(0.0, 1.3)
    neg_erp_stretch = ((-nom_erp - 1.50).clip(lower=0.0) * 0.55).where(z_t2 > -0.25, 0.0)
    curve_warn = (-rolling_z(curve_a, 1260, 252, sign=+1)).clip(lower=0.0) * 0.45
    div_val_rate = erp_comp.fillna(0.0) + neg_erp_stretch.fillna(0.0) + curve_warn.fillna(0.0)

    raw_div_lc = _row_mean_min_valid([div_cred, div_fci, div_val_rate], 2)
    val_amp = (0.85 + 0.35 * (P_val_lc.fillna(50.0) / 100.0)).clip(0.85, 1.25)
    raw_div_lc = raw_div_lc * np.where(raw_div_lc > 0, val_amp, 1.0)
    z_F_lc = rolling_z(raw_div_lc, 1260, 252, sign=+1)
    gate_hi = ((P_price_lc - 25.0) / 45.0).clip(0.20, 1.0)
    F_lc = pd.Series(ndtr(z_F_lc.to_numpy(dtype="float64")) * 100.0, index=cal) * gate_hi
    div_cnt = pd.DataFrame({"c": div_cred, "n": div_fci, "v": div_val_rate}, index=cal).ge(0.50).sum(axis=1)

    risk_l1 = ((P_lc >= 55.0) & (F_lc >= 65.0)).astype(int).rolling(2).min().fillna(0).astype(bool)
    risk_l2 = ((P_lc >= 60.0) & (F_lc >= 75.0) & (div_cnt >= 2)).astype(int).rolling(2).min().fillna(0).astype(bool)
    risk_lvl = pd.Series(0, index=cal, dtype="int64").where(~risk_l1, 1).where(~risk_l2, 2)

    # 4. Long-cycle O (Smoothed marginal stabilization + Systemic Credit Contagion & Bubble-Valuation Vetoes)
    neg_zv = -z_vix
    vmax20 = neg_zv.rolling(20, min_periods=5).max()
    rep_v = 0.5 * ((vmax20 - neg_zv).clip(lower=0.0) * (vmax20.clip(lower=0.0) / (1.0 + vmax20.clip(lower=0.0)))) + 0.5 * (z_vix - z_vix.shift(10))
    rep_c = _row_mean_min_valid([z_baa20 - z_baa20.shift(10), z_qual20 - z_qual20.shift(10)], 1)
    rep_n = z_nfci - z_nfci.shift(10)
    raw_rep_lc = _row_mean_min_valid([rep_v, rep_c, rep_n], 2).ewm(span=8, min_periods=2).mean()
    z_O_lc = rolling_z(raw_rep_lc, 756, 252, sign=+1)
    gate_lo = ((65.0 - P_price_lc) / 35.0).clip(0.0, 1.0)
    s_pk15 = S_lc.rolling(15, min_periods=1).max()
    s_gate = ((s_pk15 - 40.0) / 30.0).clip(0.25, 1.0)

    # Systemic contagion veto (credit spreads or NFCI still expanding over 42-63d) + Bubble valuation veto (ERP still negative at high CAPE)
    sys_credit_contagion = (
        ((z_baa20 <= -1.25) & ((z_baa20 - z_baa20.shift(5)) <= -0.20))
        | (baa_a.diff(63) >= 0.40)
        | ((nfci_a >= 0.15) & (nfci_a.diff(42) >= 0.08))
    ).fillna(False)
    bubble_val_veto = ((nom_erp <= -0.50) & (P_val_lc >= 75.0)).fillna(False)
    veto_lc = sys_credit_contagion | bubble_val_veto

    O_lc = (
        pd.Series(ndtr(z_O_lc.to_numpy(dtype="float64")) * 100.0, index=cal)
        * gate_lo
        * s_gate
        * np.where(veto_lc, 0.52, 1.0)
    ).ewm(span=6, min_periods=1).mean()

    opp_l1 = ((P_price_lc <= 35.0) & (s_pk15 >= 68.0) & (O_lc >= 58.0) & (~veto_lc)).astype(int).rolling(3).min().fillna(0).astype(bool)
    opp_l2 = ((P_price_lc <= 30.0) & (s_pk15 >= 72.0) & (O_lc >= 68.0) & (~veto_lc)).astype(int).rolling(3).min().fillna(0).astype(bool)
    opp_lvl = pd.Series(0, index=cal, dtype="int64").where(~opp_l1, 1).where(~opp_l2, 2)

    exc = compute_excursion_metrics(gspc)
    rows: List[Dict[str, Any]] = []
    for title, start_dt, end_dt in LONG_CYCLE_REPLAY_WINDOWS:
        s_win = gspc.loc[(gspc.index >= pd.Timestamp(start_dt)) & (gspc.index <= pd.Timestamp(end_dt))].dropna()
        if len(s_win) < 30:
            continue
        dd_win = s_win / s_win.cummax() - 1.0
        trough_dt = dd_win.idxmin()
        max_dd = float(dd_win.min())
        peak_dt = s_win.loc[:trough_dt].idxmax()

        pre_start = peak_dt - pd.Timedelta(days=150)
        pre_idx = cal[(cal >= pre_start) & (cal <= trough_dt)]
        r_slice = risk_lvl.reindex(pre_idx)
        r_days = r_slice[r_slice >= 1]
        first_r = r_days.index[0].strftime("%Y-%m-%d") if not r_days.empty else "未触发"
        max_r = int(r_slice.max()) if not r_slice.empty else 0
        pk_F = float(F_lc.reindex(pre_idx).max())

        pk_cape = float(cape.at[peak_dt]) if (peak_dt in cape.index and pd.notna(cape.at[peak_dt])) else None
        pk_erp = float(nom_erp.at[peak_dt]) if (peak_dt in nom_erp.index and pd.notna(nom_erp.at[peak_dt])) else None
        val_tag = f"CAPE {pk_cape:.1f}x / ERP {pk_erp:+.1f}%" if (pk_cape is not None and pk_erp is not None) else "—"

        # Look for first L2 (or L1 near trough) Opportunity Alert after initial -15% bear leg
        after_pk_idx = s_win.loc[s_win.index > peak_dt].index
        o_slice_l2 = opp_lvl.reindex(after_pk_idx)
        o_days = o_slice_l2[o_slice_l2 >= 2]
        if o_days.empty:
            o_days = o_slice_l2[o_slice_l2 >= 1]
        if not o_days.empty:
            first_o_ts = o_days.index[0]
            first_o = first_o_ts.strftime("%Y-%m-%d")
            max_o = int(o_slice_l2.max())
            o_fwd63 = float(exc.at[first_o_ts, "fwd_63d"]) if pd.notna(exc.at[first_o_ts, "fwd_63d"]) else None
            o_mae63 = float(exc.at[first_o_ts, "mae_63d"]) if pd.notna(exc.at[first_o_ts, "mae_63d"]) else None
        else:
            first_o, max_o, o_fwd63, o_mae63 = "未触发", 0, None, None

        rows.append(
            {
                "episode": title,
                "peak_to_trough": f"{peak_dt.strftime('%Y-%m')} → {trough_dt.strftime('%Y-%m')}",
                "val_regime": val_tag,
                "spy_max_dd": max_dd,
                "first_risk_alert": first_r,
                "max_risk_label": RISK_LEVEL_LABELS.get(max_r, "无"),
                "peak_F": pk_F,
                "peak_S": float(S_lc.reindex(s_win.index).max()),
                "first_opp_alert": first_o,
                "max_opp_label": OPP_LEVEL_LABELS.get(max_o, "无"),
                "opp_spy_fwd63": o_fwd63,
                "opp_spy_mae63": o_mae63,
            }
        )
    return rows


def build_historical_replay(
    pfso_res: PFSOResult,
    spy_close: pd.Series,
    spy_exc: pd.DataFrame,
    bundle: Optional[IndicatorBundle] = None,
) -> List[Dict[str, Any]]:
    """Combine 2000 & 2008 long-cycle macro-valuation replay with 2015-2026 full 22-indicator replay."""
    rows: List[Dict[str, Any]] = list(build_long_cycle_macro_replay())
    ph = pfso_res.history
    aux = bundle.aux if bundle is not None else {}
    fpe_s = aux.get("VAL_SPY_FPE", pd.Series(dtype="float64"))
    erp_s = aux.get("VAL_SPY_ERP", pd.Series(dtype="float64"))
    cape_s = aux.get("VAL_CAPE", pd.Series(dtype="float64"))
    ecy_s = aux.get("VAL_ECY", pd.Series(dtype="float64"))

    for title, start_dt, end_dt in MODERN_REPLAY_WINDOWS:
        s_win = spy_close.loc[(spy_close.index >= pd.Timestamp(start_dt)) & (spy_close.index <= pd.Timestamp(end_dt))].dropna()
        ph_win = ph.reindex(s_win.index)
        if len(s_win) < 15 or ph_win["S"].dropna().empty:
            continue

        roll_pk = s_win.cummax()
        dd_win = s_win / roll_pk - 1.0
        trough_dt = dd_win.idxmin()
        max_dd = float(dd_win.min())
        peak_dt = s_win.loc[:trough_dt].idxmax()

        val_tag = "—"
        if not fpe_s.empty and peak_dt in fpe_s.index and pd.notna(fpe_s.at[peak_dt]):
            erpv = erp_s.at[peak_dt] if (peak_dt in erp_s.index and pd.notna(erp_s.at[peak_dt])) else None
            val_tag = f"FwdPE {float(fpe_s.at[peak_dt]):.1f}x" + (f" / ERP {float(erpv):+.1f}%" if erpv is not None else "")
        elif not cape_s.empty and peak_dt in cape_s.index and pd.notna(cape_s.at[peak_dt]):
            ecyv = ecy_s.at[peak_dt] if (peak_dt in ecy_s.index and pd.notna(ecy_s.at[peak_dt])) else None
            val_tag = f"CAPE {float(cape_s.at[peak_dt]):.1f}x" + (f" / ECY {float(ecyv):+.1f}%" if ecyv is not None else "")

        pre_start = peak_dt - pd.Timedelta(days=90)
        pre_ph = ph.loc[(ph.index >= pre_start) & (ph.index <= trough_dt)]
        risk_days = pre_ph[pre_ph["risk_level"] >= 1]
        first_risk_dt = risk_days.index[0].strftime("%Y-%m-%d") if not risk_days.empty else "未触发"
        max_risk_lvl = int(pre_ph["risk_level"].max()) if not pre_ph.empty else 0
        peak_F = float(pre_ph["F"].max()) if not pre_ph["F"].dropna().empty else None
        peak_S = float(ph_win["S"].max()) if not ph_win["S"].dropna().empty else None

        opp_after_peak = ph_win.loc[ph_win.index > peak_dt]
        opp_days = opp_after_peak[opp_after_peak["opp_level"] >= 1]
        if not opp_days.empty:
            first_opp_ts = opp_days.index[0]
            first_opp_dt = first_opp_ts.strftime("%Y-%m-%d")
            max_opp_lvl = int(opp_days["opp_level"].max())
            opp_fwd63 = (
                float(spy_exc.at[first_opp_ts, "fwd_63d"])
                if (first_opp_ts in spy_exc.index and pd.notna(spy_exc.at[first_opp_ts, "fwd_63d"]))
                else None
            )
            opp_mae63 = (
                float(spy_exc.at[first_opp_ts, "mae_63d"])
                if (first_opp_ts in spy_exc.index and pd.notna(spy_exc.at[first_opp_ts, "mae_63d"]))
                else None
            )
        else:
            first_opp_dt, max_opp_lvl, opp_fwd63, opp_mae63 = "未触发", 0, None, None

        rows.append(
            {
                "episode": title,
                "peak_to_trough": f"{peak_dt.strftime('%Y-%m')} → {trough_dt.strftime('%Y-%m')}",
                "val_regime": val_tag,
                "spy_max_dd": max_dd,
                "first_risk_alert": first_risk_dt,
                "max_risk_label": RISK_LEVEL_LABELS.get(max_risk_lvl, "无"),
                "peak_F": peak_F,
                "peak_S": peak_S,
                "first_opp_alert": first_opp_dt,
                "max_opp_label": OPP_LEVEL_LABELS.get(max_opp_lvl, "无"),
                "opp_spy_fwd63": opp_fwd63,
                "opp_spy_mae63": opp_mae63,
            }
        )
    return rows


def build_ablation_summary(
    pfso_v25: PFSOResult,
    scoring_res: ScoringResult,
    bundle: Optional[IndicatorBundle],
    spy_close: pd.Series,
    spy_exc: pd.DataFrame,
    risk_v25: Dict[str, Any],
    opp_v25: Dict[str, Any],
) -> Dict[str, Any]:
    """Quantify incremental value of Phase 3 additions + SNR smoothing vs v2.4 pure price/cross-asset baseline."""
    if bundle is None or spy_close.empty:
        return {}
    pfso_v24 = compute_pfso(scoring_res, bundle, use_phase3_extensions=False)
    risk_v24 = validate_risk_alerts(pfso_v24, scoring_res, spy_close, spy_exc)
    opp_v24 = validate_opportunity_alerts(pfso_v24, scoring_res, spy_exc)

    j24 = (pfso_v24.history["O"] - pfso_v24.history["O"].shift(5)).abs().dropna()
    j25 = (pfso_v25.history["O"] - pfso_v25.history["O"].shift(5)).abs().dropna()

    o24_all = opp_v24["rows"][1] if len(opp_v24.get("rows", [])) > 1 else {}
    o25_all = opp_v25["rows"][1] if len(opp_v25.get("rows", [])) > 1 else {}

    return {
        "o_5d_jitter_mean_v24": round(float(j24.mean()), 1) if len(j24) else None,
        "o_5d_jitter_mean_v25": round(float(j25.mean()), 1) if len(j25) else None,
        "o_5d_jitter_p95_v24": round(float(j24.quantile(0.95)), 1) if len(j24) else None,
        "o_5d_jitter_p95_v25": round(float(j25.quantile(0.95)), 1) if len(j25) else None,
        "major_detected_v24": risk_v24.get("major_events", {}).get("detected_before_5pct"),
        "major_detected_v25": risk_v25.get("major_events", {}).get("detected_before_5pct"),
        "major_total": risk_v25.get("major_events", {}).get("n_major_drawdowns"),
        "opp_episodes_v24": o24_all.get("n_episodes"),
        "opp_episodes_v25": o25_all.get("n_episodes"),
        "opp_mae63_v24": o24_all.get("mae63_med"),
        "opp_mae63_v25": o25_all.get("mae63_med"),
    }


def build_historical_backfill_signals(
    pfso_res: PFSOResult,
    scoring_res: ScoringResult,
    spy_close: pd.Series,
    smh_close: Optional[pd.Series],
    version_meta: Dict[str, str],
    spacing_days: int = 84,
    max_per_type: int = 8,
) -> List[Dict[str, Any]]:
    """Extract non-overlapping historical L2 signal episodes tagged `origin='backfill'` for ledger bootstrap."""
    ph = pfso_res.history
    eval_ts = pd.Timestamp(pfso_res.eval_date)
    cutoff_pos = max(0, len(ph) - 21)
    hist_sub = ph.iloc[:cutoff_pos]
    if hist_sub.empty:
        return []

    records: List[Dict[str, Any]] = []
    now_iso = pd.Timestamp(eval_ts).strftime("%Y-%m-%dT00:00:00+08:00")

    for s_type, col, labels, thesis_tpl, counter_tpl, inv_txt in (
        (
            "risk",
            "risk_level",
            RISK_LEVEL_LABELS,
            "历史回放：市场位置 P={P:.0f} 处于高位，潜在脆弱性 F={F:.0f} 触发多项估值/跨资产残差背离。",
            "当时价格趋势尚处强势区间，短期动量未破位。",
            "SPY 放量突破且广度与信用同步转强。",
        ),
        (
            "opportunity",
            "opp_level",
            OPP_LEVEL_LABELS,
            "历史回放：价格位置已折让（综合 P={P:.0f}，现实压力 S={S:.0f}），经平滑确认推升 O={O:.0f}。",
            "现实波动压力仍处高位，右侧长期均线尚未收复。",
            "信用利差加速破位走阔或波动期限持续深度倒挂。",
        ),
    ):
        ep_dates = extract_signal_episodes(hist_sub[col], min_level=2, cooldown=spacing_days)
        if len(ep_dates) < 3:
            ep_dates = extract_signal_episodes(hist_sub[col], min_level=1, cooldown=spacing_days)
        selected = list(ep_dates[-max_per_type:])
        for dt in selected:
            dt_s = dt.strftime("%Y-%m-%d")
            lvl = int(hist_sub.at[dt, col])
            p_v = float(hist_sub.at[dt, "P"])
            f_v = float(hist_sub.at[dt, "F"])
            s_v = float(hist_sub.at[dt, "S"])
            o_v = float(hist_sub.at[dt, "O"])
            comp_v = scoring_res.history.at[dt, "composite"] if dt in scoring_res.history.index else np.nan
            spy_px = float(spy_close.at[dt]) if (dt in spy_close.index and pd.notna(spy_close.at[dt])) else None
            smh_px = (
                float(smh_close.at[dt])
                if (smh_close is not None and not smh_close.empty and dt in smh_close.index and pd.notna(smh_close.at[dt]))
                else None
            )
            records.append(
                {
                    "signal_id": f"{dt_s}_{s_type}_L{lvl}_backfill",
                    "issued_at": now_iso,
                    "asof_date": dt_s,
                    "eval_date": dt_s,
                    "origin": "backfill",
                    "signal_type": s_type,
                    "level": lvl,
                    "level_label": labels.get(lvl, f"L{lvl}"),
                    "scores": {
                        "P": round(p_v, 1),
                        "F": round(f_v, 1),
                        "S": round(s_v, 1),
                        "O": round(o_v, 1),
                        "composite": None if pd.isna(comp_v) else round(float(comp_v), 3),
                    },
                    "thesis": thesis_tpl.format(P=p_v, F=f_v, S=s_v, O=o_v),
                    "counter_evidence": counter_tpl,
                    "invalidation": inv_txt,
                    "horizons": [5, 21, 63],
                    "spy_price": round(spy_px, 2) if spy_px else None,
                    "smh_price": round(smh_px, 2) if smh_px else None,
                    "version_id": version_meta["version_id"],
                    "git_commit": version_meta["git_commit"],
                    "config_hash": version_meta["config_hash"],
                }
            )
    return sorted(records, key=lambda r: r["eval_date"])


def build_validation(
    pfso_res: PFSOResult,
    scoring_res: ScoringResult,
    prices: Dict[str, pd.Series],
    bundle: Optional[IndicatorBundle] = None,
) -> Dict[str, Any]:
    """Run full validation suite (risk lift, opportunity distribution, 1999-2026 replay, and ablation summary)."""
    spy = prices.get("SPY", pd.Series(dtype="float64"))
    smh = prices.get("SMH", pd.Series(dtype="float64"))
    if spy.empty:
        return {"risk": {"rows": [], "major_events": {}}, "opportunity": {"rows": []}, "replay": [], "ablation": {}}

    spy_exc = compute_excursion_metrics(spy)
    smh_exc = compute_excursion_metrics(smh) if not smh.empty else None

    risk_val = validate_risk_alerts(pfso_res, scoring_res, spy, spy_exc)
    opp_val = validate_opportunity_alerts(pfso_res, scoring_res, spy_exc, smh_exc)
    replay = build_historical_replay(pfso_res, spy, spy_exc, bundle=bundle)
    ablation = build_ablation_summary(pfso_res, scoring_res, bundle, spy, spy_exc, risk_val, opp_val)

    return {
        "risk": risk_val,
        "opportunity": opp_val,
        "replay": replay,
        "ablation": ablation,
    }
