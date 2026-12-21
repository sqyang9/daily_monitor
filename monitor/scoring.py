"""Causal rolling standardization, pillar scoring, regime classification, guardrails & confidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config


def rolling_z(
    x: pd.Series,
    window: int = config.Z_WINDOW,
    min_periods: int = config.Z_MIN_PERIODS,
    sign: int = 1,
    clip: float = config.Z_CLIP,
) -> pd.Series:
    """Strictly causal rolling z-score, signed and clipped."""
    mean = x.rolling(window=window, min_periods=min_periods).mean()
    std = x.rolling(window=window, min_periods=min_periods).std(ddof=1)
    z = ((x - mean) / std.replace(0.0, np.nan)) * float(sign)
    return z.clip(-clip, clip)


def classify_regime(score: float) -> Optional[str]:
    """Map composite score to regime label.

    >= 0.75: 进攻
    [0.25, 0.75): 偏多
    (-0.25, 0.25): 中性
    (-0.75, -0.25]: 谨慎
    <= -0.75: 防守
    """
    if score is None or pd.isna(score):
        return None
    val = float(score)
    if val >= 0.75:
        return "进攻"
    if val >= 0.25:
        return "偏多"
    if val > -0.25:
        return "中性"
    if val > -0.75:
        return "谨慎"
    return "防守"


def classify_confidence(ratio: float) -> str:
    if ratio >= config.CONFIDENCE_HIGH:
        return "高"
    if ratio >= config.CONFIDENCE_MEDIUM:
        return "中"
    return "低"


def classify_phase(
    composite: Optional[float],
    d5: Optional[float],
    bounce_20d: Optional[float],
) -> Optional[str]:
    """Classify cycle phase by combining composite level with 5d momentum and 20d trough bounce.

    Distinguishes '低位恶化' (falling into stress) from '低位修复' (rebounding off washout trough),
    and flags '高位转弱' (early rollover from neutral/positive levels).
    """
    if composite is None or pd.isna(composite):
        return None
    c = float(composite)
    delta = 0.0 if (d5 is None or pd.isna(d5)) else float(d5)
    bnc = 0.0 if (bounce_20d is None or pd.isna(bounce_20d)) else float(bounce_20d)

    if c <= -0.25:
        if delta > 0.15 and bnc >= 0.25:
            return "低位修复"
        return "低位恶化"
    if delta <= -0.20:
        return "高位转弱"
    if c >= 0.25:
        return "顺风扩张"
    return "平稳震荡"


def apply_guardrails(
    regime_raw: Optional[str],
    *,
    vix_vix3m: Optional[float],
    spy_vs_200dma: Optional[float],
    c1_raw: Optional[float],
    pillar_scores: Dict[str, Optional[float]],
    confidence_label: str,
) -> Tuple[Optional[str], List[str]]:
    """Apply downward-only risk guardrails and low-confidence convergence toward 中性."""
    if regime_raw is None or regime_raw not in config.REGIME_RANK:
        return None, []

    rank = config.REGIME_RANK[regime_raw]
    guardrails: List[str] = []

    # G1: VIX/VIX3M > 1.0 (inverted term structure) -> cap at 谨慎
    if vix_vix3m is not None and not pd.isna(vix_vix3m) and float(vix_vix3m) > 1.0:
        cap = config.REGIME_RANK["谨慎"]
        if rank > cap:
            rank = cap
        guardrails.append(f"G1 期限结构倒挂（VIX/VIX3M={float(vix_vix3m):.2f}>1.00），状态上限压至谨慎")

    # G2: SPY < 200DMA and C1 < 0 -> cap at 中性
    if (
        spy_vs_200dma is not None
        and not pd.isna(spy_vs_200dma)
        and c1_raw is not None
        and not pd.isna(c1_raw)
        and float(spy_vs_200dma) < 0.0
        and float(c1_raw) < 0.0
    ):
        cap = config.REGIME_RANK["中性"]
        if rank > cap:
            rank = cap
        guardrails.append("G2 趋势破200日线且信用63日转负，状态上限压至中性")

    # G3: >= 2 core pillars <= -1.0 -> cap at 谨慎
    weak_pillars = [
        p
        for p in config.CORE_PILLARS
        if pillar_scores.get(p) is not None and not pd.isna(pillar_scores[p]) and float(pillar_scores[p]) <= -1.0
    ]
    if len(weak_pillars) >= 2:
        cap = config.REGIME_RANK["谨慎"]
        if rank > cap:
            rank = cap
        names = "、".join(config.PILLAR_NAMES[p] for p in weak_pillars)
        guardrails.append(f"G3 多支柱承压（{names} ≤ -1.0），状态上限压至谨慎")

    # Low confidence -> converge 1 step toward 中性 from above only.
    # Never raise a defensive regime: missing data must not make the
    # reading less defensive (deep_audit fatal-2).
    if confidence_label == "低":
        neutral_rank = config.REGIME_RANK["中性"]
        if rank > neutral_rank:
            rank -= 1
            guardrails.append("数据不足，向中性收敛")
        else:
            guardrails.append("数据不足，维持原档位（不向中性抬档）")

    return config.REGIME_ORDER[rank], guardrails


@dataclass
class ScoringResult:
    history: pd.DataFrame  # columns: pillar_L..M, pillar_S, composite, available_pillars, regime_raw, conf_ratio
    z_scores: pd.DataFrame  # freshness-masked z scores for all indicators
    z_unmasked: pd.DataFrame  # raw rolling z before freshness masking (for inspection)
    fresh_mask: pd.DataFrame  # boolean freshness per indicator per day
    asof_date: str
    eval_date: str
    latest_composite: Optional[float]
    latest_regime_raw: Optional[str]
    latest_regime: Optional[str]
    latest_phase: Optional[str]
    latest_comp_5d_delta: Optional[float]
    latest_comp_20d_min: Optional[float]
    latest_comp_bounce_20d: Optional[float]
    latest_confidence: str
    latest_conf_ratio: float
    latest_pillars: Dict[str, Optional[float]]
    latest_ai_score: Optional[float]
    latest_guardrails: List[str]
    indicator_details: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def score_indicators(
    raw_df: pd.DataFrame,
    obs_dates_df: pd.DataFrame,
    asof_date: Optional[str] = None,
    specs: Optional[List[config.IndicatorSpec]] = None,
) -> ScoringResult:
    """Compute causal rolling z-scores, freshness masks, pillar scores, composite history, and latest snapshot."""
    specs = list(specs or config.INDICATORS)
    calendar = raw_df.index
    if len(calendar) == 0:
        raise ValueError("Empty indicator DataFrame")

    cal_series = pd.Series(calendar, index=calendar)
    z_unmasked = pd.DataFrame(index=calendar, dtype="float64")
    fresh_mask = pd.DataFrame(index=calendar)
    z_scores = pd.DataFrame(index=calendar, dtype="float64")

    for spec in specs:
        col = spec.id
        if col not in raw_df.columns:
            z_unmasked[col] = np.nan
            z_scores[col] = np.nan
            fresh_mask[col] = False
            continue
        z_col = rolling_z(
            raw_df[col],
            window=spec.z_window,
            min_periods=spec.min_periods,
            sign=spec.sign,
            clip=config.Z_CLIP,
        )
        z_unmasked[col] = z_col

        if col in obs_dates_df.columns:
            obs_col = pd.to_datetime(obs_dates_df[col], errors="coerce")
            age_days = (cal_series - obs_col).dt.days
            is_fresh = obs_col.notna() & (age_days <= spec.max_stale_days) & z_col.notna()
        else:
            is_fresh = z_col.notna()

        fresh_mask[col] = is_fresh
        z_scores[col] = z_col.where(is_fresh)

    # Pillar scores across full history. A pillar only scores when at
    # least PILLAR_MIN_COVERAGE of its indicator weight is fresh;
    # below that it is NaN instead of renormalizing over a stub
    # (deep_audit fatal-2).
    history = pd.DataFrame(index=calendar)
    all_pillars = config.CORE_PILLARS + ["S"]
    for pillar in all_pillars:
        p_specs = [s for s in specs if s.pillar == pillar]
        total_w = sum(s.weight for s in p_specs)
        num = pd.Series(0.0, index=calendar, dtype="float64")
        den = pd.Series(0.0, index=calendar, dtype="float64")
        for s in p_specs:
            vals = z_scores[s.id]
            valid = vals.notna()
            num = num + vals.fillna(0.0) * s.weight
            den = den + valid.astype(float) * s.weight
        enough = (den >= config.PILLAR_MIN_COVERAGE * total_w) if total_w > 0 else (den > 0)
        history[f"pillar_{pillar}"] = np.where(enough & (den > 0), num / den.replace(0.0, np.nan), np.nan)
        history[f"pillar_{pillar}_coverage"] = (den / total_w) if total_w > 0 else 0.0

    # Confidence ratio across history (needed for the composite floor)
    core_specs = [s for s in specs if s.pillar in config.CORE_PILLARS]
    total_core_weight = sum(s.weight for s in core_specs)
    fresh_weight_hist = pd.Series(0.0, index=calendar, dtype="float64")
    for s in core_specs:
        fresh_weight_hist = fresh_weight_hist + fresh_mask[s.id].astype(float) * s.weight
    history["conf_ratio"] = fresh_weight_hist / total_core_weight if total_core_weight > 0 else 0.0

    # Composite score across core pillars: require >= MIN_CORE_PILLARS
    # scoring pillars AND >= COMPOSITE_MIN_COVERAGE fresh weight,
    # otherwise NaN (数据不足) rather than a renormalized stub score.
    comp_num = pd.Series(0.0, index=calendar, dtype="float64")
    comp_den = pd.Series(0.0, index=calendar, dtype="float64")
    avail_pillars = pd.Series(0, index=calendar, dtype="int64")
    for p in config.CORE_PILLARS:
        w = config.PILLAR_WEIGHTS[p]
        p_series = history[f"pillar_{p}"]
        valid = p_series.notna()
        comp_num = comp_num + p_series.fillna(0.0) * w
        comp_den = comp_den + valid.astype(float) * w
        avail_pillars = avail_pillars + valid.astype(int)

    history["available_pillars"] = avail_pillars
    history["composite"] = np.where(
        (avail_pillars >= config.MIN_CORE_PILLARS_FOR_COMPOSITE)
        & (history["conf_ratio"] >= config.COMPOSITE_MIN_COVERAGE)
        & (comp_den > 0),
        comp_num / comp_den.replace(0.0, np.nan),
        np.nan,
    )
    history["regime_raw"] = [classify_regime(v) for v in history["composite"]]
    history["comp_d5"] = history["composite"] - history["composite"].shift(5)
    history["comp_20d_min"] = history["composite"].rolling(20, min_periods=5).min()
    history["comp_bounce_20d"] = history["composite"] - history["comp_20d_min"]
    history["phase"] = [
        classify_phase(c, d, b)
        for c, d, b in zip(history["composite"], history["comp_d5"], history["comp_bounce_20d"])
    ]

    # Evaluate latest snapshot against asof_date (calendar days)
    eval_ts = calendar[-1]
    asof_ts = pd.Timestamp(asof_date).normalize() if asof_date else eval_ts
    # If asof_ts is before eval_ts (e.g. historical replay), restrict eval_ts <= asof_ts
    if asof_ts < eval_ts:
        eligible = calendar[calendar <= asof_ts]
        if len(eligible) > 0:
            eval_ts = eligible[-1]

    # Re-evaluate freshness at snapshot against asof_ts (if asof_ts >= eval_ts)
    ref_ts = max(asof_ts, eval_ts)
    indicator_details: Dict[str, Dict[str, Any]] = {}
    latest_fresh_z: Dict[str, Optional[float]] = {}
    latest_fresh_flags: Dict[str, bool] = {}

    for spec in specs:
        col = spec.id
        raw_val = raw_df.at[eval_ts, col] if col in raw_df.columns else np.nan
        z_raw_val = z_unmasked.at[eval_ts, col] if col in z_unmasked.columns else np.nan
        obs_ts = pd.to_datetime(obs_dates_df.at[eval_ts, col]) if col in obs_dates_df.columns else pd.NaT
        age = int((ref_ts - obs_ts).days) if pd.notna(obs_ts) else None
        is_stale = age is None or age > spec.max_stale_days
        is_fresh = (not is_stale) and pd.notna(z_raw_val)
        z_eff = float(z_raw_val) if is_fresh else None
        latest_fresh_z[col] = z_eff
        latest_fresh_flags[col] = is_fresh

        # 5 trading days ago z
        eval_loc = calendar.get_loc(eval_ts)
        prev_loc = eval_loc - 5
        z_5d_ago = (
            float(z_scores.iloc[prev_loc][col])
            if prev_loc >= 0 and col in z_scores.columns and pd.notna(z_scores.iloc[prev_loc][col])
            else None
        )
        z_5d_delta = (z_eff - z_5d_ago) if (z_eff is not None and z_5d_ago is not None) else None

        if obs_ts is None or pd.isna(obs_ts):
            status_str = "缺失"
        elif is_stale:
            status_str = "已过期"
        elif pd.isna(z_raw_val):
            status_str = "样本不足"
        else:
            status_str = "正常"

        indicator_details[col] = {
            "id": spec.id,
            "pillar": spec.pillar,
            "name_cn": spec.name_cn,
            "guide_cn": spec.guide_cn,
            "unit": spec.unit,
            "sign": spec.sign,
            "weight": spec.weight,
            "max_stale_days": spec.max_stale_days,
            "raw": None if pd.isna(raw_val) else float(raw_val),
            "z": z_eff,
            "z_unmasked": None if pd.isna(z_raw_val) else float(z_raw_val),
            "z_5d_ago": z_5d_ago,
            "z_5d_delta": z_5d_delta,
            "last_date": obs_ts.strftime("%Y-%m-%d") if pd.notna(obs_ts) else None,
            "age_days": age,
            "fresh": is_fresh,
            "status": status_str,
        }

    # Recompute latest pillar scores using ref_ts freshness, with the
    # same >=50% pillar coverage floor as history.
    latest_pillars: Dict[str, Optional[float]] = {}
    for pillar in all_pillars:
        p_specs = [s for s in specs if s.pillar == pillar]
        total_w = sum(s.weight for s in p_specs)
        num_v = sum(latest_fresh_z[s.id] * s.weight for s in p_specs if latest_fresh_z.get(s.id) is not None)
        den_v = sum(s.weight for s in p_specs if latest_fresh_z.get(s.id) is not None)
        enough = total_w > 0 and den_v >= config.PILLAR_MIN_COVERAGE * total_w
        latest_pillars[pillar] = (num_v / den_v) if (enough and den_v > 0) else None

    latest_conf_ratio = (
        sum(s.weight for s in core_specs if latest_fresh_flags.get(s.id, False)) / total_core_weight
        if total_core_weight > 0
        else 0.0
    )

    core_avail = [p for p in config.CORE_PILLARS if latest_pillars.get(p) is not None]
    if (
        len(core_avail) >= config.MIN_CORE_PILLARS_FOR_COMPOSITE
        and latest_conf_ratio >= config.COMPOSITE_MIN_COVERAGE
    ):
        c_num = sum(latest_pillars[p] * config.PILLAR_WEIGHTS[p] for p in core_avail)
        c_den = sum(config.PILLAR_WEIGHTS[p] for p in core_avail)
        latest_composite: Optional[float] = c_num / c_den if c_den > 0 else None
    else:
        # 数据不足: not enough pillars / coverage for a reliable regime.
        latest_composite = None
    latest_confidence = classify_confidence(latest_conf_ratio)
    latest_regime_raw = classify_regime(latest_composite) if latest_composite is not None else None

    latest_regime, latest_guardrails = apply_guardrails(
        latest_regime_raw,
        vix_vix3m=indicator_details["V2"]["raw"] if "V2" in indicator_details and indicator_details["V2"]["fresh"] else None,
        spy_vs_200dma=indicator_details["T1"]["raw"] if "T1" in indicator_details and indicator_details["T1"]["fresh"] else None,
        c1_raw=indicator_details["C1"]["raw"] if "C1" in indicator_details and indicator_details["C1"]["fresh"] else None,
        pillar_scores={p: latest_pillars.get(p) for p in config.CORE_PILLARS},
        confidence_label=latest_confidence,
    )

    eval_loc = calendar.get_loc(eval_ts)
    prev5_comp = (
        float(history["composite"].iloc[eval_loc - 5])
        if eval_loc >= 5 and pd.notna(history["composite"].iloc[eval_loc - 5])
        else None
    )
    latest_d5 = (latest_composite - prev5_comp) if (latest_composite is not None and prev5_comp is not None) else None
    win20 = history["composite"].iloc[max(0, eval_loc - 19): eval_loc + 1].dropna()
    if latest_composite is not None:
        latest_20d_min = float(min(win20.min(), latest_composite)) if len(win20) > 0 else float(latest_composite)
        latest_bounce = float(latest_composite - latest_20d_min)
    else:
        latest_20d_min = None
        latest_bounce = None
    latest_phase = classify_phase(latest_composite, latest_d5, latest_bounce)

    return ScoringResult(
        history=history,
        z_scores=z_scores,
        z_unmasked=z_unmasked,
        fresh_mask=fresh_mask,
        asof_date=asof_ts.strftime("%Y-%m-%d"),
        eval_date=eval_ts.strftime("%Y-%m-%d"),
        latest_composite=latest_composite,
        latest_regime_raw=latest_regime_raw,
        latest_regime=latest_regime,
        latest_phase=latest_phase,
        latest_comp_5d_delta=latest_d5,
        latest_comp_20d_min=latest_20d_min,
        latest_comp_bounce_20d=latest_bounce,
        latest_confidence=latest_confidence,
        latest_conf_ratio=latest_conf_ratio,
        latest_pillars={p: latest_pillars.get(p) for p in config.CORE_PILLARS},
        latest_ai_score=latest_pillars.get("S"),
        latest_guardrails=latest_guardrails,
        indicator_details=indicator_details,
    )
