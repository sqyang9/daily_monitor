"""Phase 2 & Phase 3: Counter-cyclical 4-engine scoring (P, F, S, O), Valuation/ERP & SNR-smoothed alerts.

Key enhancements in v2.5:
1. Dual Position Sub-Scores (`P_price` & `P_val`): separates price drawdown from fundamental valuation
   (SPY Forward P/E, Forward ERP vs 10Y Nominal & TIPS Real Yield, Shiller CAPE & Excess CAPE Yield).
2. Forward-Looking Fragility (`F`): integrates Valuation/ERP stretch + Implied Forward EPS 63d divergence,
   granular credit spreads (`IG OAS`, `CCC-BB` quality spread, `BAA10Y`), and Chicago Fed `NFCI` / Real Rates.
3. Opportunity (`O`) Signal-to-Noise Refinement:
   - Causal 8-day EMA smoothing on marginal repair channels eliminates 50-point multi-day whipsaws.
   - 3-trading-day persistence confirmation prevents 1-day dead-cat-bounce false triggers.
   - Dual Veto: Credit Blowout Veto + Valuation/EPS Contraction Veto.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import config
from .indicators import IndicatorBundle
from .scoring import ScoringResult, rolling_z

RISK_LEVEL_LABELS: Dict[int, str] = {
    0: "无预警",
    1: "一级 · 风险观察",
    2: "二级 · 结构背离",
}

OPP_LEVEL_LABELS: Dict[int, str] = {
    0: "无预警",
    1: "一级 · 机会观察",
    2: "二级 · 出清修复",
}


def causal_rolling_pct(
    s: pd.Series,
    window: int = config.PFSO_Z_WINDOW,
    min_periods: int = config.PFSO_MIN_PERIODS,
) -> pd.Series:
    """Strictly causal rolling mid-rank empirical percentile (0-100)."""
    clean = pd.to_numeric(s, errors="coerce").astype("float64")

    def _mid_pct(arr: np.ndarray) -> float:
        last = arr[-1]
        if np.isnan(last):
            return np.nan
        valid = arr[~np.isnan(arr)]
        n = len(valid)
        if n < min_periods:
            return np.nan
        less = float(np.sum(valid < last))
        equal = float(np.sum(valid == last))
        return (less + 0.5 * equal) / float(n) * 100.0

    return clean.rolling(window=window, min_periods=min_periods).apply(_mid_pct, raw=True)


def _row_mean_min_valid(cols: List[pd.Series], min_valid: int = 2) -> pd.Series:
    df = pd.concat(cols, axis=1)
    cnt = df.notna().sum(axis=1)
    avg = df.mean(axis=1)
    return avg.where(cnt >= min_valid, np.nan)


def classify_joint_state(
    p: Optional[float],
    f: Optional[float],
    s: Optional[float],
    o: Optional[float],
    risk_lvl: int,
    opp_lvl: int,
) -> str:
    """Synthesize non-offsetting 4D market state label (Risk & Opportunity Matrix)."""
    if any(v is None or pd.isna(v) for v in (p, f, s, o)):
        return "样本预热 / 数据不足"
    pv, fv, sv, _ = float(p), float(f), float(s), float(o)

    if risk_lvl >= 2 and opp_lvl >= 1:
        return "高位剧震 · 风险与分化并存"
    if risk_lvl >= 2:
        return "高位扩张 · 结构背离预警"
    if risk_lvl == 1:
        return "高位运行 · 脆弱性观察"
    if opp_lvl >= 2:
        return "风险出清 · 左侧修复确认"
    if opp_lvl == 1:
        return "风险释放期 · 机会观察" if sv >= 65.0 else "低位折让 · 边际企稳观察"
    if sv >= 75.0:
        return "风险扩散期 · 等待止血信号"
    if pv >= 65.0 and fv < 55.0 and sv < 45.0:
        return "顺风推进 · 内部结构健康"
    if pv <= 35.0:
        return "低位磨底 · 修复动能待验"
    return "中枢均衡 · 常态波动区间"


@dataclass
class PFSOResult:
    history: pd.DataFrame
    eval_date: str
    asof_date: str
    latest_scores: Dict[str, Optional[float]]  # P, F, S, O
    position_dual: Dict[str, Optional[float]]  # P_price, P_val
    latest_deltas_5d: Dict[str, Optional[float]]
    sub_components: Dict[str, Dict[str, Optional[float]]]
    valuation_summary: Dict[str, Any]
    risk_alert: Dict[str, Any]
    opp_alert: Dict[str, Any]
    credit_veto_active: bool
    val_eps_veto_active: bool
    joint_state: str
    risk_budget_calibration: str
    risk_evidence: List[str]
    opp_evidence: List[str]
    next_watchlist: List[str]
    active_ledger_Payloads: List[Dict[str, Any]] = field(default_factory=list)
    latest_ungated: Dict[str, Optional[float]] = field(default_factory=dict)  # F/O before position gate (presentation only)


def compute_pfso(
    scoring_res: ScoringResult,
    bundle: IndicatorBundle,
    version_meta: Optional[Dict[str, str]] = None,
    origin: str = "live",
    use_phase3_extensions: bool = True,
) -> PFSOResult:
    """Compute causal P/F/S/O series, dual price/valuation position, SNR-smoothed O, and 2-level alerts."""
    cal = bundle.calendar
    raw = bundle.raw
    z = scoring_res.z_scores
    hist = scoring_res.history
    aux = bundle.aux

    def _zcol(cid: str) -> pd.Series:
        return z[cid] if cid in z.columns else pd.Series(np.nan, index=cal, dtype="float64")

    def _rcol(cid: str) -> pd.Series:
        return raw[cid] if cid in raw.columns else pd.Series(np.nan, index=cal, dtype="float64")

    def _acol(aid: str) -> pd.Series:
        s = aux.get(aid)
        return s.reindex(cal) if (s is not None and not s.empty) else pd.Series(np.nan, index=cal, dtype="float64")

    # -----------------------------------------------------------------------
    # 1. P · Position (0-100): Dual Price Position + Fundamental Valuation
    # -----------------------------------------------------------------------
    spy = _acol("SPY")
    spy_rv20 = np.log(spy / spy.shift(1)).rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0) * 100.0
    ret_vol_adj = _rcol("T2") / spy_rv20.replace(0.0, np.nan).clip(lower=5.0)

    p_dd52 = causal_rolling_pct(_rcol("T5"))
    p_ma200 = causal_rolling_pct(_rcol("T1"))
    p_retvol = causal_rolling_pct(ret_vol_adj)
    p_breadth = causal_rolling_pct(_rcol("T3"))
    P_price = _row_mean_min_valid([p_dd52, p_ma200, p_retvol, p_breadth], min_valid=2)

    if use_phase3_extensions:
        spy_fpe = _acol("VAL_SPY_FPE")
        spy_erp = _acol("VAL_SPY_ERP")
        spy_real_erp = _acol("VAL_SPY_REAL_ERP")
        cape = _acol("VAL_CAPE")
        ecy = _acol("VAL_ECY")

        p_fpe = causal_rolling_pct(spy_fpe, window=1008, min_periods=160)
        p_erp = causal_rolling_pct(-spy_erp, window=1008, min_periods=160)
        p_real_erp = causal_rolling_pct(-spy_real_erp, window=1008, min_periods=160)
        p_cape = causal_rolling_pct(cape, window=1260, min_periods=252)
        p_ecy = causal_rolling_pct(-ecy, window=1260, min_periods=252)

        P_val = _row_mean_min_valid([p_fpe, p_erp, p_real_erp, p_cape, p_ecy], min_valid=1)
        P_series = pd.Series(
            np.where(
                P_val.notna() & P_price.notna(),
                config.PFSO_PRICE_POS_WEIGHT * P_price + config.PFSO_VAL_POS_WEIGHT * P_val,
                P_price,
            ),
            index=cal,
            dtype="float64",
        )
    else:
        P_val = pd.Series(np.nan, index=cal, dtype="float64")
        P_series = P_price

    # -----------------------------------------------------------------------
    # 2. S · Stress (0-100): Direct causal mapping of 5-pillar composite
    # -----------------------------------------------------------------------
    comp = hist["composite"]
    S_series = pd.Series(
        np.where(comp.notna(), ndtr(-comp.to_numpy(dtype="float64") / config.PFSO_STRESS_Z_SCALE) * 100.0, np.nan),
        index=cal,
        dtype="float64",
    )

    # -----------------------------------------------------------------------
    # 3. Phase 3 Granular Credit, Financial Conditions & EPS Revision z-scores
    # -----------------------------------------------------------------------
    if use_phase3_extensions:
        baa10y = _acol("BAA10Y")
        baa_aaa = _acol("BAA_AAA")
        ig_oas = _acol("IG_OAS")
        ccc_bb = _acol("CCC_BB")
        nfci = _acol("NFCI")
        dfii10 = _acol("DFII10")
        feps_63d = _acol("VAL_SPY_FEPS_63D")

        # Sign = -1 when spread widening / NFCI tightening / real yield spiking is risk-off
        z_baa20 = rolling_z(baa10y.diff(20), window=756, min_periods=252, sign=-1)
        z_qual20 = rolling_z(baa_aaa.diff(20), window=756, min_periods=252, sign=-1)
        z_ig20 = rolling_z(ig_oas.diff(20), window=756, min_periods=180, sign=-1)
        z_ccc_bb20 = rolling_z(ccc_bb.diff(20), window=756, min_periods=180, sign=-1)
        z_nfci = _row_mean_min_valid(
            [
                rolling_z(nfci, window=756, min_periods=252, sign=-1),
                rolling_z(nfci.diff(20), window=756, min_periods=252, sign=-1),
            ],
            min_valid=1,
        )
        z_real_rate21 = rolling_z(dfii10.diff(21), window=756, min_periods=252, sign=-1)
        z_feps63 = rolling_z(feps_63d, window=756, min_periods=150, sign=+1)
    else:
        z_baa20 = z_qual20 = z_ig20 = z_ccc_bb20 = z_nfci = z_real_rate21 = z_feps63 = pd.Series(
            np.nan, index=cal, dtype="float64"
        )
        feps_63d = pd.Series(np.nan, index=cal, dtype="float64")

    # -----------------------------------------------------------------------
    # 4. F · Fragility (0-100): Residual divergences x High-Position Gate
    # -----------------------------------------------------------------------
    z_eq = _zcol("T2")
    z_cred = _row_mean_min_valid([_zcol("C1"), _zcol("C2"), _zcol("C3"), z_baa20, z_qual20, z_ig20, z_ccc_bb20], min_valid=1)
    rho_c = z_eq.rolling(252, min_periods=63).corr(z_cred).clip(0.15, 0.85).fillna(0.45)
    div_credit = rho_c * z_eq - z_cred

    z_idx_hi = _row_mean_min_valid([_zcol("T1"), _zcol("T5")], min_valid=1)
    z_br = _row_mean_min_valid([_zcol("T3"), _zcol("T4")], min_valid=1)
    rho_b = z_idx_hi.rolling(252, min_periods=63).corr(z_br).clip(0.20, 0.90).fillna(0.55)
    br_drop20 = -(z_br - z_br.shift(20)).fillna(0.0) * 0.35
    div_breadth = (rho_b * z_idx_hi - z_br) + br_drop20

    z_liq_base = hist["pillar_L"] if "pillar_L" in hist.columns else _row_mean_min_valid([_zcol("L1"), _zcol("L2")], min_valid=1)
    z_liq_fci = _row_mean_min_valid([z_liq_base, z_nfci, z_real_rate21], min_valid=1) if use_phase3_extensions else z_liq_base
    rho_l = z_eq.rolling(252, min_periods=63).corr(z_liq_fci).clip(0.15, 0.80).fillna(0.35)
    div_liq = np.maximum(rho_l * z_eq, 0.40 * z_eq.clip(lower=0.0)) - z_liq_fci

    z_v1 = _zcol("V1")
    z_tail = _row_mean_min_valid([_zcol("V2"), _zcol("V4"), _zcol("V6")], min_valid=1)
    rho_v = z_v1.rolling(252, min_periods=63).corr(z_tail).clip(0.25, 0.90).fillna(0.60)
    div_vol = rho_v * z_v1 - z_tail

    if use_phase3_extensions:
        # True rate/valuation divergence (NOT unconditional high-CAPE level!):
        # Triggers when ERP is thin AND actively compressing (real/nominal rates rising faster than earnings yield)
        # or equities rally while Forward EPS momentum lags/decelerates.
        erp_compress_z = _row_mean_min_valid(
            [
                rolling_z((-spy_erp).diff(21), window=756, min_periods=150, sign=+1),
                rolling_z((-ecy).diff(42), window=756, min_periods=252, sign=+1),
                -z_real_rate21,
            ],
            min_valid=1,
        )
        thin_erp_gate = ((P_val - 45.0) / 40.0).clip(0.0, 1.25).fillna(0.5)
        eps_lag = (0.50 * z_eq.clip(lower=0.0) - 0.50 * z_feps63).where(z_feps63.notna(), 0.0)
        div_val = erp_compress_z * thin_erp_gate + 0.50 * eps_lag
        f_channels = [div_credit, div_breadth, div_liq, div_vol, div_val]
        div_channels_df = pd.DataFrame(
            {
                "div_credit": div_credit,
                "div_breadth": div_breadth,
                "div_liq": div_liq,
                "div_vol": div_vol,
                "div_val": div_val,
            },
            index=cal,
        )
    else:
        div_val = pd.Series(np.nan, index=cal, dtype="float64")
        f_channels = [div_credit, div_breadth, div_liq, div_vol]
        div_channels_df = pd.DataFrame(
            {"div_credit": div_credit, "div_breadth": div_breadth, "div_liq": div_liq, "div_vol": div_vol},
            index=cal,
        )

    raw_div = _row_mean_min_valid(f_channels, min_valid=2)
    if use_phase3_extensions:
        # Valuation stretch acts as a multiplier (0.85x when cheap -> 1.20x when expensive), never a false bull-market alarm alone
        val_amp = (0.85 + 0.35 * (P_val.fillna(50.0) / 100.0)).clip(0.85, 1.20)
        raw_div = raw_div * np.where(raw_div > 0, val_amp, 1.0)
    z_F = rolling_z(raw_div, window=config.PFSO_Z_WINDOW, min_periods=config.PFSO_MIN_PERIODS, sign=1, clip=3.0)
    F_ungated = pd.Series(
        np.where(z_F.notna(), ndtr(z_F.to_numpy(dtype="float64")) * 100.0, np.nan),
        index=cal,
        dtype="float64",
    )
    gate_high = ((P_price - config.PFSO_HIGH_GATE_FLOOR) / config.PFSO_HIGH_GATE_SPAN).clip(
        config.PFSO_HIGH_GATE_MIN_WEIGHT, 1.0
    )
    F_series = F_ungated * gate_high
    active_div_cnt = (div_channels_df >= config.RISK_ALERT_CHANNEL_Z).sum(axis=1)

    # -----------------------------------------------------------------------
    # 5. O · Opportunity (0-100): Smoothed Marginal Repair x Low-Position Switch
    # -----------------------------------------------------------------------
    neg_zv1 = -z_v1
    vix_max20 = neg_zv1.rolling(20, min_periods=5).max()
    panic_weight = vix_max20.clip(lower=0.0) / (1.0 + vix_max20.clip(lower=0.0))
    vix_retreat = (vix_max20 - neg_zv1).clip(lower=0.0) * panic_weight
    z_v2, z_v4 = _zcol("V2"), _zcol("V4")
    win_d = 10 if use_phase3_extensions else 5
    vol_struct_imp = _row_mean_min_valid(
        [z_v1 - z_v1.shift(win_d), z_v2 - z_v2.shift(win_d), z_v4 - z_v4.shift(win_d)],
        min_valid=1,
    )
    rep_vol = 0.50 * vix_retreat.fillna(0.0) + 0.50 * vol_struct_imp

    z_c1, z_c2, z_c3 = _zcol("C1"), _zcol("C2"), _zcol("C3")
    c2_imp = 0.50 * (z_c2 - z_c2.shift(5)) + 0.50 * (z_c2 - z_c2.shift(10))
    c3_imp = 0.50 * (z_c3 - z_c3.shift(5)) + 0.50 * (z_c3 - z_c3.shift(10))
    gran_cred_imp = _row_mean_min_valid(
        [z_baa20 - z_baa20.shift(10), z_ig20 - z_ig20.shift(10), z_ccc_bb20 - z_ccc_bb20.shift(10)],
        min_valid=1,
    )
    rep_credit = _row_mean_min_valid([c2_imp, c3_imp, gran_cred_imp], min_valid=1)

    p_M = hist["pillar_M"] if "pillar_M" in hist.columns else pd.Series(np.nan, index=cal)
    rep_liq_macro = _row_mean_min_valid(
        [z_liq_base - z_liq_base.shift(10), p_M - p_M.shift(10), z_nfci - z_nfci.shift(10)],
        min_valid=1,
    )

    z_t1 = _zcol("T1")
    rep_breadth = 0.50 * (z_br - z_br.shift(win_d)) + 0.50 * ((z_br - z_br.shift(10)) - 0.40 * (z_t1 - z_t1.shift(10)))

    raw_rep = _row_mean_min_valid([rep_vol, rep_credit, rep_liq_macro, rep_breadth], min_valid=2)
    if use_phase3_extensions:
        raw_rep_eval = raw_rep.ewm(span=config.PFSO_OPP_EMA_SPAN, min_periods=2).mean()
    else:
        raw_rep_eval = raw_rep

    z_O = rolling_z(raw_rep_eval, window=config.PFSO_Z_WINDOW, min_periods=config.PFSO_MIN_PERIODS, sign=1, clip=3.0)
    O_ungated = pd.Series(
        np.where(z_O.notna(), ndtr(z_O.to_numpy(dtype="float64")) * 100.0, np.nan),
        index=cal,
        dtype="float64",
    )
    gate_low = ((config.PFSO_LOW_GATE_CEIL - P_price) / config.PFSO_LOW_GATE_SPAN).clip(0.0, 1.0)
    if use_phase3_extensions:
        # True dislocation opportunity requires recent elevated fear/stress (S 15d peak >= 65 -> full weight)
        s_peak15 = S_series.rolling(15, min_periods=1).max()
        stress_gate = ((s_peak15 - 40.0) / 30.0).clip(0.25, 1.0).fillna(0.5)
    else:
        stress_gate = 1.0

    rep_channels_df = pd.DataFrame(
        {"rep_vol": rep_vol, "rep_credit": rep_credit, "rep_liq_macro": rep_liq_macro, "rep_breadth": rep_breadth},
        index=cal,
    )
    active_rep_cnt = (rep_channels_df > 0.08).sum(axis=1)

    # Dual Vetoes: (1) Credit Blowout Veto & (2) Fundamental Valuation + EPS Contraction Veto
    c2_accel_down = (z_c2 <= -1.25) & ((z_c2 - z_c2.shift(5)) <= -0.25)
    c1_new_low = (z_c1 <= -1.35) & ((z_c1 - z_c1.shift(5)) <= -0.18)
    c3_raw = _rcol("C3")
    c3_accel_down = (c3_raw >= 45.0) & ((z_c3 - z_c3.shift(5)) <= -0.20)
    ccc_accel_down = (z_ccc_bb20 <= -1.40) & ((z_ccc_bb20 - z_ccc_bb20.shift(5)) <= -0.20)
    credit_veto = (
        c2_accel_down.fillna(False)
        | c1_new_low.fillna(False)
        | c3_accel_down.fillna(False)
        | ccc_accel_down.fillna(False)
    ).astype(bool)

    val_eps_veto = (
        use_phase3_extensions
        & (P_val.fillna(50.0) >= 75.0)
        & (feps_63d.fillna(0.0) <= -2.0)
    )
    val_eps_veto = pd.Series(val_eps_veto, index=cal, dtype=bool)

    if use_phase3_extensions:
        # Smooth before low-position switch so O decays smoothly in pullbacks yet switches strictly to 0 when P_price >= 65
        veto_damp = np.where(credit_veto | val_eps_veto, 0.58, 1.0)
        O_series = (O_ungated * stress_gate * veto_damp).ewm(span=6, min_periods=1).mean() * gate_low
    else:
        O_series = O_ungated * gate_low

    # -----------------------------------------------------------------------
    # 6. Bidirectional 2-Level Alerts (with 3-day persistence confirmation on O)
    # -----------------------------------------------------------------------
    risk_l2_raw = (
        (P_series >= config.RISK_ALERT_L2_MIN_P)
        & (F_series >= config.RISK_ALERT_L2_MIN_F)
        & (active_div_cnt >= config.RISK_ALERT_L2_MIN_CHANNELS)
    )
    risk_l1_raw = (P_series >= config.RISK_ALERT_L1_MIN_P) & (F_series >= config.RISK_ALERT_L1_MIN_F)
    if use_phase3_extensions:
        risk_l1_mask = risk_l1_raw.astype(int).rolling(2, min_periods=2).min().fillna(0).astype(bool)
        risk_l2_mask = risk_l2_raw.astype(int).rolling(2, min_periods=2).min().fillna(0).astype(bool)
    else:
        risk_l1_mask, risk_l2_mask = risk_l1_raw, risk_l2_raw

    risk_level = pd.Series(0, index=cal, dtype="int64")
    risk_level = risk_level.where(~risk_l1_mask, 1)
    risk_level = risk_level.where(~risk_l2_mask, 2)

    term_not_worsening = (z_v2 - z_v2.shift(5)).fillna(0.0) >= -0.05
    s_peak15_ok = (S_series.rolling(15, min_periods=1).max() >= 68.0) if use_phase3_extensions else pd.Series(True, index=cal)
    opp_l2_raw = (
        (P_price <= config.OPP_ALERT_L2_MAX_P)
        & s_peak15_ok
        & (O_series >= (68.0 if use_phase3_extensions else config.OPP_ALERT_L2_MIN_O))
        & (active_rep_cnt >= 2)
        & term_not_worsening
        & (~credit_veto)
        & (~val_eps_veto)
    )
    opp_l1_raw = (
        (P_price <= config.OPP_ALERT_L1_MAX_P)
        & ((S_series.rolling(15, min_periods=1).max() >= 62.0) if use_phase3_extensions else pd.Series(True, index=cal))
        & (O_series >= (56.0 if use_phase3_extensions else config.OPP_ALERT_L1_MIN_O))
        & (~credit_veto if use_phase3_extensions else pd.Series(True, index=cal))
    )

    if use_phase3_extensions:
        k_days = config.PFSO_OPP_CONFIRM_DAYS
        opp_l1_mask = opp_l1_raw.astype(int).rolling(k_days, min_periods=k_days).min().fillna(0).astype(bool)
        opp_l2_mask = opp_l2_raw.astype(int).rolling(k_days, min_periods=k_days).min().fillna(0).astype(bool)
    else:
        opp_l1_mask, opp_l2_mask = opp_l1_raw, opp_l2_raw

    opp_level = pd.Series(0, index=cal, dtype="int64")
    opp_level = opp_level.where(~opp_l1_mask, 1)
    opp_level = opp_level.where(~opp_l2_mask, 2)

    pfso_hist = pd.DataFrame(
        {
            "P": P_series,
            "P_price": P_price,
            "P_val": P_val,
            "F": F_series,
            "S": S_series,
            "O": O_series,
            "F_ungated": F_ungated,
            "O_ungated": O_ungated,
            "p_dd52": p_dd52,
            "p_ma200": p_ma200,
            "p_retvol": p_retvol,
            "p_breadth": p_breadth,
            "div_credit": div_credit,
            "div_breadth": div_breadth,
            "div_liq": div_liq,
            "div_vol": div_vol,
            "div_val": div_val,
            "active_div_cnt": active_div_cnt,
            "rep_vol": rep_vol,
            "rep_credit": rep_credit,
            "rep_liq_macro": rep_liq_macro,
            "rep_breadth": rep_breadth,
            "credit_veto": credit_veto,
            "val_eps_veto": val_eps_veto,
            "risk_level": risk_level,
            "opp_level": opp_level,
        },
        index=cal,
    )

    # -----------------------------------------------------------------------
    # 7. Latest Snapshot Evaluation & Evidence Synthesis
    # -----------------------------------------------------------------------
    eval_ts = pd.Timestamp(scoring_res.eval_date)
    eval_loc = cal.get_loc(eval_ts)
    prev_loc = eval_loc - 5

    def _at(col: str, loc: int = eval_loc) -> Optional[float]:
        if loc < 0 or col not in pfso_hist.columns:
            return None
        v = pfso_hist[col].iloc[loc]
        return None if pd.isna(v) else float(v)

    latest_scores = {k: _at(k) for k in ("P", "F", "S", "O")}
    latest_ungated = {"F": _at("F_ungated"), "O": _at("O_ungated")}
    position_dual = {"P_price": _at("P_price"), "P_val": _at("P_val")}
    latest_deltas_5d: Dict[str, Optional[float]] = {}
    for k in ("P", "F", "S", "O"):
        now_v = latest_scores[k]
        prv_v = _at(k, prev_loc)
        latest_deltas_5d[k] = (now_v - prv_v) if (now_v is not None and prv_v is not None) else None

    r_lvl = int(pfso_hist["risk_level"].iloc[eval_loc])
    o_lvl = int(pfso_hist["opp_level"].iloc[eval_loc])
    veto_now = bool(pfso_hist["credit_veto"].iloc[eval_loc])
    val_veto_now = bool(pfso_hist["val_eps_veto"].iloc[eval_loc])

    val_bundle = getattr(bundle, "valuation", None)
    val_summary: Dict[str, Any] = {}
    if val_bundle is not None:
        val_summary = {
            "etfs": val_bundle.current,
            "cape": val_bundle.cape_current,
        }

    sub_components = {
        "P": {
            "价格位置子项": position_dual["P_price"],
            "基本面估值子项": position_dual["P_val"],
            "52周高点分位": _at("p_dd52"),
            "行业广度位置分位": _at("p_breadth"),
        },
        "F": {
            "估值ERP与盈利背离": _at("div_val"),
            "细分信用-权益背离": _at("div_credit"),
            "广度-指数背离": _at("div_breadth"),
            "流动性/NFCI背离": _at("div_liq"),
        },
        "O": {
            "恐慌回落与期限修复": _at("rep_vol"),
            "细分信用利差止血": _at("rep_credit"),
            "流动性与NFCI缓和": _at("rep_liq_macro"),
            "广度与盈利缓冲": _at("rep_breadth"),
        },
    }

    joint_state = classify_joint_state(
        latest_scores["P"],
        latest_scores["F"],
        latest_scores["S"],
        latest_scores["O"],
        r_lvl,
        o_lvl,
    )

    details = scoring_res.indicator_details
    risk_ev: List[str] = []
    opp_ev: List[str] = []
    watchlist: List[str] = []

    t5_raw = details.get("T5", {}).get("raw")
    t1_raw = details.get("T1", {}).get("raw")
    v2_raw = details.get("V2", {}).get("raw")
    c2_z_d5 = details.get("C2", {}).get("z_5d_delta")
    v5_z_d5 = details.get("V5", {}).get("z_5d_delta")
    s2_raw = details.get("S2", {}).get("raw")

    spy_val = val_summary.get("etfs", {}).get("SPY", {})
    smh_val = val_summary.get("etfs", {}).get("SMH", {})
    cape_val = val_summary.get("cape", {})

    # Risk evidence items
    if latest_scores["S"] is not None and latest_scores["S"] >= 70.0:
        risk_ev.append(f"现实压力处于高位（S={latest_scores['S']:.0f}/100），短期路径波动与回撤压力依然显著。")
    if spy_val.get("erp_pp") is not None and spy_val["erp_pp"] < 0.75:
        risk_ev.append(
            f"股权风险溢价偏薄：SPY Forward P/E={spy_val['forward_pe']:.1f}x，相对 10Y 美债的 Forward ERP 仅 {spy_val['erp_pp']:+.2f}%（{spy_val.get('erp_zone', '')}），Shiller CAPE={cape_val.get('cape', '—')}x。"
        )
    if (position_dual["P_price"] or 0.0) >= 45.0:
        for ch_key, ch_label in (
            ("div_val", "高估值低ERP透支或盈利预期滞后于股价"),
            ("div_credit", "细分信用（HY/IG/CCC-BB）相对权益走弱背离"),
            ("div_breadth", "真实市场广度滞后于指数位置"),
            ("div_liq", "净流动性或NFCI金融条件弱于股价表现"),
            ("div_vol", "低波动表面下期权尾部定价抬升"),
        ):
            cv = _at(ch_key)
            if cv is not None and cv >= 0.50:
                risk_ev.append(f"结构脆弱项 · {ch_label}（残差 {cv:+.2f}σ）。")
    for p_code in ("C", "T", "V", "M", "L"):
        pv = scoring_res.latest_pillars.get(p_code)
        if pv is not None and pv <= -0.75 and len(risk_ev) < 4:
            risk_ev.append(f"{config.PILLAR_NAMES[p_code]}支柱显著承压（z={pv:+.2f}）。")
    if veto_now:
        risk_ev.append("信用否决生效：高收益/低评级信用利差仍在加速走阔，阻断左侧机会升级。")
    if val_veto_now:
        risk_ev.append("基本面估值否决生效：估值处于高位且隐含一致预期 EPS 出现下修。")
    if not risk_ev:
        risk_ev.append("当前未见显著跨资产结构背离或系统性压力扩散。")

    # Opportunity evidence items
    if (position_dual["P_price"] or 100.0) <= 42.0:
        dd_txt = f"（SPY 距52周高点 {t5_raw:+.1f}%、距200日线 {t1_raw:+.1f}%）" if (t5_raw is not None and t1_raw is not None) else ""
        p_val_txt = f"，但基本面估值位置为 {position_dual['P_val']:.0f}/100" if position_dual["P_val"] is not None else ""
        opp_ev.append(f"价格位置已回落至折让区间（P_price={position_dual['P_price']:.0f}/100{p_val_txt}）{dd_txt}。")
    if spy_val.get("feps_63d_chg") is not None and spy_val["feps_63d_chg"] > 0:
        smh_eps_txt = f"，SMH 隐含EPS 63日 {smh_val['feps_63d_chg']:+.1f}%（Fwd PE {smh_val['forward_pe']:.1f}x）" if smh_val.get("feps_63d_chg") is not None else ""
        opp_ev.append(
            f"盈利预期背景：SPY 隐含 Forward EPS 近63日变动 {spy_val['feps_63d_chg']:+.1f}%{smh_eps_txt}。样本内 EPS 上修与未来收益负相关，只作背景，不写成支撑证据。"
        )
    if v5_z_d5 is not None and v5_z_d5 >= 0.25:
        opp_ev.append(f"波动风险溢价近 5 日边际改善（V5 Δz={v5_z_d5:+.2f}），恐慌冲击斜率放缓。")
    if c2_z_d5 is not None and c2_z_d5 >= 0.15:
        opp_ev.append(f"高收益信用代理近 5 日边际企稳（C2 Δz={c2_z_d5:+.2f}）。")
    for ch_key, ch_label in (
        ("rep_breadth", "真实行业/指数广度与基本面盈利提供底部缓冲"),
        ("rep_liq_macro", "流动性、NFCI金融条件或跨资产紧缩边际缓和"),
    ):
        rv = _at(ch_key)
        if rv is not None and rv >= 0.20:
            opp_ev.append(f"边际修复项 · {ch_label}（强度 {rv:+.2f}）。")
    if s2_raw is not None and s2_raw <= -15.0 and len(opp_ev) < 5:
        opp_ev.append(f"AI/半导体技术面已深幅出清（SMH 偏离200日线 {s2_raw:+.1f}%）。")
    if not opp_ev:
        if (position_dual["P_price"] or 0.0) > 55.0:
            opp_ev.append(f"价格位置偏高（P_price={position_dual['P_price']:.0f}/100），低位错杀门控未开启。")
        else:
            opp_ev.append("价格虽有回撤，但平滑后边际修复动能尚未形成 3 日共振确认。")

    if v2_raw is not None and v2_raw >= 0.94:
        watchlist.append(f"波动期限结构（VIX/VIX3M={v2_raw:.2f}）能否回落至 0.92 下方确认短端恐慌退潮。")
    watchlist.append("高收益与低评级信用利差（HY OAS、CCC-BB 利差与 HYG/IEF）是否连续止血（解除信用否决）。")
    watchlist.append("10Y 实际利率（DFII10）与美债收益率能否回落以打开 Forward ERP 修复空间。")
    watchlist.append("SPY / SMH 隐含 Forward EPS 一致预期能否继续维持正增长（防止杀估值演变为杀盈利）。")

    s_txt = f"{latest_scores['S']:.0f}" if latest_scores["S"] is not None else "—"
    if r_lvl >= 2:
        calib = f"现实压力 S={s_txt} 尚低，但高位估值/结构背离确认（{RISK_LEVEL_LABELS[r_lvl]}）：风险预算收紧，趁波动率偏低可考虑提前布局保护（比例由主观仓位决定）。"
    elif r_lvl == 1:
        calib = f"高位脆弱性抬升（{RISK_LEVEL_LABELS[r_lvl]}）：维持基础仓位但不再追高加杠杆，盯紧 ERP 与信用利差背离。"
    elif o_lvl >= 2:
        calib = f"现实压力 S={s_txt} 虽高，但经 EMA 降噪与 3 日确认已触发「{OPP_LEVEL_LABELS[o_lvl]}」且盈利预期稳健：避免底部顺周期砍仓，可按分批节奏左侧再平衡（单批克制，等信用/广度确认）。"
    elif o_lvl == 1:
        calib = f"现实压力 S={s_txt} 提示波动未平，同时 3 日确认触发「{OPP_LEVEL_LABELS[o_lvl]}」：避免情绪化杀跌，保留现金弹性等待信用与期限结构进一步转正。"
    elif latest_scores["S"] is not None and latest_scores["S"] >= 75.0:
        veto_note = "（当前信用否决生效）" if veto_now else ""
        calib = f"现实压力 S={s_txt} 高企且平滑后机会分尚未过线（O={latest_scores['O'] or 0:.0f}）{veto_note}：以控制回撤为先，等待信用止血与 3 日企稳确认。"
    else:
        calib = f"现实压力 S={s_txt} 处于常态区间，高位背离与低位错杀预警均未触发，按基础风险预算区间平稳运行。"

    risk_invalidation = "SPY 放量突破前高且行业广度（T3>70%）与信用利差同步转强确认扩散。"
    opp_invalidation = "信用否决触发（高收益/CCC利差加速走阔破位）、隐含EPS转负下修，或 VIX/VIX3M 持续倒挂（>1.03）。"

    veto_suffix = []
    if veto_now:
        veto_suffix.append("信用否决")
    if val_veto_now:
        veto_suffix.append("估值盈利否决")
    opp_label = OPP_LEVEL_LABELS[o_lvl] + (f"（{'/'.join(veto_suffix)}限级）" if (veto_suffix and o_lvl == 1) else "")

    risk_alert = {"level": r_lvl, "label": RISK_LEVEL_LABELS[r_lvl], "invalidation": risk_invalidation}
    opp_alert = {"level": o_lvl, "label": opp_label, "invalidation": opp_invalidation}

    ver = version_meta or {
        "model_version": config.MODEL_VERSION_TAG,
        "git_commit": "nogit",
        "config_hash": "0000000000",
        "version_id": config.MODEL_VERSION_TAG,
    }
    spy_px = float(spy.at[eval_ts]) if (not spy.empty and eval_ts in spy.index and pd.notna(spy.at[eval_ts])) else None
    smh_s = _acol("SMH")
    smh_px = float(smh_s.at[eval_ts]) if (not smh_s.empty and eval_ts in smh_s.index and pd.notna(smh_s.at[eval_ts])) else None

    ledger_payloads: List[Dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).astimezone().isoformat()
    scores_snap = {
        "P": None if latest_scores["P"] is None else round(latest_scores["P"], 1),
        "P_price": None if position_dual["P_price"] is None else round(position_dual["P_price"], 1),
        "P_val": None if position_dual["P_val"] is None else round(position_dual["P_val"], 1),
        "F": None if latest_scores["F"] is None else round(latest_scores["F"], 1),
        "S": None if latest_scores["S"] is None else round(latest_scores["S"], 1),
        "O": None if latest_scores["O"] is None else round(latest_scores["O"], 1),
        "composite": None if scoring_res.latest_composite is None else round(float(scoring_res.latest_composite), 3),
    }

    if r_lvl >= 1:
        ledger_payloads.append(
            {
                "signal_id": f"{scoring_res.eval_date}_risk_L{r_lvl}_{ver['config_hash'][:6]}",
                "issued_at": now_iso,
                "asof_date": scoring_res.asof_date,
                "eval_date": scoring_res.eval_date,
                "origin": origin,
                "signal_type": "risk",
                "level": r_lvl,
                "level_label": RISK_LEVEL_LABELS[r_lvl],
                "scores": scores_snap,
                "thesis": "；".join(s.rstrip("。") for s in risk_ev[:2]) + "。",
                "counter_evidence": opp_ev[0] if opp_ev else "价格趋势尚未跌破长期均线。",
                "invalidation": risk_invalidation,
                "horizons": [5, 21, 63],
                "spy_price": round(spy_px, 2) if spy_px else None,
                "smh_price": round(smh_px, 2) if smh_px else None,
                "version_id": ver["version_id"],
                "git_commit": ver["git_commit"],
                "config_hash": ver["config_hash"],
            }
        )

    if o_lvl >= 1:
        ledger_payloads.append(
            {
                "signal_id": f"{scoring_res.eval_date}_opp_L{o_lvl}_{ver['config_hash'][:6]}",
                "issued_at": now_iso,
                "asof_date": scoring_res.asof_date,
                "eval_date": scoring_res.eval_date,
                "origin": origin,
                "signal_type": "opportunity",
                "level": o_lvl,
                "level_label": opp_label,
                "scores": scores_snap,
                "thesis": "；".join(s.rstrip("。") for s in opp_ev[:2]) + "。",
                "counter_evidence": risk_ev[0] if risk_ev else "现实波动与趋势压力尚未完全解除。",
                "invalidation": opp_invalidation,
                "horizons": [5, 21, 63],
                "spy_price": round(spy_px, 2) if spy_px else None,
                "smh_price": round(smh_px, 2) if smh_px else None,
                "version_id": ver["version_id"],
                "git_commit": ver["git_commit"],
                "config_hash": ver["config_hash"],
            }
        )

    return PFSOResult(
        history=pfso_hist,
        eval_date=scoring_res.eval_date,
        asof_date=scoring_res.asof_date,
        latest_scores=latest_scores,
        position_dual=position_dual,
        latest_deltas_5d=latest_deltas_5d,
        sub_components=sub_components,
        valuation_summary=val_summary,
        risk_alert=risk_alert,
        opp_alert=opp_alert,
        credit_veto_active=veto_now,
        val_eps_veto_active=val_veto_now,
        joint_state=joint_state,
        risk_budget_calibration=calib,
        risk_evidence=risk_ev,
        opp_evidence=opp_ev,
        next_watchlist=watchlist,
        active_ledger_Payloads=ledger_payloads,
        latest_ungated=latest_ungated,
    )
