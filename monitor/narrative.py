"""Deterministic Chinese narrative generation: conclusions, actions, changes, counter-evidence, triggers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from . import config
from .indicators import IndicatorBundle
from .scoring import ScoringResult


def _fmt_num(val: Optional[float], digits: int = 2, signed: bool = False, suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "N/A"
    fmt = f"{float(val):+.{digits}f}" if signed else f"{float(val):.{digits}f}"
    return f"{fmt}{suffix}"


def _fmt_pct(val: Optional[float], digits: int = 1, signed: bool = True) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    v = float(val) * 100.0
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def hedge_advice(
    regime: Optional[str],
    vix_3y_pct: Optional[float],
    vix_vix3m: Optional[float],
    comp_5d_delta: Optional[float],
    phase: Optional[str] = None,
) -> str:
    """Select tactical hedging instrument guidance based on VIX 3y percentile, term structure, phase, and regime."""
    rank = config.REGIME_RANK.get(regime or "", 2)
    neutral_rank = config.REGIME_RANK["中性"]

    if phase == "低位修复":
        if vix_3y_pct is not None and not pd.isna(vix_3y_pct) and float(vix_3y_pct) > 70.0:
            return "已自阶段低点反弹且波动率仍偏贵，不宜追买保护；维持既有保护，待趋势/信用确认后再评估保护成本。"
        return "处于低位修复阶段，维持既有保护、不追空，视反弹延续度择机优化对冲成本。"

    if vix_3y_pct is not None and not pd.isna(vix_3y_pct):
        pct = float(vix_3y_pct)
        if pct < 30.0 and rank <= neutral_rank:
            return "保护便宜，买 1–3M SPX/QQQ put spread（约 5–10% OTM）。"
        if pct > 80.0 and vix_vix3m is not None and not pd.isna(vix_vix3m) and float(vix_vix3m) > 1.0:
            return "恐慌期波动昂贵，不追买保护，以压低单笔风险预算代替；必须对冲时用 put spread 降低 vega 成本。"
        if (
            pct > 70.0
            and vix_vix3m is not None
            and not pd.isna(vix_vix3m)
            and float(vix_vix3m) < 0.92
            and comp_5d_delta is not None
            and not pd.isna(comp_5d_delta)
            and float(comp_5d_delta) > 0.2
        ):
            return "恐慌消退，分批恢复风险预算，逐步评估保护成本。"
    return "如需保护优先用指数 put spread，比例由主观仓位决定。"


def phase_guidance(
    phase: Optional[str],
    comp_now: Optional[float],
    comp_20d_min: Optional[float],
    bounce_20d: Optional[float],
    d5: Optional[float],
) -> str:
    """Objective interpretation of current cycle phase (level x momentum)."""
    if not phase:
        return ""
    if phase == "低位修复":
        return (
            f"综合分已自近 20 日低点（{_fmt_num(comp_20d_min, 2, True)}）反弹 {_fmt_num(bounce_20d, 2, True)}，"
            f"近 5 日回升 {_fmt_num(d5, 2, True)}。此时机械减仓或追买保护已偏晚，更适合控制节奏、避免情绪化砍仓，等待趋势与信用二次确认后再逐步回补风险敞口。"
        )
    if phase == "低位恶化":
        return (
            f"综合分处于低位（{_fmt_num(comp_now, 2, True)}）且尚未脱离下行压力（近 5 日 {_fmt_num(d5, 2, True)}），"
            "属于风险扩散期，应优先控制净暴露与尾部回撤，待动能止跌再评估左侧机会。"
        )
    if phase == "高位转弱":
        return (
            f"综合分尚在中高位（{_fmt_num(comp_now, 2, True)}）但近 5 日快速回落 {_fmt_num(d5, 2, True)}，"
            "属于左侧提前减速窗口，可在波动率尚未全面昂贵前提前收紧仓位或布局指数保护。"
        )
    if phase == "顺风扩张":
        return "综合分位于顺风区间且动能稳定，可按常规风险预算维持参与，同时盯紧触发器防止高位钝化。"
    return "综合分接近近 3 年中枢且变化平缓，维持中性风险预算，等待方向突破。"


def compute_ai_tilt(
    ai_score: Optional[float],
    regime: Optional[str],
    indicator_details: Dict[str, Dict[str, Any]],
) -> Dict[str, str]:
    """AI/semiconductor relative-strength description (not a tilt instruction).

    Logic review (2026-12-21): the leadership score describes已发生的
    relative strength; in-sample it has no discrimination for future
    SMH-SPY relative return, so 超配/低配 labels were retired.
    """
    if ai_score is None or pd.isna(ai_score):
        return {"label": "相对强弱数据不足", "raw_label": "数据不足", "reason": "AI/半导体板块指标数据不完整。"}

    val = float(ai_score)
    if val > config.AI_TILT_OVERWEIGHT_THRESHOLD:
        raw_label = "相对强弱偏强"
    elif val < config.AI_TILT_UNDERWEIGHT_THRESHOLD:
        raw_label = "相对强弱偏弱"
    else:
        raw_label = "相对强弱中性"
    label = raw_label

    s1 = indicator_details.get("S1", {}).get("raw")
    s2 = indicator_details.get("S2", {}).get("raw")
    s3 = indicator_details.get("S3", {}).get("raw")
    s4 = indicator_details.get("S4", {}).get("raw")
    reason = (
        f"板块领导力分 {val:+.2f}：SMH/SPY 63日超额 {_fmt_num(s1, 1, True, '%')}，"
        f"SMH 偏离200日线 {_fmt_num(s2, 1, True, '%')}，"
        f"QQQ/SPY 63日 {_fmt_num(s3, 1, True, '%')}，"
        f"SMH 20日实现波动 {_fmt_num(s4, 1, False, '%')}。"
        "只说明已发生的相对强弱；样本内对未来相对收益无区分度，不给超配/低配指令。"
    )
    return {"label": label, "raw_label": raw_label, "reason": reason}


def classify_trigger_status(
    value: Optional[float],
    threshold: float,
    *,
    trigger_when: str,  # "below" or "above"
    ref_span: float,
) -> str:
    """Three-state trigger status: '触发' / '接近' (<25% of ref_span) / '安全'."""
    if value is None or pd.isna(value):
        return "数据缺失"
    v = float(value)
    if trigger_when == "below":
        margin = v - threshold
    else:
        margin = threshold - v
    if margin <= 0.0:
        return "触发"
    if ref_span > 0 and margin < 0.25 * ref_span:
        return "接近"
    return "安全"


def build_triggers(bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> List[Dict[str, str]]:
    """Build the 6-item objective trigger watchlist."""
    aux = bundle.aux

    def _last(name: str) -> Optional[float]:
        s = aux.get(name)
        if s is None or s.empty or eval_ts not in s.index:
            return None
        v = s.at[eval_ts]
        return None if pd.isna(v) else float(v)

    spy = _last("SPY")
    spy_200 = _last("SPY_200DMA")
    spy_dist = ((spy / spy_200 - 1.0) * 100.0) if (spy is not None and spy_200 and spy_200 > 0) else None

    v2 = _last("VIX_VIX3M")

    hyg_ief_s = aux.get("HYG_IEF", pd.Series(dtype="float64"))
    hyg_ief = _last("HYG_IEF")
    hyg_low63 = None
    hyg_span = 0.0
    if not hyg_ief_s.empty and eval_ts in hyg_ief_s.index:
        loc = hyg_ief_s.index.get_loc(eval_ts)
        win = hyg_ief_s.iloc[max(0, loc - 63):loc].dropna()
        if len(win) >= 10:
            hyg_low63 = float(win.min())
            hyg_span = max(float(win.max()) - hyg_low63, hyg_low63 * 0.02)

    m1 = bundle.raw.at[eval_ts, "M1"] if ("M1" in bundle.raw.columns and eval_ts in bundle.raw.index) else None
    m1 = None if (m1 is None or pd.isna(m1)) else float(m1)

    smh = _last("SMH")
    smh_50 = _last("SMH_50DMA")
    smh_dist = ((smh / smh_50 - 1.0) * 100.0) if (smh is not None and smh_50 and smh_50 > 0) else None

    net_liq_4w = _last("net_liq_4w_chg")

    return [
        {
            "name": "SPY 相对 200 日均线",
            "current": (
                f"{spy:.2f}（距200DMA {spy_dist:+.2f}%）"
                if (spy is not None and spy_dist is not None)
                else "N/A"
            ),
            "threshold": f"{spy_200:.2f}（0.0%）" if spy_200 is not None else "200DMA",
            "status": classify_trigger_status(spy_dist, 0.0, trigger_when="below", ref_span=10.0),
            "implication": "已发生的趋势状态；与信用转负叠加时 G2 上限为中性。样本内触发状态未来收益并不差，只作路径风险提示，不下收紧指令。",
        },
        {
            "name": "波动率期限结构（VIX/VIX3M）",
            "current": _fmt_num(v2, 3),
            "threshold": "1.000",
            "status": classify_trigger_status(v2, 1.0, trigger_when="above", ref_span=0.20),
            "implication": "突破 1.00 即期限倒挂，G1 上限为谨慎；只报状态与路径含义，不下指令。",
        },
        {
            "name": "高收益信用代理（HYG/IEF）",
            "current": _fmt_num(hyg_ief, 4),
            "threshold": f"63日低点 {_fmt_num(hyg_low63, 4)}",
            "status": classify_trigger_status(
                hyg_ief, hyg_low63 if hyg_low63 is not None else 0.0, trigger_when="below", ref_span=hyg_span
            )
            if hyg_low63 is not None
            else "数据缺失",
            "implication": "跌破 63 日低点是信用代理已走弱的状态描述；只作路径风险提示，不下指令。",
        },
        {
            "name": "美元兑日元 21 日变化（套息压力）",
            "current": _fmt_num(m1, 2, True, "%"),
            "threshold": "-3.00%",
            "status": classify_trigger_status(m1, -3.0, trigger_when="below", ref_span=3.0),
            "implication": "21 日跌幅超过 3%（日元急升）是已发生的跨资产状态；样本内触发后未来收益反而偏好，只报状态，不下指令。",
        },
        {
            "name": "半导体 ETF（SMH）相对 50 日均线",
            "current": (
                f"{smh:.2f}（距50DMA {smh_dist:+.2f}%）"
                if (smh is not None and smh_dist is not None)
                else "N/A"
            ),
            "threshold": f"{smh_50:.2f}（0.0%）" if smh_50 is not None else "50DMA",
            "status": classify_trigger_status(smh_dist, 0.0, trigger_when="below", ref_span=10.0),
            "implication": "AI/半导体相对强弱已转弱的状态描述；样本内对相对收益无区分度，不下调倾斜、不下指令。",
        },
        {
            "name": "净流动性 4 周变化",
            "current": _fmt_num(net_liq_4w, 2, True, "%"),
            "threshold": "0.00%",
            "status": classify_trigger_status(net_liq_4w, 0.0, trigger_when="below", ref_span=2.0),
            "implication": "转负是净流动性 4 周净回笼的已发生状态；只作背景与路径提示，不下指令。",
        },
    ]


def build_narrative(
    scoring_res: ScoringResult,
    bundle: IndicatorBundle,
    evidence_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate complete deterministic Chinese narrative & recommendations."""
    eval_ts = pd.Timestamp(scoring_res.eval_date)
    hist = scoring_res.history
    eval_loc = hist.index.get_loc(eval_ts)
    prev_loc = eval_loc - 5

    comp_now = scoring_res.latest_composite
    comp_prev = (
        float(hist["composite"].iloc[prev_loc])
        if prev_loc >= 0 and pd.notna(hist["composite"].iloc[prev_loc])
        else None
    )
    comp_5d_delta = (comp_now - comp_prev) if (comp_now is not None and comp_prev is not None) else None

    regime = scoring_res.latest_regime
    phase = scoring_res.latest_phase
    conf = scoring_res.latest_confidence
    pillars = scoring_res.latest_pillars
    details = scoring_res.indicator_details

    # 1. One-liner conclusion
    if comp_now is None or regime is None:
        one_liner = f"数据不足（置信度{conf}）——可用核心支柱或数据覆盖不足（需≥4柱且覆盖≥70%），无法给出可靠市场状态判断。"
    else:
        weighted = [
            (p, float(pillars[p]) * config.PILLAR_WEIGHTS[p], float(pillars[p]))
            for p in config.CORE_PILLARS
            if pillars.get(p) is not None
        ]
        pos_list = sorted([x for x in weighted if x[1] > 0], key=lambda x: x[1], reverse=True)
        neg_list = sorted([x for x in weighted if x[1] < 0], key=lambda x: x[1])

        if pos_list and neg_list:
            driver_text = f"{config.PILLAR_NAMES[pos_list[0][0]]}支撑，{config.PILLAR_NAMES[neg_list[0][0]]}压制"
        elif pos_list:
            top_names = "、".join(config.PILLAR_NAMES[x[0]] for x in pos_list[:2])
            driver_text = f"各支柱共振偏强，{top_names}领涨支撑"
        elif neg_list:
            bot_names = "、".join(config.PILLAR_NAMES[x[0]] for x in neg_list[:2])
            driver_text = f"各支柱普遍承压，{bot_names}压制最重"
        else:
            driver_text = "各支柱读数接近中性"

        if comp_5d_delta is None:
            delta_text = "较一周前变化暂缺"
        elif comp_5d_delta > 0.03:
            delta_text = f"较一周前升{comp_5d_delta:+.2f}"
        elif comp_5d_delta < -0.03:
            delta_text = f"较一周前降{comp_5d_delta:+.2f}"
        else:
            delta_text = f"较一周前持平（{comp_5d_delta:+.2f}）"

        phase_tag = f" · {phase}" if phase else ""
        one_liner = f"{regime}{phase_tag}（综合 {comp_now:+.2f}，置信度{conf}）——{driver_text}；{delta_text}。"
        if scoring_res.latest_guardrails:
            raw_rank = config.REGIME_RANK.get(scoring_res.latest_regime_raw or "", 2)
            bound = config.REGIME_RANK.get(regime or "", 2) < raw_rank
            bind_text = "护栏实际绑定并压低档位" if bound else "当前档位本就在上限之下，护栏未实际绑定"
            one_liner += f"护栏状态：{'；'.join(scoring_res.latest_guardrails)}（{bind_text}）。"

    # 2. Top 3 core judgments (sorted by |pillar_score * pillar_weight|)
    vix_3y_pct_s = bundle.aux.get("VIX_3Y_PCT", pd.Series(dtype="float64"))
    vix_3y_pct = (
        float(vix_3y_pct_s.at[eval_ts])
        if (not vix_3y_pct_s.empty and eval_ts in vix_3y_pct_s.index and pd.notna(vix_3y_pct_s.at[eval_ts]))
        else None
    )

    tpl_ctx = {
        "l1": _fmt_num(details.get("L1", {}).get("raw"), 1, True, "%"),
        "l2": _fmt_num(details.get("L2", {}).get("raw"), 2, True),
        "l4": _fmt_num(details.get("L4", {}).get("raw"), 1, True, "bp"),
        "vix_pct": f"{vix_3y_pct:.0f}%" if vix_3y_pct is not None else "N/A",
        "v2": _fmt_num(details.get("V2", {}).get("raw"), 2),
        "v4": _fmt_num(details.get("V4", {}).get("raw"), 1),
        "v5": _fmt_num(details.get("V5", {}).get("raw"), 1, True, "pt"),
        "c1": _fmt_num(details.get("C1", {}).get("raw"), 1, True, "%"),
        "c2": _fmt_num(details.get("C2", {}).get("raw"), 1, True, "%"),
        "c3": _fmt_num(details.get("C3", {}).get("raw"), 0, True, "bp"),
        "t1": _fmt_num(details.get("T1", {}).get("raw"), 1, True, "%"),
        "t2": _fmt_num(details.get("T2", {}).get("raw"), 1, True, "%"),
        "t3": _fmt_num(details.get("T3", {}).get("raw"), 0, False, "%"),
        "t4": _fmt_num(details.get("T4", {}).get("raw"), 0, False, "%"),
        "t5": _fmt_num(details.get("T5", {}).get("raw"), 1, True, "%"),
        "m1": _fmt_num(details.get("M1", {}).get("raw"), 1, True, "%"),
        "m2": _fmt_num(details.get("M2", {}).get("raw"), 1, True, "%"),
        "m3": _fmt_num(details.get("M3", {}).get("raw"), 2, True, "pt"),
    }

    ranked_pillars = sorted(
        [(p, float(pillars[p])) for p in config.CORE_PILLARS if pillars.get(p) is not None],
        key=lambda x: abs(x[1] * config.PILLAR_WEIGHTS[x[0]]),
        reverse=True,
    )
    core_judgments: List[Dict[str, str]] = []
    for p, score in ranked_pillars[:3]:
        polarity = "pos" if score >= 0 else "neg"
        meaning = config.PILLAR_TEMPLATES[p][polarity].format(**tpl_ctx)
        if p == "V" and polarity == "neg":
            v2_raw = details.get("V2", {}).get("raw")
            if v2_raw is not None and not pd.isna(v2_raw) and float(v2_raw) >= 1.0:
                meaning += "期限已倒挂，近端定价高于远端。"
            elif v2_raw is not None and not pd.isna(v2_raw) and float(v2_raw) >= 0.92:
                meaning += "期限接近倒挂区。"
            else:
                meaning += "期限未倒挂，不读作市场为近端尾部风险付费。"
        core_judgments.append(
            {
                "pillar": p,
                "pillar_name": config.PILLAR_NAMES[p],
                "score": f"{score:+.2f}",
                "text": f"{config.PILLAR_NAMES[p]}（{score:+.2f}）：{meaning}",
            }
        )

    # 3. Action reference
    v2_val = details.get("V2", {}).get("raw") if details.get("V2", {}).get("fresh") else None
    ai_info = compute_ai_tilt(scoring_res.latest_ai_score, regime, details)
    actions = {
        # Beta/hedge mechanical mapping retired (batch 2): risk-budget
        # language only, no position instruction from the environment layer.
        "risk_budget": config.RISK_BUDGET_LANGUAGE.get(regime or "", "风险预算中性；单笔风险不放大"),
        "hedge_tool": hedge_advice(regime, vix_3y_pct, v2_val, comp_5d_delta, phase=phase),
        "ai_tilt": ai_info["label"],
        "ai_reason": ai_info["reason"],
    }
    p_guide = phase_guidance(
        phase,
        comp_now,
        scoring_res.latest_comp_20d_min,
        scoring_res.latest_comp_bounce_20d,
        comp_5d_delta,
    )

    # 4. Key 5-day changes (indicator z_5d_delta * weight, top 3 pos & top 3 neg)
    change_items = []
    for spec in config.CORE_INDICATORS:
        d = details.get(spec.id, {})
        delta = d.get("z_5d_delta")
        if delta is not None and d.get("z") is not None and d.get("z_5d_ago") is not None:
            change_items.append((delta * spec.weight, spec, d))

    pos_changes = sorted([x for x in change_items if x[0] > 0], key=lambda x: x[0], reverse=True)[:3]
    neg_changes = sorted([x for x in change_items if x[0] < 0], key=lambda x: x[0])[:3]

    def _fmt_change(item: tuple) -> str:
        _, spec, d = item
        return f"{spec.name_cn}（{spec.id}）：z 从 {d['z_5d_ago']:+.2f} 变为 {d['z']:+.2f}（{d['z_5d_delta']:+.2f}）"

    key_changes = {
        "improving": [_fmt_change(x) for x in pos_changes],
        "deteriorating": [_fmt_change(x) for x in neg_changes],
    }

    # 5. Counter-evidence (opposite sign to composite & |score| > 0.5)
    counter_evidence: List[str] = []
    if comp_now is not None:
        comp_sign = 1 if comp_now >= 0 else -1
        for p in config.CORE_PILLARS:
            ps = pillars.get(p)
            if ps is not None and (ps * comp_sign < 0) and abs(ps) > 0.5:
                side = "偏多支撑" if ps > 0 else "偏空警示"
                counter_evidence.append(
                    f"支柱反方 · {config.PILLAR_NAMES[p]}（{ps:+.2f}）：与综合方向相反，发出{side}信号。"
                )
        ind_counters = []
        for spec in config.CORE_INDICATORS:
            d = details.get(spec.id, {})
            zv = d.get("z")
            if zv is not None and (zv * comp_sign < 0) and abs(zv) > 0.5:
                ind_counters.append((abs(zv * spec.weight), spec, d))
        ind_counters.sort(key=lambda x: x[0], reverse=True)
        for _, spec, d in ind_counters[:4]:
            counter_evidence.append(
                f"指标反方 · {spec.name_cn}（{spec.id}，z={d['z']:+.2f}，读数 {_fmt_num(d.get('raw'), 2, False, spec.unit)}）：走势背离当前主判断。"
            )
    if not counter_evidence:
        counter_evidence.append("当前五支柱与核心指标方向高度一致，未发现显著（|z|>0.5）反方信号。")

    # 6. Trigger watchlist
    triggers = build_triggers(bundle, eval_ts)

    # 7. Historical evidence summary
    buckets = {b["bucket"]: b for b in evidence_data.get("buckets", [])}
    cur_bucket = buckets.get(scoring_res.latest_regime_raw or "")
    bench_bucket = buckets.get("全样本基准")
    analog_sum = evidence_data.get("analogs", {}).get("summary", {})

    ev_parts: List[str] = []
    if cur_bucket and bench_bucket:
        spy21 = cur_bucket["assets"].get("SPY", {}).get("fwd_21d", {})
        spy63 = cur_bucket["assets"].get("SPY", {}).get("fwd_63d", {})
        smh63 = cur_bucket["assets"].get("SMH", {}).get("fwd_63d", {})
        b_spy63 = bench_bucket["assets"].get("SPY", {}).get("fwd_63d", {})
        ev_parts.append(
            f"处于「{scoring_res.latest_regime_raw}」桶（N={cur_bucket['n_days']}）时，"
            f"SPY 未来21日中位收益 {_fmt_pct(spy21.get('median'))}（胜率 {_fmt_pct(spy21.get('win_rate'), 0, False)}），"
            f"63日中位收益 {_fmt_pct(spy63.get('median'))}（全样本基准 {_fmt_pct(b_spy63.get('median'))}，胜率 {_fmt_pct(spy63.get('win_rate'), 0, False)}）；"
            f"SMH 63日中位收益 {_fmt_pct(smh63.get('median'))}（胜率 {_fmt_pct(smh63.get('win_rate'), 0, False)}）。"
        )
    if analog_sum and analog_sum.get("n", 0) > 0:
        a_spy21 = analog_sum.get("spy_fwd21", {})
        a_spy63 = analog_sum.get("spy_fwd63", {})
        a_smh63 = analog_sum.get("smh_fwd63", {})
        ev_parts.append(
            f"五支柱最相近的 {analog_sum['n']} 个历史类比日后："
            f"SPY 21日中位 {_fmt_pct(a_spy21.get('median'))}、63日中位 {_fmt_pct(a_spy63.get('median'))}（胜率 {_fmt_pct(a_spy63.get('win_rate'), 0, False)}）；"
            f"SMH 63日中位 {_fmt_pct(a_smh63.get('median'))}。"
        )
    disclaimer = "样本重叠、N 有限，仅作概率参考，不构成投资建议。"
    evidence_summary = " ".join(ev_parts) if ev_parts else "历史样本不足，暂无分桶/类比统计。"

    return {
        "one_liner": one_liner,
        "phase": phase,
        "phase_guidance": p_guide,
        "comp_5d_delta": comp_5d_delta,
        "vix_3y_pct": vix_3y_pct,
        "core_judgments": core_judgments,
        "actions": actions,
        "key_changes": key_changes,
        "counter_evidence": counter_evidence,
        "triggers": triggers,
        "evidence_summary": evidence_summary,
        "disclaimer": disclaimer,
    }
