"""Report renderer: interactive offline editorial HTML report, 1-page brief.md, snapshot.json, daily archive."""

from __future__ import annotations

import html
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from . import config, report_v2_sections
from .indicators import IndicatorBundle
from .ingest import Sources
from .scoring import ScoringResult


def _esc(text: Any) -> str:
    return html.escape(str(text if text is not None else ""))


def _fmt_num(val: Optional[float], digits: int = 2, signed: bool = False, suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "—"
    v = float(val)
    return (f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}") + suffix


def _fmt_pct(val: Optional[float], digits: int = 1, signed: bool = True) -> str:
    if val is None or pd.isna(val):
        return "—"
    v = float(val) * 100.0
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def _regime_tone(regime: Optional[str]) -> str:
    if regime in {"进攻", "偏多"}:
        return "pos"
    if regime in {"防守", "谨慎"}:
        return "neg"
    return "mid"


def _score_tone(val: Optional[float]) -> str:
    if val is None or pd.isna(val):
        return "mid"
    if float(val) >= 0.25:
        return "pos"
    if float(val) <= -0.25:
        return "neg"
    return "mid"


def _pillar_bar(score: Optional[float]) -> str:
    if score is None or pd.isna(score):
        return '<span class="muted">—</span>'
    v = max(-3.0, min(3.0, float(score)))
    pct = abs(v) / 3.0 * 50.0
    left = 50.0 if v >= 0 else 50.0 - pct
    color = config.PALETTE["green"] if v >= 0.25 else (config.PALETTE["red"] if v <= -0.25 else config.PALETTE["copper"])
    return (
        f'<div class="bar-wrap"><div class="bar-mid"></div>'
        f'<div class="bar-fill" style="left:{left:.1f}%;width:{pct:.1f}%;background:{color};"></div></div>'
    )


def _pillar_primary_reading(pillar: str, details: Dict[str, Dict[str, Any]]) -> str:
    if pillar == "L":
        return f"净流13w {_fmt_num(details.get('L1', {}).get('raw'), 1, True, '%')} · LSI {_fmt_num(details.get('L2', {}).get('raw'), 2, True)}"
    if pillar == "V":
        vix_raw = details.get("V1", {}).get("raw")
        vix_lvl = math.exp(vix_raw) if vix_raw is not None else None
        gex_d = details.get("V7", {})
        gex_part = f" · GEX {_fmt_num(gex_d.get('raw'), 2, False, 'B')}" if gex_d.get("fresh") else ""
        return f"VIX {_fmt_num(vix_lvl, 1)} · VIX/VIX3M {_fmt_num(details.get('V2', {}).get('raw'), 2)} · VRP {_fmt_num(details.get('V5', {}).get('raw'), 1, True)}{gex_part}"
    if pillar == "C":
        return f"HYG/IEF 63d {_fmt_num(details.get('C1', {}).get('raw'), 1, True, '%')} · 20d {_fmt_num(details.get('C2', {}).get('raw'), 1, True, '%')}"
    if pillar == "T":
        return f"SPY/200DMA {_fmt_num(details.get('T1', {}).get('raw'), 1, True, '%')} · 11行业广度 {_fmt_num(details.get('T3', {}).get('raw'), 0, False, '%')} · 四指数均线 {_fmt_num(details.get('T4', {}).get('raw'), 0, False, '%')}"
    if pillar == "M":
        return f"USDJPY 21d {_fmt_num(details.get('M1', {}).get('raw'), 1, True, '%')} · DXY {_fmt_num(details.get('M2', {}).get('raw'), 1, True, '%')} · 10Y {_fmt_num(details.get('M3', {}).get('raw'), 2, True, 'pt')}"
    return "—"


def _render_indicator_rows(specs: List[config.IndicatorSpec], details: Dict[str, Dict[str, Any]]) -> str:
    rows = []
    for s in specs:
        d = details[s.id]
        st_cls = "ok" if d["fresh"] else "warn"
        sign_badge = "正向↑" if s.sign > 0 else "负向↓"
        guide = d.get("guide_cn") or s.guide_cn
        raw_disp = _fmt_num(d["raw"], 2, False, s.unit)
        if s.id == "V1" and d["raw"] is not None:
            raw_disp = f"{math.exp(d['raw']):.1f} (ln={d['raw']:.2f})"
        rows.append(
            f"<tr>"
            f"<td class='mono nowrap'><strong>{_esc(s.id)}</strong><div class='ind-sub'>{sign_badge}</div></td>"
            f"<td><div class='ind-name'>{_esc(s.name_cn)}</div><div class='ind-guide'>{_esc(guide)}</div></td>"
            f"<td class='mono num nowrap'>{raw_disp}</td>"
            f"<td class='mono num nowrap {_score_tone(d['z'])}'><strong>{_fmt_num(d['z'], 2, True)}</strong></td>"
            f"<td class='mono num nowrap'>{s.weight:.2f}</td>"
            f"<td class='mono nowrap'>{_esc(d['last_date'] or '—')}</td>"
            f"<td class='nowrap'><span class='pill {st_cls}'>{_esc(d['status'])}</span></td>"
            f"</tr>"
        )
    return "".join(rows)


def build_snapshot(
    scoring_res: ScoringResult,
    narrative: Dict[str, Any],
    evidence_data: Dict[str, Any],
    bundle: IndicatorBundle,
    *,
    pfso_res: Optional[Any] = None,
    validation_data: Optional[Dict[str, Any]] = None,
    version_meta: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "asof": scoring_res.asof_date,
        "eval_date": scoring_res.eval_date,
        "regime": scoring_res.latest_regime or "数据不足",
        "regime_raw": scoring_res.latest_regime_raw,
        "phase": scoring_res.latest_phase,
        "composite": scoring_res.latest_composite,
        "comp_5d_delta": narrative.get("comp_5d_delta"),
        "comp_20d_min": scoring_res.latest_comp_20d_min,
        "comp_bounce_20d": scoring_res.latest_comp_bounce_20d,
        "confidence": scoring_res.latest_confidence,
        "confidence_ratio": round(scoring_res.latest_conf_ratio, 4),
        "pillars": scoring_res.latest_pillars,
        "ai_score": scoring_res.latest_ai_score,
        "guardrails": scoring_res.latest_guardrails,
        "one_liner": narrative["one_liner"],
        "actions": narrative["actions"],
        "indicators": scoring_res.indicator_details,
        "series_last_dates": bundle.series_last_dates,
        "analog_count": evidence_data.get("analogs", {}).get("summary", {}).get("n", 0),
    }
    if version_meta:
        snap["version_meta"] = version_meta
    if pfso_res is not None:
        snap["pfso"] = {
            "scores": pfso_res.latest_scores,
            "position_dual": getattr(pfso_res, "position_dual", {}),
            "deltas_5d": pfso_res.latest_deltas_5d,
            "joint_state": pfso_res.joint_state,
            "risk_alert": pfso_res.risk_alert,
            "opp_alert": pfso_res.opp_alert,
            "credit_veto_active": pfso_res.credit_veto_active,
            "val_eps_veto_active": getattr(pfso_res, "val_eps_veto_active", False),
            "valuation_summary": getattr(pfso_res, "valuation_summary", {}),
            "risk_budget_calibration": pfso_res.risk_budget_calibration,
            "sub_components": pfso_res.sub_components,
        }
    if validation_data:
        snap["validation_major_events"] = validation_data.get("risk", {}).get("major_events", {})
    return snap


def bottom_rhythm_state(history: pd.DataFrame, eval_date: Optional[str] = None) -> Dict[str, Any]:
    """Classify the current composite-score episode for the brief's bottom-rhythm reading.

    Basis: bottom_test.md causal event study (2026-12-21). Defensive entry
    (composite <= -0.75 after 21 sessions above it) is an early warning, not a
    bottom; the shallower path historically followed a rebound confirmation
    (bounce >= 0.9 off the 20-session low while still <= -0.25). A trigger
    that then falls back to <= -0.75 counts as failed, and a later re-trigger
    in the same episode is a second trigger, to be discounted. An episode
    closes only after 21 consecutive sessions above -0.25, so a brief
    recovery inside a drawdown does not reset the count.
    """
    state: Dict[str, Any] = {
        "stage": "none",
        "entry_date": None,
        "triggers": [],
        "failures": [],
        "current": None,
        "bounce_20d": None,
        "cond_now": False,
    }
    if history is None or "composite" not in history.columns:
        return state
    comp = history["composite"].astype(float).dropna()
    if eval_date:
        comp = comp[comp.index <= pd.Timestamp(eval_date)]
    if comp.empty:
        return state
    bounce = comp - comp.rolling(20, min_periods=5).min()
    vals = comp.to_numpy()
    dates = [d.strftime("%Y-%m-%d") for d in comp.index]

    episode = False
    armed = False
    seen_above_defensive = False
    recovery_streak = 0
    for i, (date, val) in enumerate(zip(dates, vals)):
        if val > -0.25:
            recovery_streak += 1
            if recovery_streak >= 21 and episode:
                episode = False
                state["entry_date"] = None
                state["triggers"] = []
                state["failures"] = []
        else:
            recovery_streak = 0
        if not episode and val <= -0.75 and (i == 0 or bool((vals[max(0, i - 21):i] > -0.75).all())):
            episode = True
            armed = True
            seen_above_defensive = False
            state["entry_date"] = date
            state["triggers"] = []
            state["failures"] = []
        if not episode:
            continue
        cond = bool(bounce.iloc[i] >= 0.9 and val <= -0.25)
        if armed and cond:
            state["triggers"].append({"date": date, "composite": float(val), "bounce": float(bounce.iloc[i])})
            armed = False
            seen_above_defensive = val > -0.75
        elif not armed:
            if val > -0.75:
                seen_above_defensive = True
            elif seen_above_defensive and val <= -0.75:
                state["failures"].append({"date": date, "trough_date": date, "trough": float(val)})
                armed = True

    # Failure trough = worst composite between that trigger and the next
    # trigger (or today), not just up to the day it fell back to defensive.
    for k, fail in enumerate(state["failures"]):
        start = dates.index(state["triggers"][k]["date"])
        end = dates.index(state["triggers"][k + 1]["date"]) if k + 1 < len(state["triggers"]) else len(vals)
        trough_i = start + int(vals[start:end].argmin())
        fail["trough_date"] = dates[trough_i]
        fail["trough"] = float(vals[trough_i])

    state["current"] = float(vals[-1])
    state["bounce_20d"] = float(bounce.iloc[-1]) if pd.notna(bounce.iloc[-1]) else None
    state["cond_now"] = bool(
        state["bounce_20d"] is not None and state["bounce_20d"] >= 0.9 and state["current"] <= -0.25
    )
    if not episode:
        state["stage"] = "none"
    elif len(state["triggers"]) >= 2:
        state["stage"] = "second_trigger" if state["cond_now"] else "second_trigger_passed"
    elif len(state["triggers"]) == 1 and not state["failures"]:
        state["stage"] = "first_trigger" if state["cond_now"] else "first_trigger_passed"
    elif state["failures"]:
        state["stage"] = "trigger_failed"
    else:
        state["stage"] = "defensive_entry"
    return state


def render_bottom_rhythm_lines(scoring_res: ScoringResult) -> List[str]:
    """Brief section: rebound-confirmation / second-trigger reading (bottom_test.md)."""
    st = bottom_rhythm_state(scoring_res.history, scoring_res.eval_date)
    lines = ["", "## 抄底节奏读法（反弹确认 / 二次触发）"]
    cur = _fmt_num(st["current"], 2, True)
    bounce = _fmt_num(st["bounce_20d"], 2, True)
    stage = st["stage"]
    if stage == "none":
        lines.append(
            f"- **当前阶段**：不在防守轮次内（综合分 {cur}，自 20 日低反弹 {bounce}）。"
            "读法待命：第一次进防守（≤-0.75）只是早期预警、预留再跌预算；"
            "反弹确认（自 20 日低反弹 ≥0.9 且仍 ≤-0.25）后才考虑分批；同一轮二次触发打折。"
        )
    elif stage == "defensive_entry":
        lines.append(
            f"- **当前阶段**：本轮 {st['entry_date']} 第一次进防守，尚未出现反弹确认"
            f"（综合分 {cur}，自 20 日低反弹 {bounce}）。历史 24 次第一次进防守后，"
            "再跌至底中位 -4.2%（近 5 年 -5.4%、见底中位 56 个交易日），43% 再跌 ≥5%——"
            "这一段按「预留再跌 5%–10%、再磨几周」设预算，不按已见底设仓位。"
        )
    elif stage in {"first_trigger", "first_trigger_passed"}:
        trig = st["triggers"][0]
        now = "当前仍满足确认条件" if stage == "first_trigger" else "当前确认条件已不满足"
        lines.append(
            f"- **当前阶段**：反弹确认首次触发（{trig['date']}，综合分 {_fmt_num(trig['composite'], 2, True)}、"
            f"反弹 {_fmt_num(trig['bounce'], 2, True)}；{now}，综合分 {cur}、反弹 {bounce}）。"
            "历史 11 次完整触发 63 日内最低中位只比入场低 -1.4%、21 日收益中位 +4.5%，"
            "但 36% 之后仍再跌 ≥5%——适合分批/留子弹的节奏，不适合一次性打满。"
        )
    elif stage == "trigger_failed":
        trig = st["triggers"][0]
        fail = st["failures"][-1]
        lines.append(
            f"- **当前阶段**：本轮反弹确认已触发一次并失败（{trig['date']} 触发，"
            f"随后综合分跌回防守，{fail['trough_date']} 低至 {_fmt_num(fail['trough'], 2, True)}；"
            f"当前综合分 {cur}、反弹 {bounce}，尚未二次确认）。"
            "再等下一次反弹确认，且二次触发要打折，不按第一次触发的赔率读。"
        )
    else:  # second_trigger / second_trigger_passed
        first, last = st["triggers"][0], st["triggers"][-1]
        fail = st["failures"][-1] if st["failures"] else None
        fail_text = (
            f"，随后失败（综合分跌回防守，{fail['trough_date']} 低至 {_fmt_num(fail['trough'], 2, True)}）"
            if fail else ""
        )
        now = "当前满足确认条件" if stage == "second_trigger" else "当前确认条件已不满足"
        lines.append(
            f"- **当前阶段**：同一轮**二次触发，打折读**。本轮 {st['entry_date']} 进防守，"
            f"{first['date']} 第一次反弹确认{fail_text}；{last['date']} 再次触发"
            f"（综合分 {_fmt_num(last['composite'], 2, True)}、反弹 {_fmt_num(last['bounce'], 2, True)}），"
            f"{now}（综合分 {cur}、反弹 {bounce}）。这不是教科书式的第一次反弹触发，"
            "赔率读作「最陡一段大概率已过」，不是「底已确认」；分批节奏不变、单批更克制，"
            "并等信用/广度确认再加码。"
        )
    lines.append(bottom_rhythm_footnote(stage))
    return lines


def bottom_rhythm_footnote(stage: str) -> str:
    """Stage-aware footnote: wording must not contradict the stage above.

    The 0.9 bounce line is a rhythm marker, not a precise trigger; whether
    it has fired this round changes what the footnote may claim.
    """
    base = (
        "- *依据 bottom_test 因果事件研究（t+1 入场）：防守进入 24 次、反弹触发 11 次完整样本，"
        "样本小且带样本内成分，只给赔率与节奏，不构成投资建议。0.9 反弹线在 0.6–1.05 阈值扫描中不特殊，"
    )
    if stage in {"none", "defensive_entry"}:
        tail = "本轮尚未触发反弹确认，只读作反弹了一段、还没确认，不读作精确扳机。*"
    elif stage == "first_trigger":
        tail = "本轮反弹确认已触发，触发只读作节奏切换，不读作底已确认，也不读作精确扳机。*"
    elif stage == "first_trigger_passed":
        tail = "本轮反弹确认已触发、当前条件已不满足，触发只读作节奏切换，不读作底已确认，也不读作精确扳机。*"
    elif stage == "trigger_failed":
        tail = "本轮反弹确认已触发并失败，下一触发按二次触发打折读，不读作精确扳机。*"
    else:  # second_trigger / second_trigger_passed
        tail = "本轮已是二次触发、打折读，触发只读作节奏切换，不读作底已确认，也不读作精确扳机。*"
    return base + tail


def boundary_noise_wording(noise_units: Optional[float]) -> str:
    """Grade the boundary-distance wording by daily-change sd units.

    Presentation only: <0.5 sd is inside boundary noise; >=1 sd must not
    be described as such (2026-12-22 brief: 1.1 sd was mislabelled).
    """
    if noise_units is None or pd.isna(noise_units):
        return "日变动噪声未知，档位不读成精确测量"
    u = float(noise_units)
    if u < 0.5:
        return "档位在边界噪声内，不读成精确测量"
    if u < 1.0:
        return "距线不足一个日变动，日常噪声仍可能跨线，档位不读成精确测量"
    if u < 2.0:
        return "已离开紧贴边界的噪声区，但仍在一至两个日变动内，档位不读成精确测量"
    return "距线超过两个日变动，档位相对稳固，但仍不读成精确测量"


def reading_state(scoring_res: ScoringResult) -> Dict[str, Any]:
    """Presentation-only decomposition (logic_review 2026-12-21).

    Splits the composite into同期压力 (V/T/C, negative forward-return IC)
    vs慢变量背景 (L/M), weight-perturbation band, and distance to the
    nearest regime boundary in daily-change noise units. No parameter,
    weight or threshold is changed; values are renormalized over the
    pillars that actually scored.
    """
    pillars = scoring_res.latest_pillars or {}

    def _wavg(codes, weights=None):
        num = den = 0.0
        for c in codes:
            v = pillars.get(c)
            if v is None or pd.isna(v):
                continue
            w = 1.0 if weights is None else weights.get(c, 0.0)
            num += float(v) * w
            den += w
        return (num / den) if den > 0 else None

    w = config.PILLAR_WEIGHTS
    comp = scoring_res.latest_composite
    thresholds = [t for t, _ in config.REGIME_THRESHOLDS]
    nearest = min(thresholds, key=lambda t: abs(comp - t)) if comp is not None else None
    daily_sd = None
    hist = scoring_res.history
    if hist is not None and "composite" in hist.columns:
        diffs = hist["composite"].astype(float).diff().dropna()
        if len(diffs) >= 20:
            daily_sd = float(diffs.std())
    dist = abs(comp - nearest) if (comp is not None and nearest is not None) else None
    return {
        "pressure": _wavg(["V", "T", "C"], w),
        "slow": _wavg(["L", "M"], w),
        "equal_weight": _wavg(list(config.CORE_PILLARS)),
        "drop_v": _wavg(["L", "C", "T", "M"], w),
        "drop_t": _wavg(["L", "V", "C", "M"], w),
        "nearest_threshold": nearest,
        "distance": dist,
        "daily_sd": daily_sd,
        "noise_units": (dist / daily_sd) if (dist is not None and daily_sd) else None,
    }


def render_reading_lines(scoring_res: ScoringResult) -> List[str]:
    """Brief section:压力温度计读法（拆分/扰动带/噪声距离），只改呈现。"""
    comp = scoring_res.latest_composite
    if comp is None:
        return ["", "## 市场状态读法（压力温度计）",
                "- 综合分数据不足，本节不给拆分读数；档位不读成精确测量。"]
    st = reading_state(scoring_res)
    regime = scoring_res.latest_regime or "数据不足"
    lines = [
        "",
        "## 市场状态读法（压力温度计）",
        f"- **压力温度：{regime}区；路径偏颠与否看这个分数，收益方向不由这个分数预测。**"
        f"综合分 {_fmt_num(comp, 2, True)}，距最近档位线 {_fmt_num(st['nearest_threshold'], 2, True)} "
        f"为 {_fmt_num(st['distance'], 2)}，约 {_fmt_num(st['noise_units'], 1)} 个日变动标准差"
        f"（日变动 sd {_fmt_num(st['daily_sd'], 3)}）——{boundary_noise_wording(st['noise_units'])}。",
        f"- **权重扰动带**：等权 {_fmt_num(st['equal_weight'], 2, True)}、"
        f"去波动柱 {_fmt_num(st['drop_v'], 2, True)}、去趋势柱 {_fmt_num(st['drop_t'], 2, True)}。"
        "同一天换合理权重，标签可在相邻档位之间变；扰动带只呈现不确定性，不改冻结权重。",
        f"- **拆开看**：同期压力分（波动/趋势/信用）{_fmt_num(st['pressure'], 2, True)}，"
        f"慢变量背景分（流动性/宏观）{_fmt_num(st['slow'], 2, True)}。"
        "前者是已发生的压力、样本内对未来收益方向为负；后者是慢变量背景。两者含义不同，不再混读成一个顺风/逆风判断。",
        "- **能说/不能说**：能说当前压力与接下来路径颠簸（样本内综合分与未来波动关系最稳，防守后回撤更深）；"
        "不能说分数低所以未来收益差（样本内防守桶 63 日中位反而好于进攻桶）。低分给的是赔率与路径预算，不是看空结论。",
    ]
    if scoring_res.latest_guardrails:
        raw_rank = config.REGIME_RANK.get(scoring_res.latest_regime_raw or "", 2)
        bound = config.REGIME_RANK.get(regime, 2) < raw_rank
        lines.append(
            "- **护栏状态（只报状态）**：" + "；".join(scoring_res.latest_guardrails)
            + ("。护栏实际绑定并压低档位。" if bound else "。当前档位本就在上限之下，护栏未实际绑定，不写护栏生效。")
        )
    return lines


def render_brief_md(
    scoring_res: ScoringResult,
    narrative: Dict[str, Any],
    bundle: IndicatorBundle,
    sources: Optional[Sources] = None,
    *,
    pfso_res: Optional[Any] = None,
    version_meta: Optional[Dict[str, str]] = None,
) -> str:
    regime = scoring_res.latest_regime or "数据不足"
    comp_s = _fmt_num(scoring_res.latest_composite, 2, True)
    lines = [
        f"# 市场状态 · 客观参考简报（{scoring_res.asof_date}）",
        "",
        f"> **{narrative['one_liner']}**",
    ]
    lines.extend(render_reading_lines(scoring_res))
    lines.extend([
        "",
        "## 行动参考（1周–3个月）",
        f"- **周期相位**：{scoring_res.latest_phase or '—'} — {narrative.get('phase_guidance', '')}",
        f"- **风险预算（环境层，非仓位指令）**：{narrative['actions']['risk_budget']}（状态：{regime}，综合分 {comp_s}）",
        f"- **保护工具参考**：{narrative['actions']['hedge_tool']}",
        f"- **AI/半导体相对强弱**：{narrative['actions']['ai_tilt']} — {narrative['actions']['ai_reason']}",
        "",
        "## 核心判断",
    ])
    for item in narrative["core_judgments"]:
        lines.append(f"- {item['text']}")

    lines.extend(report_v2_sections.render_pfso_brief_lines(pfso_res, version_meta))

    lines.extend(render_bottom_rhythm_lines(scoring_res))

    active_triggers = [t for t in narrative["triggers"] if t["status"] in {"触发", "接近"}]
    lines.append("")
    lines.append("## 触发器关注（接近 / 已触发）")
    if active_triggers:
        for t in active_triggers:
            lines.append(f"- **[{t['status']}] {t['name']}**：当前 {t['current']}（阈值 {t['threshold']}）— {t['implication']}")
    else:
        lines.append("- 当前 6 项触发器均处于安全区间，无迫近阈值项。")

    lines.append("")
    lines.append("## 成分股均线广度")
    cb = sources.constituent_breadth if sources is not None else None
    if cb and cb.indices:
        parts = []
        for code in ("SPX", "NDX", "IXIC", "IWM"):
            info = cb.indices.get(code)
            if info:
                parts.append(f"{code}({info['ma20_pct']}%/{info['ma50_pct']}%/{info['ma100_pct']}%)")
        lines.append(f"- MA20 / MA50 / MA100 站上占比：{' ｜ '.join(parts)}；四指数均值 {cb.avg_ma20}% / {cb.avg_ma50}% / {cb.avg_ma100}%。")
    else:
        lines.append("- 成分股广度数据暂缺。")

    lines.append("")
    lines.append("## 历史证据")
    lines.append(f"- {narrative['evidence_summary']} *{narrative['disclaimer']}*")

    stale = [
        f"{d['id']}({d['name_cn']}:{d['status']},{d['last_date'] or '缺失'})"
        for d in scoring_res.indicator_details.values()
        if d["pillar"] in config.CORE_PILLARS and not d["fresh"]
    ]
    fresh_cnt = sum(1 for d in scoring_res.indicator_details.values() if d["pillar"] in config.CORE_PILLARS and d["fresh"])
    total_cnt = len(config.CORE_INDICATORS)
    stale_text = "、".join(stale) if stale else "无过期或缺失指标"
    lines.append("")
    lines.append("## 数据质量")
    lines.append(
        f"- 置信度 **{scoring_res.latest_confidence}**（权重覆盖 {scoring_res.latest_conf_ratio*100:.0f}%，有效指标 {fresh_cnt}/{total_cnt}，交易日截至 {scoring_res.eval_date}）；排除项：{stale_text}。"
    )
    return "\n".join(lines) + "\n"


_INTERACTIVE_CHART_JS = r"""
(function() {
  const CHARTS = JSON.parse(document.getElementById('charts-data').textContent);
  const RANGE_DAYS = { '3M': 65, '6M': 130, '1Y': 256, '3Y': 760, '5Y': 1265 };
  const NS = 'http://www.w3.org/2000/svg';

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) node.setAttribute(k, String(v));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function fmtVal(v, opts) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    const d = opts.digits !== undefined ? opts.digits : 2;
    const prefix = opts.prefix || '';
    const suffix = opts.suffix || '';
    const absStr = Math.abs(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
    if (opts.signed) {
      return prefix + (v > 0 ? '+' : v < 0 ? '-' : '') + absStr + suffix;
    }
    return prefix + (v < 0 ? '-' : '') + absStr + suffix;
  }

  function niceTicks(minV, maxV, count) {
    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return [0];
    if (minV === maxV) return [minV];
    const span = maxV - minV;
    const rawStep = span / Math.max(2, count);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let step;
    if (norm <= 1.2) step = 1 * mag;
    else if (norm <= 2.5) step = 2 * mag;
    else if (norm <= 5.5) step = 5 * mag;
    else step = 10 * mag;
    const start = Math.ceil(minV / step) * step;
    const ticks = [];
    for (let x = start; x <= maxV + step * 1e-6; x += step) {
      ticks.push(Number(x.toPrecision(10)));
    }
    return ticks;
  }

  function logTicks(minV, maxV) {
    const candidates = [100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,900,1000,1200,1500,2000,3000,4000,5000,6000,7000,8000,9000,10000];
    const picked = candidates.filter(c => c >= minV * 0.99 && c <= maxV * 1.01);
    if (picked.length >= 3 && picked.length <= 7) return picked;
    if (picked.length > 7) {
      const step = Math.ceil(picked.length / 5);
      return picked.filter((_, i) => i % step === 0);
    }
    return niceTicks(minV, maxV, 4).filter(v => v > 0);
  }

  function mountChart(container, spec) {
    let activeRange = spec.default_range || '1Y';
    const hidden = new Set();

    const header = document.createElement('div');
    header.className = 'chart-head';
    const titleWrap = document.createElement('div');
    titleWrap.innerHTML =
      `<div class="chart-title">${spec.title}</div>` +
      (spec.subtitle ? `<div class="chart-sub">${spec.subtitle}</div>` : '');
    header.appendChild(titleWrap);

    const rangeBar = document.createElement('div');
    rangeBar.className = 'range-bar';
    (spec.ranges || ['1Y']).forEach(r => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'range-btn' + (r === activeRange ? ' active' : '');
      btn.textContent = r;
      btn.addEventListener('click', () => {
        activeRange = r;
        rangeBar.querySelectorAll('.range-btn').forEach(b => b.classList.toggle('active', b.textContent === r));
        render();
      });
      rangeBar.appendChild(btn);
    });
    header.appendChild(rangeBar);

    const legendBar = document.createElement('div');
    legendBar.className = 'chart-legend';

    const stage = document.createElement('div');
    stage.className = 'chart-stage';

    const tooltip = document.createElement('div');
    tooltip.className = 'chart-tooltip';
    tooltip.style.display = 'none';
    stage.appendChild(tooltip);

    const caption = document.createElement('p');
    caption.className = 'explain chart-caption';
    caption.textContent = spec.caption || '';

    container.appendChild(header);
    container.appendChild(legendBar);
    container.appendChild(stage);
    container.appendChild(caption);

    function sliceIndices() {
      const total = spec.dates.length;
      const keep = RANGE_DAYS[activeRange] || total;
      const start = Math.max(0, total - keep);
      return [start, total];
    }

    function computeDomain(axisName, axisSpec, start, end) {
      if (!axisSpec) return null;
      let mn = Infinity, mx = -Infinity;
      for (const s of spec.series) {
        if (s.axis !== axisName || hidden.has(s.key)) continue;
        for (let i = start; i < end; i++) {
          const v = s.values[i];
          if (v !== null && v !== undefined) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
        }
      }
      for (const hl of (spec.hlines || [])) {
        if (hl.axis === axisName) {
          if (hl.y < mn) mn = hl.y;
          if (hl.y > mx) mx = hl.y;
        }
      }
      if (axisSpec.min !== undefined && axisSpec.max !== undefined) {
        return {
          min: Number.isFinite(mn) ? Math.min(axisSpec.min, mn - 0.25) : axisSpec.min,
          max: Number.isFinite(mx) ? Math.max(axisSpec.max, mx + 0.25) : axisSpec.max,
          log: !!axisSpec.log,
        };
      }
      if (!Number.isFinite(mn) || !Number.isFinite(mx)) {
        return { min: axisSpec.min_floor ?? 0, max: axisSpec.max_ceil ?? 1, log: false };
      }
      if (axisSpec.log && mn > 0) {
        return { min: mn * 0.94, max: mx * 1.06, log: true };
      }
      const pad = Math.max((mx - mn) * 0.11, Math.abs(mx) * 0.01 || 0.25);
      let lo = mn - pad;
      let hi = mx + pad;
      if (axisSpec.min_floor !== undefined) lo = Math.min(lo, axisSpec.min_floor);
      if (axisSpec.max_ceil !== undefined) hi = Math.max(hi, axisSpec.max_ceil);
      return { min: lo, max: hi, log: false };
    }

    function renderLegend(start, end) {
      legendBar.innerHTML = '';
      spec.series.forEach(s => {
        let lastV = null;
        for (let i = end - 1; i >= start; i--) {
          if (s.values[i] !== null && s.values[i] !== undefined) { lastV = s.values[i]; break; }
        }
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'legend-chip' + (hidden.has(s.key) ? ' is-hidden' : '');
        const lineStyle = s.dash ? `border-top: 2.5px dashed ${s.color};` : `background:${s.color}; height: 2.5px;`;
        chip.innerHTML =
          `<span class="swatch" style="${lineStyle}"></span>` +
          `<span class="lname">${s.name}</span>` +
          `<span class="lval mono">${fmtVal(lastV, s)}</span>`;
        chip.addEventListener('click', () => {
          if (hidden.has(s.key)) hidden.delete(s.key);
          else hidden.add(s.key);
          render();
        });
        legendBar.appendChild(chip);
      });
    }

    function render() {
      const [start, end] = sliceIndices();
      const n = end - start;
      renderLegend(start, end);

      const oldSvg = stage.querySelector('svg');
      if (oldSvg) oldSvg.remove();
      tooltip.style.display = 'none';

      const W = Math.max(640, Math.floor(stage.clientWidth || 1040));
      const H = spec.height || 340;
      const hasRight = !!spec.right_axis;
      const padL = 62;
      const padR = hasRight ? 68 : 22;
      const padT = 16;
      const padB = 34;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'ic-svg', role: 'img', 'aria-label': spec.title }, stage);
      stage.insertBefore(svg, tooltip);

      const domL = computeDomain('left', spec.left_axis, start, end);
      const domR = computeDomain('right', spec.right_axis, start, end);

      function xOf(relIdx) {
        return n <= 1 ? padL : padL + (relIdx / (n - 1)) * plotW;
      }
      function yOf(val, dom) {
        if (!dom || val === null || val === undefined) return null;
        if (dom.log && val > 0 && dom.min > 0) {
          const t = (Math.log(val) - Math.log(dom.min)) / (Math.log(dom.max) - Math.log(dom.min));
          return padT + (1 - t) * plotH;
        }
        const t = (val - dom.min) / (dom.max - dom.min || 1);
        return padT + (1 - t) * plotH;
      }

      // Clip path for plot area
      const clipId = `clip-${spec.id}-${Math.random().toString(36).slice(2, 7)}`;
      const defs = el('defs', null, svg);
      const cp = el('clipPath', { id: clipId }, defs);
      el('rect', { x: padL, y: padT, width: plotW, height: plotH }, cp);

      // Background bands
      const bandG = el('g', { 'clip-path': `url(#${clipId})` }, svg);
      for (const b of (spec.bands || [])) {
        const dom = b.axis === 'right' ? domR : domL;
        if (!dom) continue;
        const v0 = b.y0 === 'min' ? dom.min : (b.y0 === 'max' ? dom.max : b.y0);
        const v1 = b.y1 === 'min' ? dom.min : (b.y1 === 'max' ? dom.max : b.y1);
        const yTop = yOf(Math.max(v0, v1), dom);
        const yBot = yOf(Math.min(v0, v1), dom);
        if (yTop !== null && yBot !== null) {
          el('rect', { x: padL, y: yTop, width: plotW, height: Math.max(0, yBot - yTop), fill: b.color, 'fill-opacity': b.alpha }, bandG);
        }
      }

      // Grid & Left Y-Axis
      const gridG = el('g', null, svg);
      if (domL) {
        const ticksL = domL.log ? logTicks(domL.min, domL.max) : niceTicks(domL.min, domL.max, 5);
        for (const tv of ticksL) {
          const yy = yOf(tv, domL);
          if (yy < padT - 2 || yy > padT + plotH + 2) continue;
          el('line', { x1: padL, y1: yy, x2: padL + plotW, y2: yy, stroke: '#d8d0c2', 'stroke-width': 0.7, 'stroke-dasharray': '3,3' }, gridG);
          const lbl = el('text', { x: padL - 8, y: yy + 3.5, 'text-anchor': 'end', class: 'ax-tick' }, gridG);
          lbl.textContent = fmtVal(tv, spec.left_axis);
        }
        el('line', { x1: padL, y1: padT, x2: padL, y2: padT + plotH, stroke: '#c7bfb0', 'stroke-width': 1 }, gridG);
        const yl = el('text', { x: 14, y: padT + plotH / 2, transform: `rotate(-90 14 ${padT + plotH / 2})`, 'text-anchor': 'middle', class: 'ax-label', fill: spec.left_axis.color || '#173549' }, gridG);
        yl.textContent = spec.left_axis.label || '';
      }

      // Right Y-Axis
      if (domR && spec.right_axis) {
        const ticksR = domR.log ? logTicks(domR.min, domR.max) : niceTicks(domR.min, domR.max, 5);
        for (const tv of ticksR) {
          const yy = yOf(tv, domR);
          if (yy < padT - 2 || yy > padT + plotH + 2) continue;
          const lbl = el('text', { x: padL + plotW + 8, y: yy + 3.5, 'text-anchor': 'start', class: 'ax-tick', fill: spec.right_axis.color || '#5c6b78' }, gridG);
          lbl.textContent = fmtVal(tv, spec.right_axis);
        }
        el('line', { x1: padL + plotW, y1: padT, x2: padL + plotW, y2: padT + plotH, stroke: '#c7bfb0', 'stroke-width': 1 }, gridG);
        const yr = el('text', { x: W - 12, y: padT + plotH / 2, transform: `rotate(90 ${W - 12} ${padT + plotH / 2})`, 'text-anchor': 'middle', class: 'ax-label', fill: spec.right_axis.color || '#14202b' }, gridG);
        yr.textContent = spec.right_axis.label || '';
      }

      // X-Axis ticks (~6 labels)
      el('line', { x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT + plotH, stroke: '#c7bfb0', 'stroke-width': 1 }, gridG);
      const xCount = Math.min(7, Math.max(3, Math.floor(plotW / 130)));
      const xStep = Math.max(1, Math.floor((n - 1) / (xCount - 1)));
      for (let rel = 0; rel < n; rel += xStep) {
        const xx = xOf(rel);
        el('line', { x1: xx, y1: padT, x2: xx, y2: padT + plotH, stroke: '#d8d0c2', 'stroke-width': 0.5, 'stroke-dasharray': '2,4', opacity: 0.65 }, gridG);
        const dtStr = spec.dates[start + rel].slice(0, 7);
        const xl = el('text', { x: xx, y: padT + plotH + 18, 'text-anchor': 'middle', class: 'ax-tick' }, gridG);
        xl.textContent = dtStr;
      }

      // Horizontal reference lines
      const refG = el('g', { 'clip-path': `url(#${clipId})` }, svg);
      for (const hl of (spec.hlines || [])) {
        const dom = hl.axis === 'right' ? domR : domL;
        const yy = yOf(hl.y, dom);
        if (yy === null || yy < padT || yy > padT + plotH) continue;
        el('line', { x1: padL, y1: yy, x2: padL + plotW, y2: yy, stroke: hl.color, 'stroke-width': 1, 'stroke-dasharray': hl.dash || '4,4', opacity: 0.8 }, refG);
        if (hl.label) {
          const lb = el('text', { x: padL + plotW - 6, y: yy - 4, 'text-anchor': 'end', class: 'ref-label', fill: hl.color }, refG);
          lb.textContent = hl.label;
        }
      }

      // Series paths
      const linesG = el('g', { 'clip-path': `url(#${clipId})` }, svg);
      spec.series.forEach(s => {
        if (hidden.has(s.key)) return;
        const dom = s.axis === 'right' ? domR : domL;
        if (!dom) return;

        // Soft area fill if requested (e.g. SPX)
        if (s.area) {
          let segs = [];
          let cur = [];
          for (let i = start; i < end; i++) {
            const v = s.values[i];
            if (v !== null && v !== undefined) {
              cur.push([xOf(i - start), yOf(v, dom)]);
            } else if (cur.length) {
              segs.push(cur); cur = [];
            }
          }
          if (cur.length) segs.push(cur);
          for (const seg of segs) {
            if (seg.length < 2) continue;
            const d = `M ${seg[0][0].toFixed(1)} ${(padT + plotH).toFixed(1)} ` +
              seg.map(p => `L ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ') +
              ` L ${seg[seg.length - 1][0].toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;
            el('path', { d, fill: s.color, 'fill-opacity': 0.055, stroke: 'none' }, linesG);
          }
        }

        // Above-threshold red fill (e.g. VIX/VIX3M > 1.0)
        if (s.above_ref !== undefined) {
          const refY = yOf(s.above_ref, dom);
          let cur = [];
          const flush = () => {
            if (cur.length >= 2) {
              const d = `M ${cur[0][0].toFixed(1)} ${refY.toFixed(1)} ` +
                cur.map(p => `L ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ') +
                ` L ${cur[cur.length - 1][0].toFixed(1)} ${refY.toFixed(1)} Z`;
              el('path', { d, fill: s.color, 'fill-opacity': 0.16, stroke: 'none' }, linesG);
            }
            cur = [];
          };
          for (let i = start; i < end; i++) {
            const v = s.values[i];
            if (v !== null && v !== undefined && v > s.above_ref) {
              cur.push([xOf(i - start), yOf(v, dom)]);
            } else {
              flush();
            }
          }
          flush();
        }

        // Line stroke
        let dParts = [];
        let open = false;
        let lastPt = null;
        for (let i = start; i < end; i++) {
          const v = s.values[i];
          if (v !== null && v !== undefined) {
            const xx = xOf(i - start);
            const yy = yOf(v, dom);
            dParts.push(`${open ? 'L' : 'M'}${xx.toFixed(1)},${yy.toFixed(1)}`);
            open = true;
            lastPt = [xx, yy];
          } else {
            open = false;
          }
        }
        if (dParts.length) {
          el('path', {
            d: dParts.join(' '),
            fill: 'none',
            stroke: s.color,
            'stroke-width': s.width || 1.6,
            'stroke-dasharray': s.dash || null,
            'stroke-linejoin': 'round',
            'stroke-linecap': 'round',
          }, linesG);
          if (s.area && lastPt) {
            el('circle', { cx: lastPt[0], cy: lastPt[1], r: 3.5, fill: s.color }, linesG);
          }
        }
      });

      // Crosshair & active markers
      const hoverG = el('g', { style: 'display:none; pointer-events:none;' }, svg);
      const vLine = el('line', { x1: padL, y1: padT, x2: padL, y2: padT + plotH, stroke: '#173549', 'stroke-width': 1, 'stroke-dasharray': '3,3', opacity: 0.7 }, hoverG);
      const dots = {};
      spec.series.forEach(s => {
        if (hidden.has(s.key)) return;
        dots[s.key] = el('circle', { r: 4, fill: s.color, stroke: '#fcfaf5', 'stroke-width': 1.6, style: 'display:none;' }, hoverG);
      });

      // Transparent pointer overlay
      const overlay = el('rect', { x: padL, y: padT, width: plotW, height: plotH, fill: 'transparent', style: 'cursor:crosshair;' }, svg);

      function showAt(clientX) {
        const rect = svg.getBoundingClientRect();
        const scaleX = W / (rect.width || W);
        const mx = (clientX - rect.left) * scaleX;
        const rel = Math.max(0, Math.min(n - 1, Math.round(((mx - padL) / plotW) * (n - 1))));
        const absIdx = start + rel;
        const xx = xOf(rel);

        hoverG.style.display = '';
        vLine.setAttribute('x1', xx);
        vLine.setAttribute('x2', xx);

        let rowsHtml = '';
        spec.series.forEach(s => {
          if (hidden.has(s.key)) return;
          const v = s.values[absIdx];
          const dot = dots[s.key];
          const dom = s.axis === 'right' ? domR : domL;
          if (v !== null && v !== undefined && dot) {
            const yy = yOf(v, dom);
            dot.setAttribute('cx', xx);
            dot.setAttribute('cy', yy);
            dot.style.display = '';
          } else if (dot) {
            dot.style.display = 'none';
          }
          rowsHtml +=
            `<div class="tt-row">` +
            `<span class="tt-dot" style="background:${s.color};"></span>` +
            `<span class="tt-name">${s.name}</span>` +
            `<span class="tt-val mono">${fmtVal(v, s)}</span>` +
            `</div>`;
        });

        const regTag = spec.regime_by_idx && spec.regime_by_idx[absIdx]
          ? `<span class="tt-reg">${spec.regime_by_idx[absIdx]}</span>` : '';
        tooltip.innerHTML = `<div class="tt-date mono">${spec.dates[absIdx]}${regTag}</div>${rowsHtml}`;
        tooltip.style.display = 'block';

        // Position tooltip smartly inside stage
        const stageRect = stage.getBoundingClientRect();
        const xPx = (xx / W) * stageRect.width;
        const ttW = tooltip.offsetWidth || 210;
        const placeLeft = xPx > stageRect.width * 0.62;
        tooltip.style.left = Math.max(8, Math.min(stageRect.width - ttW - 8, placeLeft ? xPx - ttW - 14 : xPx + 14)) + 'px';
        tooltip.style.top = '12px';
      }

      overlay.addEventListener('pointermove', e => showAt(e.clientX));
      overlay.addEventListener('pointerdown', e => showAt(e.clientX));
      overlay.addEventListener('pointerleave', () => {
        hoverG.style.display = 'none';
        tooltip.style.display = 'none';
      });
    }

    render();
    let resizeTimer = null;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(render, 120);
    });
  }

  document.querySelectorAll('.chart-card[data-chart-id]').forEach(elNode => {
    const id = elNode.getAttribute('data-chart-id');
    if (CHARTS[id]) mountChart(elNode, CHARTS[id]);
  });
})();
"""


def render_html(
    scoring_res: ScoringResult,
    narrative: Dict[str, Any],
    evidence_data: Dict[str, Any],
    charts: Dict[str, Dict[str, Any]],
    bundle: IndicatorBundle,
    sources: Sources,
    market_warnings: List[str],
    *,
    pfso_res: Optional[Any] = None,
    validation_data: Optional[Dict[str, Any]] = None,
    evaluated_ledger: Optional[List[Dict[str, Any]]] = None,
    version_meta: Optional[Dict[str, str]] = None,
) -> str:
    regime = scoring_res.latest_regime or "数据不足"
    tone = _regime_tone(regime)
    eval_ts = pd.Timestamp(scoring_res.eval_date)
    hist = scoring_res.history
    eval_loc = hist.index.get_loc(eval_ts)
    prev_loc = eval_loc - 5

    # Guardrail banner
    guardrail_html = ""
    if scoring_res.latest_guardrails:
        items = "".join(f"<li>{_esc(g)}</li>" for g in scoring_res.latest_guardrails)
        _raw_rank = config.REGIME_RANK.get(scoring_res.latest_regime_raw or "", 2)
        _bound = config.REGIME_RANK.get(regime, 2) < _raw_rank
        _g_title = "护栏实际绑定" if _bound else "护栏状态（未实际绑定）"
        _g_note = ("护栏已压低档位；仅向下收紧，不向上抬升。" if _bound
                   else "当前档位本就在上限之下，护栏未实际绑定，不读作护栏生效。")
        guardrail_html = (
            f'<div class="guardrail-box"><strong>{_g_title}</strong><ul>{items}</ul>'
            f'<div class="guardrail-note">{_g_note}</div></div>'
        )

    # Phase badge & note
    phase = scoring_res.latest_phase
    phase_cls = "ok" if phase in {"顺风扩张", "低位修复"} else ("neg" if phase in {"低位恶化", "高位转弱"} else "mid")
    phase_badge_html = f'<span class="phase-pill {phase_cls}">{_esc(phase)}</span>' if phase else ""
    phase_box_html = (
        f'<div class="phase-box"><strong>周期相位 · {_esc(phase)}</strong>：{_esc(narrative.get("phase_guidance", ""))}</div>'
        if phase and narrative.get("phase_guidance")
        else ""
    )

    # Phase evidence table
    phase_rows_html = []
    for pr in evidence_data.get("phases", []):
        is_cur_ph = pr["phase"] == phase
        spy_p = pr["assets"].get("SPY", {})
        smh_p = pr["assets"].get("SMH", {})
        phase_rows_html.append(
            f"<tr class='{'highlight-row' if is_cur_ph else ''}'>"
            f"<td class='nowrap'><strong>{_esc(pr['phase'])}</strong>{' <span class=\"pill ok\">当前</span>' if is_cur_ph else ''}</td>"
            f"<td class='mono num nowrap'>{pr['n_days']}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(spy_p.get('fwd_21d', {}).get('median'))} <span class='muted'>({_fmt_pct(spy_p.get('fwd_21d', {}).get('win_rate'), 0, False)})</span></td>"
            f"<td class='mono num nowrap'>{_fmt_pct(spy_p.get('fwd_63d', {}).get('median'))} <span class='muted'>({_fmt_pct(spy_p.get('fwd_63d', {}).get('win_rate'), 0, False)})</span></td>"
            f"<td class='mono num nowrap'>{_fmt_pct(spy_p.get('mdd63_mean'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(smh_p.get('fwd_21d', {}).get('median'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(smh_p.get('fwd_63d', {}).get('median'))}</td>"
            f"</tr>"
        )

    # Core judgments
    judgments_html = "".join(
        f'<li><span class="tag {_score_tone(scoring_res.latest_pillars.get(j["pillar"]))}">{_esc(j["pillar_name"])} {_esc(j["score"])}</span><span>{_esc(j["text"].split("：", 1)[-1])}</span></li>'
        for j in narrative["core_judgments"]
    )

    # AI leadership collapsible indicator table (S1-S4)
    ai_rows_html = _render_indicator_rows(config.AI_INDICATORS, scoring_res.indicator_details)
    ai_fresh_n = sum(1 for s in config.AI_INDICATORS if scoring_res.indicator_details[s.id]["fresh"])
    ai_details_html = (
        f"<details class='ind-details' style='margin-top:12px;'>"
        f"<summary><span>展开 AI / 半导体领导力细分指标（S1–S4，有效 {ai_fresh_n}/{len(config.AI_INDICATORS)}）</span>"
        f"<span class='mono {_score_tone(scoring_res.latest_ai_score)}'>{_fmt_num(scoring_res.latest_ai_score, 2, True)}</span></summary>"
        f"<div class='table-scroll'><table class='sub-table'><thead><tr>"
        f"<th>ID / 方向</th><th>指标与读法说明</th><th class='num'>原始读数</th><th class='num'>滚动 z 分</th>"
        f"<th class='num'>权重</th><th>最后观测日</th><th>状态</th></tr></thead>"
        f"<tbody>{ai_rows_html}</tbody></table></div></details>"
    )

    # Five pillars clean summary table + separate accordion details below
    pillar_rows_html = []
    pillar_accordions_html = []
    for p in config.CORE_PILLARS:
        ps = scoring_res.latest_pillars.get(p)
        p_prev = (
            float(hist[f"pillar_{p}"].iloc[prev_loc])
            if prev_loc >= 0 and pd.notna(hist[f"pillar_{p}"].iloc[prev_loc])
            else None
        )
        p_delta = (ps - p_prev) if (ps is not None and p_prev is not None) else None
        p_specs = [s for s in config.CORE_INDICATORS if s.pillar == p]
        fresh_n = sum(1 for s in p_specs if scoring_res.indicator_details[s.id]["fresh"])
        reading = _pillar_primary_reading(p, scoring_res.indicator_details)

        pillar_rows_html.append(
            f"<tr>"
            f"<td class='nowrap'><strong>{_esc(config.PILLAR_NAMES[p])}</strong> <span class='muted mono'>({int(config.PILLAR_WEIGHTS[p]*100)}%)</span></td>"
            f"<td class='mono num nowrap {_score_tone(ps)}'><strong>{_fmt_num(ps, 2, True)}</strong></td>"
            f"<td class='bar-cell'>{_pillar_bar(ps)}</td>"
            f"<td class='mono num nowrap {_score_tone(p_delta)}'>{_fmt_num(p_delta, 2, True)}</td>"
            f"<td class='mono small'>{_esc(reading)}</td>"
            f"<td class='mono num nowrap'>{fresh_n}/{len(p_specs)}</td>"
            f"</tr>"
        )

        sub_rows_html = _render_indicator_rows(p_specs, scoring_res.indicator_details)
        pillar_accordions_html.append(
            f"<details class='ind-details'>"
            f"<summary><span>{_esc(config.PILLAR_NAMES[p])}（{len(p_specs)} 项细分指标，有效 {fresh_n}/{len(p_specs)} · 点击查看每项含义与读法）</span>"
            f"<span class='mono {_score_tone(ps)}'>{_fmt_num(ps, 2, True)}</span></summary>"
            f"<div class='table-scroll'><table class='sub-table'><thead><tr>"
            f"<th>ID / 方向</th><th>指标与读法说明</th><th class='num'>原始读数</th><th class='num'>滚动 z 分</th>"
            f"<th class='num'>权重</th><th>最后观测日</th><th>状态</th></tr></thead>"
            f"<tbody>{sub_rows_html}</tbody></table></div></details>"
        )

    # Key changes & counter evidence
    imp_html = "".join(f"<li>{_esc(x)}</li>" for x in narrative["key_changes"]["improving"]) or "<li class='muted'>本周无显著正向改善项</li>"
    det_html = "".join(f"<li>{_esc(x)}</li>" for x in narrative["key_changes"]["deteriorating"]) or "<li class='muted'>本周无显著负向走弱项</li>"
    cnt_html = "".join(f"<li>{_esc(x)}</li>" for x in narrative["counter_evidence"])

    # Bucket table
    bucket_rows_html = []
    cur_raw_regime = scoring_res.latest_regime_raw
    for b in evidence_data.get("buckets", []):
        is_cur = b["bucket"] == cur_raw_regime
        is_bench = b["bucket"] == "全样本基准"
        row_cls = "highlight-row" if is_cur else ("bench-row" if is_bench else "")
        spy = b["assets"].get("SPY", {})
        qqq = b["assets"].get("QQQ", {})
        smh = b["assets"].get("SMH", {})
        bucket_rows_html.append(
            f"<tr class='{row_cls}'>"
            f"<td class='nowrap'><strong>{_esc(b['bucket'])}</strong>{' <span class=\"pill ok\">当前</span>' if is_cur else ''}</td>"
            f"<td class='mono num nowrap'>{b['n_days']}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(spy.get('fwd_5d', {}).get('median'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(spy.get('fwd_21d', {}).get('median'))} <span class='muted'>({_fmt_pct(spy.get('fwd_21d', {}).get('win_rate'), 0, False)})</span></td>"
            f"<td class='mono num nowrap'>{_fmt_pct(spy.get('fwd_63d', {}).get('median'))} <span class='muted'>({_fmt_pct(spy.get('fwd_63d', {}).get('win_rate'), 0, False)})</span></td>"
            f"<td class='mono num nowrap'>{_fmt_pct(spy.get('mdd63_mean'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(qqq.get('fwd_63d', {}).get('median'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(smh.get('fwd_63d', {}).get('median'))} <span class='muted'>({_fmt_pct(smh.get('fwd_63d', {}).get('win_rate'), 0, False)})</span></td>"
            f"</tr>"
        )

    # Analogs table
    analogs_list = evidence_data.get("analogs", {}).get("analogs", [])
    analog_rows_html = []
    for a in analogs_list:
        analog_rows_html.append(
            f"<tr>"
            f"<td class='mono nowrap'>{_esc(a['date'])}</td>"
            f"<td class='mono num nowrap'>{a['distance']:.2f}</td>"
            f"<td class='nowrap'>{_esc(a['regime_raw'] or '—')}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(a['spy_fwd21'])}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(a['spy_fwd63'])}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(a['spy_mdd63'])}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(a['smh_fwd21'])}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(a['smh_fwd63'])}</td>"
            f"</tr>"
        )
    analog_sum = evidence_data.get("analogs", {}).get("summary", {})
    if analog_sum and analog_sum.get("n", 0) > 0:
        analog_rows_html.append(
            f"<tr class='bench-row'>"
            f"<td class='nowrap'><strong>中位数（胜率）</strong></td><td class='mono num nowrap'>N={analog_sum['n']}</td><td>—</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(analog_sum['spy_fwd21'].get('median'))} ({_fmt_pct(analog_sum['spy_fwd21'].get('win_rate'), 0, False)})</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(analog_sum['spy_fwd63'].get('median'))} ({_fmt_pct(analog_sum['spy_fwd63'].get('win_rate'), 0, False)})</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(analog_sum.get('spy_mdd63_median'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(analog_sum['smh_fwd21'].get('median'))} ({_fmt_pct(analog_sum['smh_fwd21'].get('win_rate'), 0, False)})</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(analog_sum['smh_fwd63'].get('median'))} ({_fmt_pct(analog_sum['smh_fwd63'].get('win_rate'), 0, False)})</td>"
            f"</tr>"
        )

    # IC table
    ic_rows_html = []
    for row in evidence_data.get("ic", []):
        ic_rows_html.append(
            f"<tr>"
            f"<td class='nowrap'><strong>{_esc(row['name_cn'])}</strong></td>"
            f"<td class='mono num nowrap'>{_fmt_num(row['full_ic'], 3, True)}</td>"
            f"<td class='mono num nowrap'>{_fmt_num(row['full_p'], 3)}</td>"
            f"<td class='mono num nowrap'>{row['full_n']}</td>"
            f"<td class='mono num nowrap'>{_fmt_num(row['recent_ic'], 3, True)}</td>"
            f"<td class='mono num nowrap'>{_fmt_num(row['recent_p'], 3)}</td>"
            f"<td class='mono num nowrap'>{row['recent_n']}</td>"
            f"</tr>"
        )

    # Trigger table
    trigger_rows_html = []
    for t in narrative["triggers"]:
        cls = "neg" if t["status"] == "触发" else ("mid" if t["status"] == "接近" else "ok")
        trigger_rows_html.append(
            f"<tr>"
            f"<td class='nowrap'><strong>{_esc(t['name'])}</strong></td>"
            f"<td class='mono nowrap'>{_esc(t['current'])}</td>"
            f"<td class='mono nowrap'>{_esc(t['threshold'])}</td>"
            f"<td class='nowrap'><span class='pill {cls}'>{_esc(t['status'])}</span></td>"
            f"<td>{_esc(t['implication'])}</td>"
            f"</tr>"
        )

    # Appendix: Data freshness table
    ref_ts = max(pd.Timestamp(scoring_res.asof_date), eval_ts)
    fresh_rows_html = []
    for key, last_dt in bundle.series_last_dates.items():
        if last_dt:
            age = int((ref_ts - pd.Timestamp(last_dt)).days)
            st = "正常" if age <= 12 else "已过期"
            cls = "ok" if age <= 12 else "warn"
            age_s = f"{age} 天"
        else:
            st, cls, age_s = "缺失", "warn", "—"
        fresh_rows_html.append(
            f"<tr><td class='mono nowrap'>{_esc(key)}</td><td class='mono nowrap'>{_esc(last_dt or '—')}</td>"
            f"<td class='mono num nowrap'>{age_s}</td><td class='nowrap'><span class='pill {cls}'>{st}</span></td></tr>"
        )

    # Constituent breadth matrix (SPX / NDX / IXIC / IWM x MA20 / MA50 / MA100)
    def _breadth_cell(pct: Optional[float], above: Optional[int], valid: Optional[int]) -> str:
        if pct is None:
            return "<td class='mono num muted'>—</td>"
        cls = "pos" if pct >= 65.0 else ("neg" if pct <= 35.0 else "mid")
        color = config.PALETTE["green"] if pct >= 65.0 else (config.PALETTE["red"] if pct <= 35.0 else config.PALETTE["copper"])
        cnt = f" <span class='muted small'>({above}/{valid})</span>" if (above is not None and valid is not None) else ""
        return (
            f"<td class='mono num nowrap'>"
            f"<span class='{cls}'><strong>{pct:.1f}%</strong></span>{cnt}"
            f"<div class='br-bar'><div class='br-fill' style='width:{min(100.0, max(0.0, pct)):.1f}%;background:{color};'></div></div>"
            f"</td>"
        )

    breadth_rows_html = []
    cb = sources.constituent_breadth
    if cb and cb.indices:
        for code in ("SPX", "NDX", "IXIC", "IWM"):
            info = cb.indices.get(code)
            if not info:
                continue
            breadth_rows_html.append(
                f"<tr>"
                f"<td class='nowrap'><strong>{_esc(code)}</strong> <span class='muted small'>{_esc(info.get('name_cn', ''))}</span></td>"
                f"<td class='mono num nowrap'>{info.get('total', 0):,}</td>"
                f"{_breadth_cell(info.get('ma20_pct'), info.get('ma20_above'), info.get('ma20_valid'))}"
                f"{_breadth_cell(info.get('ma50_pct'), info.get('ma50_above'), info.get('ma50_valid'))}"
                f"{_breadth_cell(info.get('ma100_pct'), info.get('ma100_above'), info.get('ma100_valid'))}"
                f"</tr>"
            )
        breadth_rows_html.append(
            f"<tr class='bench-row'>"
            f"<td class='nowrap'><strong>四指数等权均值</strong></td>"
            f"<td class='mono num nowrap'>—</td>"
            f"{_breadth_cell(cb.avg_ma20, None, None)}"
            f"{_breadth_cell(cb.avg_ma50, None, None)}"
            f"{_breadth_cell(cb.avg_ma100, None, None)}"
            f"</tr>"
        )
    breadth_section_html = (
        f"<h3>成分股均线广度矩阵</h3>"
        f"<div class='table-scroll'><table><thead><tr>"
        f"<th>指数</th><th class='num'>成分股数</th><th class='num'>站上 MA20</th><th class='num'>站上 MA50</th><th class='num'>站上 MA100</th>"
        f"</tr></thead><tbody>{''.join(breadth_rows_html)}</tbody></table></div>"
        f"<p class='explain'>直接统计四大指数全部成分股位于 20/50/100 日均线上方的真实占比（&gt;65% 偏健康扩散，35%–65% 分化修复，&lt;35% 广度极弱/超卖），避免权重股单边下跌制造的假广度。</p>"
        if breadth_rows_html
        else ""
    )

    # Appendix: Module runs
    if sources.module_runs:
        mod_rows_html = "".join(
            f"<tr><td class='mono nowrap'>{_esc(m['name'])}</td>"
            f"<td class='mono num nowrap'>{m['exit_code']}</td>"
            f"<td class='mono num nowrap'>{m['seconds']:.1f}s</td>"
            f"<td class='mono small'>{_esc(m.get('log_path', '—'))}</td></tr>"
            for m in sources.module_runs
        )
    else:
        mod_rows_html = "<tr><td colspan='4' class='muted'>本次运行跳过上游模块刷新（--skip-modules），沿用最新本地缓存产物。</td></tr>"

    # Appendix: Whale events
    if sources.whale_trades:
        whale_rows_html = "".join(
            f"<tr>"
            f"<td class='nowrap'>{_esc(w.get('politician_name'))}</td>"
            f"<td class='mono nowrap'>{_esc(w.get('ticker') or '—')}</td>"
            f"<td class='nowrap'>{_esc(w.get('transaction_type'))}</td>"
            f"<td class='mono nowrap'>{_esc(w.get('amount_range_text') or '—')}</td>"
            f"<td class='mono nowrap'>{_esc(str(w.get('trade_date') or '')[:10])}</td>"
            f"<td class='mono nowrap'>{_esc(str(w.get('published_date') or '')[:10])}</td>"
            f"<td class='mono num nowrap'>{_fmt_num(w.get('whale_score'), 1)}</td>"
            f"</tr>"
            for w in sources.whale_trades
        )
    else:
        whale_rows_html = "<tr><td colspan='7' class='muted'>近 30 天内无新披露的国会议员交易记录。</td></tr>"

    all_warnings = list(sources.warnings) + list(market_warnings)
    warn_html = (
        "<p class='muted small'><strong>运行提示：</strong>" + "；".join(_esc(w) for w in all_warnings) + "</p>"
        if all_warnings
        else ""
    )

    # Safe inline JSON for interactive charts (escape </script> if any)
    charts_json = json.dumps(charts, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    extra_css = report_v2_sections.ExtraCss()
    pfso_section_html = report_v2_sections.render_pfso_section_html(pfso_res, version_meta)
    pfso_chart_div = '<div class="chart-card" data-chart-id="pfso_cycle"></div>' if "pfso_cycle" in charts else ""
    val_chart_div = '<div class="chart-card" data-chart-id="valuation_erp"></div>' if "valuation_erp" in charts else ""
    val_subsections_html = report_v2_sections.render_validation_subsections_html(validation_data)
    ledger_section_html = report_v2_sections.render_ledger_section_html(evaluated_ledger, version_meta)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>市场状态 · 客观参考 | {_esc(scoring_res.asof_date)}</title>
<style>
  :root {{
    --paper: {config.PALETTE["paper"]};
    --card: #fcfaf5;
    --ink: {config.PALETTE["ink"]};
    --muted: {config.PALETTE["muted"]};
    --navy: {config.PALETTE["navy"]};
    --copper: {config.PALETTE["copper"]};
    --teal: {config.PALETTE["teal"]};
    --green: {config.PALETTE["green"]};
    --red: {config.PALETTE["red"]};
    --line: rgba(20, 32, 43, 0.13);
    --line-soft: rgba(20, 32, 43, 0.07);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    font-size: 15px;
    line-height: 1.76;
    -webkit-font-smoothing: antialiased;
  }}
  h1, h2, h3 {{
    font-family: "Songti SC", "STSong", Georgia, serif;
    color: var(--navy);
    font-weight: 700;
    letter-spacing: 0.015em;
  }}
  .mono {{
    font-family: "SF Mono", "IBM Plex Mono", ui-monospace, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }}
  .num {{ text-align: right; }}
  .nowrap {{ white-space: nowrap; }}
  .small {{ font-size: 13px; }}
  .muted {{ color: var(--muted); }}
  .pos {{ color: var(--green); }}
  .neg {{ color: var(--red); }}
  .mid {{ color: var(--copper); }}

  /* Explanatory micro-captions */
  .explain {{
    margin: 10px 0 0;
    font-size: 12.6px;
    line-height: 1.65;
    color: var(--muted);
    padding: 8px 12px;
    background: rgba(23, 53, 73, 0.032);
    border-left: 2.5px solid rgba(23, 53, 73, 0.22);
    border-radius: 0 4px 4px 0;
  }}
  .explain strong {{ color: var(--navy); font-weight: 600; }}
  .ind-name {{ font-weight: 600; color: var(--ink); }}
  .ind-guide {{ font-size: 12.2px; color: var(--muted); line-height: 1.55; margin-top: 2px; }}
  .ind-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}

  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 44px 36px 84px; }}
  header.mast {{
    border-bottom: 2px solid var(--navy);
    padding-bottom: 28px;
    margin-bottom: 36px;
  }}
  .kicker {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 12px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .hero-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 28px;
    margin: 20px 0 18px;
  }}
  .regime-badge {{
    font-family: "Songti SC", Georgia, serif;
    font-size: 42px;
    line-height: 1.05;
    padding: 8px 22px;
    border-radius: 6px;
    border: 1.5px solid currentColor;
  }}
  .regime-badge.pos {{ color: var(--green); background: rgba(26,122,74,0.08); }}
  .regime-badge.neg {{ color: var(--red); background: rgba(180,40,47,0.08); }}
  .regime-badge.mid {{ color: var(--copper); background: rgba(181,109,57,0.09); }}
  .hero-stats {{ display: flex; gap: 32px; flex-wrap: wrap; font-size: 14px; }}
  .hero-stat-item {{ display: flex; flex-direction: column; gap: 2px; }}
  .hero-stat-item .k {{ font-size: 11.5px; color: var(--muted); letter-spacing: 0.06em; }}
  .hero-stat-item strong {{ font-size: 23px; color: var(--navy); line-height: 1.2; }}
  .hero-stat-item .hint {{ font-size: 11.5px; color: var(--muted); }}
  .one-liner {{
    font-size: 17px;
    line-height: 1.72;
    color: var(--ink);
    margin: 18px 0 24px;
    padding: 4px 0 4px 18px;
    border-left: 3.5px solid var(--navy);
  }}
  .card-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 16px; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 20px 22px;
  }}
  .card .label {{ font-size: 11.5px; letter-spacing: 0.08em; color: var(--muted); text-transform: uppercase; }}
  .card .val {{ font-size: 22px; font-weight: 700; color: var(--navy); margin: 8px 0 6px; line-height: 1.3; }}
  .card .card-guide {{ font-size: 12.2px; color: var(--muted); margin-top: 8px; padding-top: 8px; border-top: 1px dashed var(--line); line-height: 1.55; }}
  .phase-pill {{
    display: inline-block;
    font-size: 14px;
    font-weight: 600;
    padding: 5px 13px;
    border-radius: 999px;
    border: 1px solid currentColor;
    white-space: nowrap;
  }}
  .phase-pill.ok {{ color: var(--teal); background: rgba(29,122,116,0.10); }}
  .phase-pill.neg {{ color: var(--red); background: rgba(180,40,47,0.09); }}
  .phase-pill.mid {{ color: var(--copper); background: rgba(181,109,57,0.10); }}
  .phase-box {{
    margin-top: 14px;
    padding: 13px 18px;
    border-radius: 6px;
    border: 1px solid rgba(29,122,116,0.30);
    background: rgba(29,122,116,0.06);
    color: var(--ink);
    font-size: 14px;
    line-height: 1.65;
  }}
  .phase-box strong {{ color: var(--navy); }}
  .guardrail-box {{
    margin-top: 20px;
    padding: 14px 20px;
    border-radius: 6px;
    border: 1px solid rgba(180,40,47,0.35);
    background: rgba(180,40,47,0.06);
    color: var(--red);
    font-size: 14px;
  }}
  .guardrail-box ul {{ margin: 6px 0 0; padding-left: 20px; }}
  .guardrail-note {{ font-size: 12.2px; color: var(--muted); margin-top: 8px; }}

  section {{ margin-top: 46px; padding-top: 28px; border-top: 1px solid var(--line); }}
  section h2 {{ margin: 0 0 18px; font-size: 23px; }}
  section h3 {{ margin: 28px 0 12px; font-size: 16px; color: var(--navy); }}
  ul.judgments {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 12px; }}
  ul.judgments li {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 14px 18px;
    display: flex;
    align-items: baseline;
    gap: 12px;
  }}
  ul.clean {{ margin: 0; padding-left: 20px; }}
  ul.clean li {{ margin: 10px 0; }}
  .tag {{
    display: inline-block;
    flex-shrink: 0;
    font-size: 12px;
    font-weight: 600;
    padding: 2px 9px;
    border: 1px solid currentColor;
    border-radius: 4px;
    white-space: nowrap;
  }}
  .pill {{
    display: inline-block;
    font-size: 11.5px;
    padding: 2px 9px;
    border-radius: 999px;
    font-weight: 600;
    white-space: nowrap;
  }}
  .pill.ok {{ background: rgba(26,122,74,0.12); color: var(--green); }}
  .pill.warn, .pill.mid {{ background: rgba(181,109,57,0.15); color: var(--copper); }}
  .pill.neg {{ background: rgba(180,40,47,0.14); color: var(--red); }}

  .table-scroll {{
    width: 100%;
    overflow-x: auto;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 6px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.8px; }}
  th, td {{ padding: 11px 14px; border-bottom: 1px solid var(--line-soft); text-align: left; vertical-align: middle; }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tbody tr:nth-child(even) {{ background: rgba(20,32,43,0.018); }}
  th {{
    font-size: 12px;
    color: var(--muted);
    font-weight: 600;
    background: rgba(23,53,73,0.035);
    border-bottom: 1.5px solid var(--navy);
    white-space: nowrap;
  }}
  tr.highlight-row {{ background: rgba(29,122,116,0.12) !important; }}
  tr.bench-row {{ background: rgba(23,53,73,0.06) !important; font-weight: 600; }}

  .bar-cell {{ width: 128px; }}
  .bar-wrap {{ position: relative; height: 7px; width: 104px; background: rgba(20,32,43,0.09); border-radius: 3px; }}
  .bar-mid {{ position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: var(--muted); }}
  .bar-fill {{ position: absolute; top: 0; bottom: 0; border-radius: 3px; }}
  .br-bar {{ height: 4px; width: 100%; min-width: 72px; background: rgba(20,32,43,0.08); border-radius: 2px; margin-top: 4px; overflow: hidden; }}
  .br-fill {{ height: 100%; border-radius: 2px; }}

  .accordion-group {{ margin-top: 16px; display: flex; flex-direction: column; gap: 8px; }}
  details.ind-details {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 6px;
    overflow: hidden;
  }}
  details.ind-details summary {{
    cursor: pointer;
    padding: 11px 16px;
    font-size: 13.5px;
    font-weight: 600;
    color: var(--navy);
    display: flex;
    justify-content: space-between;
    align-items: center;
    user-select: none;
  }}
  details.ind-details summary:hover {{ background: rgba(23,53,73,0.03); }}
  details.ind-details .table-scroll {{ border: none; border-top: 1px solid var(--line); border-radius: 0; }}
  table.sub-table {{ font-size: 13.2px; }}
  table.sub-table th, table.sub-table td {{ padding: 9px 12px; vertical-align: top; }}

  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .panel h3 {{ margin-top: 0; }}

  /* Interactive chart cards */
  .chart-card {{
    margin: 22px 0 30px;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 20px 22px 18px;
  }}
  .chart-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  .chart-title {{
    font-family: "Songti SC", Georgia, serif;
    font-size: 17px;
    font-weight: 700;
    color: var(--navy);
    line-height: 1.3;
  }}
  .chart-sub {{ font-size: 12.4px; color: var(--muted); margin-top: 3px; }}
  .range-bar {{ display: flex; gap: 4px; flex-shrink: 0; }}
  .range-btn {{
    border: 1px solid var(--line);
    background: var(--paper);
    color: var(--muted);
    font-family: "SF Mono", monospace;
    font-size: 11.5px;
    padding: 3px 9px;
    border-radius: 4px;
    cursor: pointer;
  }}
  .range-btn:hover {{ color: var(--navy); border-color: var(--navy); }}
  .range-btn.active {{ background: var(--navy); color: #fcfaf5; border-color: var(--navy); }}
  .chart-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    margin-bottom: 10px;
    padding-bottom: 10px;
    border-bottom: 1px dashed var(--line);
  }}
  .legend-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px 6px;
    cursor: pointer;
    font-size: 12.4px;
    color: var(--ink);
  }}
  .legend-chip:hover {{ background: rgba(23,53,73,0.05); border-color: var(--line); }}
  .legend-chip.is-hidden {{ opacity: 0.36; text-decoration: line-through; }}
  .legend-chip .swatch {{ display: inline-block; width: 16px; flex-shrink: 0; }}
  .legend-chip .lval {{ font-weight: 600; color: var(--navy); }}
  .chart-stage {{ position: relative; width: 100%; background: var(--paper); border-radius: 4px; border: 1px solid var(--line-soft); }}
  .ic-svg {{ display: block; width: 100%; height: auto; user-select: none; touch-action: none; }}
  .ax-tick {{ font-family: "SF Mono", "IBM Plex Mono", monospace; font-size: 10.5px; fill: #5c6b78; }}
  .ax-label {{ font-size: 11px; font-weight: 600; }}
  .ref-label {{ font-family: "SF Mono", monospace; font-size: 10px; font-weight: 600; paint-order: stroke; stroke: #f6f1e7; stroke-width: 3.5px; stroke-linejoin: round; }}
  .chart-tooltip {{
    position: absolute;
    z-index: 20;
    pointer-events: none;
    background: rgba(252, 250, 245, 0.96);
    border: 1px solid rgba(23, 53, 73, 0.25);
    border-radius: 6px;
    box-shadow: 0 8px 24px rgba(20, 32, 43, 0.14);
    padding: 9px 12px;
    min-width: 196px;
    font-size: 12.2px;
  }}
  .tt-date {{
    font-weight: 700;
    color: var(--navy);
    padding-bottom: 5px;
    margin-bottom: 5px;
    border-bottom: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .tt-reg {{
    font-family: -apple-system, "PingFang SC", sans-serif;
    font-size: 11px;
    padding: 1px 6px;
    border-radius: 3px;
    background: rgba(23,53,73,0.10);
    color: var(--navy);
  }}
  .tt-row {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 3px 0; }}
  .tt-dot {{ width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }}
  .tt-name {{ color: var(--muted); flex: 1; white-space: nowrap; }}
  .tt-val {{ font-weight: 600; color: var(--ink); white-space: nowrap; }}
  .chart-caption {{ margin-top: 12px; }}
  .disclaimer {{ margin-top: 14px; font-size: 13px; color: var(--muted); font-style: italic; }}

  @media (max-width: 820px) {{
    .card-grid, .two-col {{ grid-template-columns: 1fr; }}
    .wrap {{ padding: 24px 16px 48px; }}
    ul.judgments li {{ flex-direction: column; gap: 6px; }}
  }}
  @media print {{
    body {{ background: white; font-size: 12px; }}
    .wrap {{ max-width: none; padding: 0; }}
    .range-bar {{ display: none; }}
    section, .chart-card {{ break-inside: avoid; }}
  }}
{extra_css}
</style>
</head>
<body>
<div class="wrap">

  <!-- 1. 首屏 -->
  <header class="mast">
    <div class="kicker">
      <span>市场状态 · 客观参考研究笔记（1周–3个月）</span>
      <span class="mono">ASOF {_esc(scoring_res.asof_date)} · 交易日截至 {_esc(scoring_res.eval_date)}</span>
    </div>
    <div class="hero-row">
      <div class="regime-badge {tone}">{_esc(regime)}</div>
      {phase_badge_html}
      <div class="hero-stats mono">
        <div class="hero-stat-item">
          <span class="k">综合状态分</span>
          <strong>{_fmt_num(scoring_res.latest_composite, 2, True)}</strong>
          <span class="hint">±0.25 / ±0.75 分档</span>
        </div>
        <div class="hero-stat-item">
          <span class="k">近5日变化</span>
          <strong>{_fmt_num(narrative.get("comp_5d_delta"), 2, True)}</strong>
          <span class="hint">正=改善 / 负=走弱</span>
        </div>
        <div class="hero-stat-item">
          <span class="k">数据置信度</span>
          <strong>{_esc(scoring_res.latest_confidence)} ({scoring_res.latest_conf_ratio*100:.0f}%)</strong>
          <span class="hint">新鲜指标权重覆盖</span>
        </div>
      </div>
    </div>
    <p class="one-liner">{_esc(narrative["one_liner"])}</p>
    <div class="card-grid">
      <div class="card">
        <div class="label">风险预算（环境层）</div>
        <div class="val">{_esc(narrative["actions"]["risk_budget"])}</div>
        <div class="small muted">对应「{_esc(regime)}」状态</div>
        <div class="card-guide">环境层只管门槛与单笔风险预算，不给 Beta/仓位指令（机械映射已下线，与分桶证据反向）。</div>
      </div>
      <div class="card">
        <div class="label">保护工具参考</div>
        <div class="val">{_esc(narrative["actions"]["hedge_tool"])}</div>
        <div class="small muted">不给对冲比例指令</div>
        <div class="card-guide">是否保护、保护多少由主观仓位决定；低位修复或高波阶段不追高买保护。</div>
      </div>
      <div class="card">
        <div class="label">AI / 半导体相对强弱</div>
        <div class="val">{_esc(narrative["actions"]["ai_tilt"])}</div>
        <div class="small muted">独立于综合分，只描述已发生的相对强弱</div>
        <div class="card-guide">由 SMH/QQQ 相对强弱、200 日线与波动率描述；样本内对未来相对收益无区分度，不给超配/低配指令。</div>
      </div>
    </div>
    {phase_box_html}
    {guardrail_html}
  </header>

  <!-- 2. 核心判断 + 行动参考 -->
  <section>
    <h2>核心判断与行动参考</h2>
    <ul class="judgments">{judgments_html}</ul>
    <p class="explain">按「|支柱分 × 权重|」列出当下影响力最大的三个维度，分值为正代表顺风、为负代表逆风。</p>
    <div class="card" style="margin-top:16px;">
      <strong>相对强弱依据：</strong>{_esc(narrative["actions"]["ai_reason"])}
      {ai_details_html}
    </div>
  </section>
{pfso_section_html}
  <!-- 3. 五大支柱表 -->
  <section>
    <h2>五大支柱分解</h2>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>支柱（权重）</th>
            <th class="num">支柱分</th>
            <th>强度图示</th>
            <th class="num">1周变化</th>
            <th>主要读数</th>
            <th class="num">新鲜度</th>
          </tr>
        </thead>
        <tbody>{''.join(pillar_rows_html)}</tbody>
      </table>
    </div>
    <p class="explain">支柱分为 3 年滚动 z 分（0 为中枢，±1 约 1 个标准差；≥+0.25 偏顺风，≤-0.25 偏逆风，两项 ≤-1.0 触发 G3 护栏）。展开下方折叠条可看 22 项细分指标。</p>
    <div class="accordion-group">
      {''.join(pillar_accordions_html)}
    </div>
    {breadth_section_html}
  </section>

  <!-- 4. 关键变化 & 反方证据 -->
  <section>
    <h2>边际变化与反方证据</h2>
    <div class="two-col">
      <div class="panel">
        <div>
          <h3>近 5 个交易日关键变化</h3>
          <p class="small pos" style="margin:8px 0 4px;"><strong>边际改善</strong></p>
          <ul class="clean small">{imp_html}</ul>
          <p class="small neg" style="margin:16px 0 4px;"><strong>边际走弱</strong></p>
          <ul class="clean small">{det_html}</ul>
        </div>
        <p class="explain">按「近 5 日 z 变化 × 权重」选出变动最显著的正负各 3 项，用于捕捉拐点。</p>
      </div>
      <div class="panel">
        <div>
          <h3>反方证据</h3>
          <ul class="clean small">{cnt_html}</ul>
        </div>
        <p class="explain">列出与综合分方向相反且 |z|&gt;0.5 的强信号，提示潜在背离或主结论衰减。</p>
      </div>
    </div>
  </section>

  <!-- 5. 交互式结构图表 -->
  <section>
    <h2>结构图表</h2>
    <div class="chart-card" data-chart-id="pillars_1y"></div>
    <div class="chart-card" data-chart-id="composite_spy"></div>
    {pfso_chart_div}
    {val_chart_div}
    <div class="chart-card" data-chart-id="vix_term"></div>
    <div class="chart-card" data-chart-id="smh_spy"></div>
    <div class="chart-card" data-chart-id="netliq_spy"></div>
  </section>

  <!-- 6. 触发器观察清单 -->
  <section>
    <h2>触发器观察清单</h2>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>观察项</th>
            <th>当前值</th>
            <th>阈值</th>
            <th>状态</th>
            <th>触发含义</th>
          </tr>
        </thead>
        <tbody>{''.join(trigger_rows_html)}</tbody>
      </table>
    </div>
    <p class="explain">「接近」表示距阈值不足 25% 缓冲空间，「触发」表示已越线，用作客观风控检查点。</p>
  </section>

  <!-- 7. 历史证据 -->
  <section>
    <h2>历史统计证据</h2>
    <p>{_esc(narrative["evidence_summary"])}</p>

    <h3>状态分桶前瞻收益</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>状态桶</th>
            <th class="num">样本天数</th>
            <th class="num">SPY 5d中位</th>
            <th class="num">SPY 21d中位 (胜率)</th>
            <th class="num">SPY 63d中位 (胜率)</th>
            <th class="num">SPY 63d均回撤</th>
            <th class="num">QQQ 63d中位</th>
            <th class="num">SMH 63d中位 (胜率)</th>
          </tr>
        </thead>
        <tbody>{''.join(bucket_rows_html)}</tbody>
      </table>
    </div>
    <p class="explain">按护栏前原始状态统计未来收益与 63 日均回撤，请与「全样本基准」对照；低分桶的关键差异在于回撤更深。</p>

    <h3>周期相位拆解</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>周期相位</th>
            <th class="num">样本天数</th>
            <th class="num">SPY 21d中位 (胜率)</th>
            <th class="num">SPY 63d中位 (胜率)</th>
            <th class="num">SPY 63d均回撤</th>
            <th class="num">SMH 21d中位</th>
            <th class="num">SMH 63d中位</th>
          </tr>
        </thead>
        <tbody>{''.join(phase_rows_html)}</tbody>
      </table>
    </div>
    <p class="explain">结合水平与 5 日动量区分「低位恶化」与「低位修复」：同样处于低分，恐慌修复期的回撤显著浅于继续恶化期。</p>

    <h3>五支柱历史类比</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>历史日期</th>
            <th class="num">距离</th>
            <th>当时状态</th>
            <th class="num">SPY 21d</th>
            <th class="num">SPY 63d</th>
            <th class="num">SPY 63d回撤</th>
            <th class="num">SMH 21d</th>
            <th class="num">SMH 63d</th>
          </tr>
        </thead>
        <tbody>{''.join(analog_rows_html) or '<tr><td colspan="8" class="muted">暂无可用历史类比</td></tr>'}</tbody>
      </table>
    </div>
    <p class="explain">按五支柱欧氏距离选取最相近的 15 个历史日期（排除近半年、间隔 ≥21 日），重点看底部中位数与回撤分布。</p>

    <h3>支柱有效性检验</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>支柱</th>
            <th class="num">全样本 IC</th>
            <th class="num">全样本 p值</th>
            <th class="num">全样本 N</th>
            <th class="num">近3年 IC</th>
            <th class="num">近3年 p值</th>
            <th class="num">近3年 N</th>
          </tr>
        </thead>
        <tbody>{''.join(ic_rows_html)}</tbody>
      </table>
    </div>
    <p class="explain">每 21 日抽样计算支柱分与 SPY 未来 21 日收益的 Spearman 秩相关；正值偏顺向，负值反映短期均值回归（p&lt;0.05 显著）。</p>
    {val_subsections_html}
    <p class="disclaimer">{_esc(narrative["disclaimer"])}</p>
  </section>
{ledger_section_html}
  <!-- 8. 附录 -->
  <section>
    <h2>附录</h2>
    {warn_html}

    <h3>A. 原始序列新鲜度</h3>
    <div class="table-scroll">
      <table>
        <thead><tr><th>序列</th><th>最后有效日期</th><th class="num">滞后天数</th><th>状态</th></tr></thead>
        <tbody>{''.join(fresh_rows_html)}</tbody>
      </table>
    </div>
    <p class="explain">超过自然日陈旧上限的指标会自动从当日评分排除并下调置信度。</p>

    <h3>B. 上游抓取模块运行记录</h3>
    <div class="table-scroll">
      <table>
        <thead><tr><th>模块</th><th class="num">退出码</th><th class="num">耗时</th><th>日志路径</th></tr></thead>
        <tbody>{mod_rows_html}</tbody>
      </table>
    </div>
    <p class="explain">退出码 0 表示实时刷新正常；非 0 时自动沿用缓存并在新鲜度表中标注。</p>

    <h3>C. 政策与国会议员交易事件栏</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr><th>议员</th><th>代码</th><th>方向</th><th>金额区间</th><th>交易日</th><th>披露日</th><th class="num">评分</th></tr>
        </thead>
        <tbody>{whale_rows_html}</tbody>
      </table>
    </div>
    <p class="explain">近 30 天披露的 Top 15 交易，存在最高 45 天法定滞后，仅作线索参考，不参与打分。</p>

    <h3>D. 方法说明</h3>
    <ul class="clean small muted">
      <li><strong>无前视标准化</strong>：所有指标均采用截至当日的 756 交易日（约 3 年）滚动 z 分数（HY OAS 最少 250 日，其余 504 日），乘以方向符号并截断至 [-3, +3]。</li>
      <li><strong>支柱权重</strong>：流动性 15% · 波动结构 30% · 信用 20% · 趋势与广度 25% · 宏观跨资产 10%。AI/半导体组独立计算板块倾斜，不进综合分。</li>
      <li><strong>状态阈值</strong>：≥+0.75 进攻；[+0.25, +0.75) 偏多；(-0.25, +0.25) 中性；(-0.75, -0.25] 谨慎；≤-0.75 防守。</li>
      <li><strong>向下护栏</strong>：G1（VIX/VIX3M &gt; 1.0 上限压至谨慎）、G2（SPY&lt;200DMA 且 HYG/IEF 63日&lt;0 上限压至中性）、G3（至少两支柱 ≤ -1.0 上限压至谨慎）。置信度低于 65% 时向中性收敛一档。</li>
      <li><strong>新鲜度机制</strong>：按自然日核对每项指标原始观测日期，超限即在当日剔除（如 GEX 超 7 天自动排除并标为「已过期」）。</li>
      <li><strong>逆周期 P/F/S/O 评分与台账</strong>：P（价格与广度位置分位，仅作门控开关）、S（五支柱综合分映射现实压力）、F（高位门控下信用/广度/流动性/尾部波动四项等权残差背离）、O（低位开关下波动/信用/流动性/广度纯边际修复，含信用恶化否决），均采用 0–100 分制；预警触发记录只追加写入不可覆盖台账并绑定模型参数指纹。</li>
    </ul>
  </section>

</div>
<script id="charts-data" type="application/json">{charts_json}</script>
<script>{_INTERACTIVE_CHART_JS}</script>
</body>
</html>
"""


def upsert_composite_history(scoring_res: ScoringResult, path: Path = config.COMPOSITE_HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "date": scoring_res.asof_date,
        "composite": None if scoring_res.latest_composite is None else round(float(scoring_res.latest_composite), 4),
        "regime": scoring_res.latest_regime or "数据不足",
        "confidence": scoring_res.latest_confidence,
    }
    for p in config.CORE_PILLARS:
        v = scoring_res.latest_pillars.get(p)
        row[f"pillar_{p}"] = None if v is None else round(float(v), 4)
    row["pillar_S"] = None if scoring_res.latest_ai_score is None else round(float(scoring_res.latest_ai_score), 4)

    new_df = pd.DataFrame([row])
    if path.exists():
        try:
            old_df = pd.read_csv(path)
            old_df = old_df[old_df["date"].astype(str) != str(row["date"])]
            combined = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            combined = new_df
    else:
        combined = new_df
    combined = combined.sort_values("date").reset_index(drop=True)
    combined.to_csv(path, index=False)


def _write_archive_index(reports_dir: Path) -> Path:
    """Build reports/index.html listing all archived daily HTML reports (newest first)."""
    entries: List[Dict[str, Any]] = []
    for day_dir in sorted(reports_dir.glob("20??-??-??"), reverse=True):
        rep_html = day_dir / "report.html"
        if not rep_html.exists():
            continue
        snap_path = day_dir / "snapshot.json"
        snap: Dict[str, Any] = {}
        if snap_path.exists():
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
            except Exception:
                snap = {}
        entries.append(
            {
                "date": day_dir.name,
                "href": f"{day_dir.name}/report.html",
                "daily_href": f"daily/market_monitor_{day_dir.name}.html",
                "regime": snap.get("regime", "—"),
                "composite": snap.get("composite"),
                "confidence": snap.get("confidence", "—"),
                "one_liner": snap.get("one_liner", ""),
            }
        )

    rows = "".join(
        f"<tr>"
        f"<td class='mono nowrap'><a href='{_esc(e['href'])}'><strong>{_esc(e['date'])}</strong></a></td>"
        f"<td class='nowrap'><strong>{_esc(e['regime'])}</strong></td>"
        f"<td class='mono num nowrap'>{_fmt_num(e['composite'], 2, True)}</td>"
        f"<td class='nowrap'>{_esc(e['confidence'])}</td>"
        f"<td class='small'>{_esc(e['one_liner'])}</td>"
        f"</tr>"
        for e in entries
    )
    index_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>市场状态 · 每日报告归档</title>
<style>
  body {{ margin:0; background:{config.PALETTE['paper']}; color:{config.PALETTE['ink']}; font-family:-apple-system,"PingFang SC",sans-serif; font-size:14.5px; line-height:1.7; }}
  .wrap {{ max-width:1040px; margin:0 auto; padding:40px 28px; }}
  h1 {{ font-family:"Songti SC",Georgia,serif; color:{config.PALETTE['navy']}; margin:0 0 8px; }}
  a {{ color:{config.PALETTE['teal']}; text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  .mono {{ font-family:"SF Mono","IBM Plex Mono",monospace; font-variant-numeric:tabular-nums; }}
  .num {{ text-align:right; }}
  .nowrap {{ white-space:nowrap; }}
  .small {{ font-size:13px; color:{config.PALETTE['muted']}; }}
  table {{ width:100%; border-collapse:collapse; margin-top:20px; background:#fcfaf5; border:1px solid rgba(20,32,43,0.13); }}
  th, td {{ padding:11px 14px; border-bottom:1px solid rgba(20,32,43,0.08); text-align:left; }}
  th {{ font-size:12px; color:{config.PALETTE['muted']}; border-bottom:1.5px solid {config.PALETTE['navy']}; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>市场状态 · 每日研究报告归档</h1>
  <p><a href="latest.html">打开最新一期报告 (latest.html)</a> · 共归档 {len(entries)} 期</p>
  <table>
    <thead><tr><th>日期</th><th>状态</th><th class="num">综合分</th><th>置信度</th><th>一句话结论</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>
</body>
</html>
"""
    index_path = reports_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    return index_path


def write_outputs(
    scoring_res: ScoringResult,
    narrative: Dict[str, Any],
    evidence_data: Dict[str, Any],
    charts: Dict[str, Dict[str, Any]],
    bundle: IndicatorBundle,
    sources: Sources,
    market_warnings: List[str],
    reports_dir: Path = config.REPORTS_DIR,
    state_history_path: Path = config.COMPOSITE_HISTORY_PATH,
    *,
    pfso_res: Optional[Any] = None,
    validation_data: Optional[Dict[str, Any]] = None,
    evaluated_ledger: Optional[List[Dict[str, Any]]] = None,
    version_meta: Optional[Dict[str, str]] = None,
) -> Dict[str, Path]:
    run_dir = reports_dir / scoring_res.asof_date
    run_dir.mkdir(parents=True, exist_ok=True)
    daily_dir = reports_dir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    html_content = render_html(
        scoring_res,
        narrative,
        evidence_data,
        charts,
        bundle,
        sources,
        market_warnings,
        pfso_res=pfso_res,
        validation_data=validation_data,
        evaluated_ledger=evaluated_ledger,
        version_meta=version_meta,
    )
    brief_content = render_brief_md(
        scoring_res,
        narrative,
        bundle,
        sources=sources,
        pfso_res=pfso_res,
        version_meta=version_meta,
    )
    snapshot = build_snapshot(
        scoring_res,
        narrative,
        evidence_data,
        bundle,
        pfso_res=pfso_res,
        validation_data=validation_data,
        version_meta=version_meta,
    )
    if sources.constituent_breadth and sources.constituent_breadth.indices:
        snapshot["constituent_breadth"] = {
            "asof_date": sources.constituent_breadth.asof_date,
            "avg_ma20": sources.constituent_breadth.avg_ma20,
            "avg_ma50": sources.constituent_breadth.avg_ma50,
            "avg_ma100": sources.constituent_breadth.avg_ma100,
            "indices": sources.constituent_breadth.indices,
        }

    html_path = run_dir / "report.html"
    brief_path = run_dir / "brief.md"
    snapshot_path = run_dir / "snapshot.json"
    daily_html_path = daily_dir / f"market_monitor_{scoring_res.asof_date}.html"

    html_path.write_text(html_content, encoding="utf-8")
    brief_path.write_text(brief_content, encoding="utf-8")
    snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(html_path, daily_html_path)

    latest_html = reports_dir / "latest.html"
    latest_brief = reports_dir / "latest_brief.md"
    shutil.copy2(html_path, latest_html)
    shutil.copy2(brief_path, latest_brief)

    index_path = _write_archive_index(reports_dir)
    upsert_composite_history(scoring_res, path=state_history_path)

    return {
        "report_html": html_path,
        "daily_html": daily_html_path,
        "brief_md": brief_path,
        "snapshot_json": snapshot_path,
        "latest_html": latest_html,
        "latest_brief": latest_brief,
        "index_html": index_path,
    }
