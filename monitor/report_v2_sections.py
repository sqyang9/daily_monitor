"""Modular HTML & Markdown renderers for Phase 0-3 additions (P/F/S/O, Valuation/ERP, Long-Cycle Validation, Ledger)."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd

from . import config


def _esc(text: Any) -> str:
    return html.escape(str(text if text is not None else ""))


def _fmt_num(val: Optional[float], digits: int = 1, signed: bool = False, suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "—"
    v = float(val)
    return (f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}") + suffix


def _fmt_pct(val: Optional[float], digits: int = 1, signed: bool = True) -> str:
    if val is None or pd.isna(val):
        return "—"
    v = float(val) * 100.0
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def ExtraCss() -> str:
    """Minimal complementary CSS matching existing editorial palette & typography."""
    return """
  .pfso-banner {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px 20px;
    background: var(--card);
    border: 1px solid var(--line);
    border-left: 3.5px solid var(--navy);
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 18px;
  }
  .pfso-joint { font-family: "Songti SC", Georgia, serif; font-size: 20px; font-weight: 700; color: var(--navy); }
  .pfso-badges { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .pfso-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 16px; }
  .val-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
  .val-tile {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 12px 15px;
  }
  .val-tile-head { display: flex; justify-content: space-between; align-items: baseline; font-size: 12px; color: var(--muted); }
  .val-tile-main { font-size: 20px; font-weight: 700; color: var(--navy); margin: 4px 0; }
  .val-tile-sub { font-size: 11.8px; color: var(--muted); line-height: 1.5; }
  .pfso-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .pfso-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .pfso-code { font-size: 11.5px; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; text-transform: uppercase; }
  .pfso-score-row { display: flex; align-items: baseline; gap: 10px; margin: 6px 0 8px; }
  .pfso-score { font-size: 28px; font-weight: 700; line-height: 1.1; }
  .pfso-meter { height: 6px; width: 100%; background: rgba(20,32,43,0.09); border-radius: 3px; overflow: hidden; margin-bottom: 10px; }
  .pfso-meter-fill { height: 100%; border-radius: 3px; }
  .pfso-subs { font-size: 12px; color: var(--muted); line-height: 1.55; border-top: 1px dashed var(--line); padding-top: 8px; }
  .pfso-sub-row { display: flex; justify-content: space-between; gap: 6px; }
  .ver-chip {
    font-size: 11px;
    color: var(--muted);
    background: rgba(23,53,73,0.05);
    border: 1px solid var(--line);
    padding: 2px 8px;
    border-radius: 4px;
  }
  @media (max-width: 980px) {
    .pfso-grid, .val-strip { grid-template-columns: repeat(2, 1fr); }
  }
  @media (max-width: 600px) {
    .pfso-grid, .val-strip { grid-template-columns: 1fr; }
  }
"""


def _engine_color_and_tone(code: str, val: Optional[float]) -> tuple[str, str]:
    if val is None or pd.isna(val):
        return config.PALETTE["muted"], "mid"
    v = float(val)
    if code == "P":
        return "#24578a", ("mid" if 30.0 <= v <= 70.0 else ("neg" if v > 70.0 else "pos"))
    if code == "F":
        if v >= 65.0:
            return config.PALETTE["red"], "neg"
        if v >= 45.0:
            return config.PALETTE["copper"], "mid"
        return config.PALETTE["teal"], "pos"
    if code == "S":
        if v >= 70.0:
            return config.PALETTE["red"], "neg"
        if v >= 45.0:
            return config.PALETTE["copper"], "mid"
        return config.PALETTE["green"], "pos"
    if v >= 60.0:
        return config.PALETTE["green"], "pos"
    if v >= 40.0:
        return config.PALETTE["teal"], "mid"
    return config.PALETTE["muted"], "mid"


def _render_valuation_strip_html(val_summary: Dict[str, Any]) -> str:
    etfs = (val_summary or {}).get("etfs", {})
    cape = (val_summary or {}).get("cape", {})
    if not etfs and not cape:
        return ""

    tiles: List[str] = []
    for tkr, title in (("SPY", "SPY 远期估值 & ERP"), ("QQQ", "QQQ 科技远期估值 & ERP"), ("SMH", "SMH 半导体估值 & 盈利")):
        info = etfs.get(tkr)
        if not info:
            continue
        fpe = _fmt_num(info.get("forward_pe"), 1, False, "x")
        pct = _fmt_num(info.get("fpe_5y_pct"), 0, False, "%")
        feps = _fmt_num(info.get("feps_63d_chg"), 1, True, "%")
        if info.get("erp_pp") is not None:
            erp_cls = "neg" if info["erp_pp"] < 0.5 else ("mid" if info["erp_pp"] < 1.5 else "pos")
            sub_line = f"ERP <strong class='{erp_cls}'>{info['erp_pp']:+.2f}%</strong>（{_esc(info.get('erp_zone',''))}）· 63d隐含EPS {feps}"
        else:
            sub_line = f"隐含EPS ${_fmt_num(info.get('implied_eps'), 2)} · 63d盈利修正 <strong>{feps}</strong>"
        _notes = []
        if info.get("anchor_stale"):
            _notes.append(f"锚陈旧（{info.get('anchor_age_days')}天，慎读）")
        if info.get("subset_note"):
            _notes.append(str(info["subset_note"]))
        _note_html = f"<div class='val-tile-sub muted'>{_esc(' · '.join(_notes))}</div>" if _notes else ""
        tiles.append(
            f"<div class='val-tile'>"
            f"<div class='val-tile-head'><span><strong>{_esc(title)}</strong></span><span class='mono'>5Y {pct}分位</span></div>"
            f"<div class='val-tile-main mono'>{fpe}</div>"
            f"<div class='val-tile-sub mono'>{sub_line}</div>"
            f"{_note_html}"
            f"</div>"
        )

    if cape:
        ecy = cape.get("ecy_pp")
        ecy_s = f"{ecy:+.2f}%" if ecy is not None else "—"
        tiles.append(
            f"<div class='val-tile'>"
            f"<div class='val-tile-head'><span><strong>长周期 Shiller CAPE</strong></span><span class='mono'>2010来 {_fmt_num(cape.get('cape_pct_since_2010'),0,False,'%')}分位</span></div>"
            f"<div class='val-tile-main mono'>{_fmt_num(cape.get('cape'), 1, False, 'x')}</div>"
            f"<div class='val-tile-sub mono'>超额席勒收益率 ECY <strong>{ecy_s}</strong>（对比10Y实际利率）</div>"
            f"</div>"
        )

    return f"<div class='val-strip'>{''.join(tiles)}</div>" if tiles else ""


def render_pfso_section_html(
    pfso_res: Optional[Any],
    version_meta: Optional[Dict[str, str]] = None,
) -> str:
    """Render Section 2.5: Counter-cyclical Risk & Opportunity 4-Engine Matrix + Valuation/ERP Strip."""
    if pfso_res is None:
        return ""

    r_lvl = int(pfso_res.risk_alert["level"])
    o_lvl = int(pfso_res.opp_alert["level"])
    r_cls = "neg" if r_lvl >= 2 else ("mid" if r_lvl == 1 else "ok")
    o_cls = "ok" if o_lvl >= 1 else "mid"
    ver_id = (version_meta or {}).get("version_id", config.MODEL_VERSION_TAG)

    cards_meta = [
        ("P", "P · 市场位置", "拆分价格折让与基本面估值位置（65%/35%合成，作门控开关）", False),
        ("F", "F · 潜在脆弱性（门控后）", "门控后数值；F 低不等于不脆弱，未门控值见下行", True),
        ("S", "S · 现实风险压力", "＝五支柱综合分的映射，非独立证据，不重复计数", False),
        ("O", "O · 潜在机会（门控后）", "门控后数值；改善主要来自位置门，未门控修复见下行", True),
    ]

    cards_html: List[str] = []
    for code, title, desc, sub_is_z in cards_meta:
        val = pfso_res.latest_scores.get(code)
        d5 = pfso_res.latest_deltas_5d.get(code)
        bar_color, tone_cls = _engine_color_and_tone(code, val)
        pct_w = 0.0 if (val is None or pd.isna(val)) else max(0.0, min(100.0, float(val)))
        d5_str = f"5d {_fmt_num(d5, 1, True)}" if d5 is not None else "5d —"

        subs = pfso_res.sub_components.get(code, {})
        sub_rows = []
        for sk, sv in subs.items():
            sv_s = _fmt_num(sv, 2, True) if sub_is_z else _fmt_num(sv, 0, False)
            bold = "<strong>" if sk in {"价格位置子项", "基本面估值子项"} else ""
            bold_end = "</strong>" if bold else ""
            sub_rows.append(f"<div class='pfso-sub-row'><span>{bold}{_esc(sk)}{bold_end}</span><span class='mono'>{bold}{sv_s}{bold_end}</span></div>")
        _ung = (getattr(pfso_res, "latest_ungated", {}) or {}).get(code)
        if code in ("F", "O") and _ung is not None:
            sub_rows.append(f"<div class='pfso-sub-row'><span>未门控值</span><span class='mono'>{_fmt_num(_ung, 0)}</span></div>")
        if code == "S":
            sub_rows.append("<div class='pfso-sub-row'><span>映射来源</span><span class='mono'>五支柱综合分</span></div>")
            sub_rows.append(
                f"<div class='pfso-sub-row'><span>信用否决</span><span class='mono'>{'生效' if pfso_res.credit_veto_active else '未触发'}</span></div>"
            )
            sub_rows.append(
                f"<div class='pfso-sub-row'><span>估值盈利否决</span><span class='mono'>{'生效' if getattr(pfso_res, 'val_eps_veto_active', False) else '未触发'}</span></div>"
            )

        cards_html.append(
            f"<div class='pfso-card'>"
            f"<div>"
            f"<div class='pfso-head'><span class='pfso-code'>{_esc(title)}</span><span class='mono small muted'>{d5_str}</span></div>"
            f"<div class='pfso-score-row mono'><span class='pfso-score {tone_cls}'>{_fmt_num(val, 1)}</span><span class='small muted'>/ 100</span></div>"
            f"<div class='pfso-meter'><div class='pfso-meter-fill' style='width:{pct_w:.1f}%;background:{bar_color};'></div></div>"
            f"</div>"
            f"<div class='pfso-subs'>{''.join(sub_rows)}<div style='margin-top:6px;font-size:11.5px;'>{_esc(desc)}</div></div>"
            f"</div>"
        )

    val_strip_html = _render_valuation_strip_html(getattr(pfso_res, "valuation_summary", {}))
    risk_ev_html = "".join(f"<li>{_esc(x)}</li>" for x in pfso_res.risk_evidence)
    opp_ev_html = "".join(f"<li>{_esc(x)}</li>" for x in pfso_res.opp_evidence)
    watch_html = "".join(f"<li>{_esc(x)}</li>" for x in pfso_res.next_watchlist)

    return f"""
  <!-- 2.5 逆周期风险与机会双引擎 -->
  <section>
    <h2>逆周期风险与机会评估（P · F · S · O）</h2>
    <div class="pfso-banner">
      <div>
        <div class="small muted">联合状态识别（P/F/O 与综合分同源，非独立证据；S＝综合分映射）</div>
        <div class="pfso-joint">{_esc(pfso_res.joint_state)}</div>
      </div>
      <div class="pfso-badges">
        <span class="pill {r_cls}">高位风险预警：{_esc(pfso_res.risk_alert["label"])}</span>
        <span class="pill {o_cls}">低位机会预警：{_esc(pfso_res.opp_alert["label"])}</span>
        <span class="ver-chip mono">{_esc(ver_id)}</span>
      </div>
    </div>

    {val_strip_html}

    <div class="pfso-grid">
      {''.join(cards_html)}
    </div>

    <div class="phase-box" style="margin-top:0;margin-bottom:18px;">
      <strong>逆周期风险预算校准：</strong>{_esc(pfso_res.risk_budget_calibration)}
    </div>

    <div class="two-col">
      <div class="panel">
        <div>
          <h3>风险积累与现实压制证据</h3>
          <ul class="clean small">{risk_ev_html}</ul>
        </div>
        <p class="explain"><strong>风险预警失效条件：</strong>{_esc(pfso_res.risk_alert["invalidation"])}</p>
      </div>
      <div class="panel">
        <div>
          <h3>风险出清与潜在机会证据</h3>
          <ul class="clean small">{opp_ev_html}</ul>
        </div>
        <p class="explain"><strong>机会预警失效条件：</strong>{_esc(pfso_res.opp_alert["invalidation"])}</p>
      </div>
    </div>

    <div class="card" style="margin-top:16px;">
      <h3 style="margin-top:0;margin-bottom:8px;">下一阶段重点观察清单</h3>
      <ul class="clean small">{watch_html}</ul>
    </div>
  </section>
"""


def render_validation_subsections_html(validation_data: Optional[Dict[str, Any]]) -> str:
    """Render bidirectional alert validation, ablation comparison & 1999-2026 long-cycle replay."""
    if not validation_data:
        return ""

    risk_rows = validation_data.get("risk", {}).get("rows", [])
    major = validation_data.get("risk", {}).get("major_events", {})
    opp_rows = validation_data.get("opportunity", {}).get("rows", [])
    replay_rows = validation_data.get("replay", [])
    ab = validation_data.get("ablation", {})

    ab_html = ""
    if ab and ab.get("o_5d_jitter_mean_v25") is not None:
        ab_html = (
            f"<p class='explain' style='margin-bottom:14px;'>"
            f"<strong>增量信息与降噪消融检验（v2.4 纯量价基线 → v2.5 +Forward PE/ERP + 细分信用/NFCI + EMA降噪）</strong>："
            f"① 机会分 O 近5日平均跳动由 <strong>{ab['o_5d_jitter_mean_v24']}</strong> 降至 <strong>{ab['o_5d_jitter_mean_v25']}</strong>"
            f"（95%分位毛刺由 {ab['o_5d_jitter_p95_v24']} 降至 {ab['o_5d_jitter_p95_v25']}）；"
            f"② ≥10%大级别回撤跌前捕获数由 <strong>{ab['major_detected_v24']}/{ab['major_total']}</strong> 提升至 <strong>{ab['major_detected_v25']}/{ab['major_total']}</strong>；"
            f"③ 低位机会信号独立触发次数由 {ab['opp_episodes_v24']} 次收敛至 {ab['opp_episodes_v25']} 次，信号后63日中位最大不利回撤（MAE63）由 "
            f"<strong>{_fmt_pct(ab.get('opp_mae63_v24'))}</strong> 收窄至 <strong>{_fmt_pct(ab.get('opp_mae63_v25'))}</strong>。"
            f"</p>"
        )

    r_tr: List[str] = []
    for r in risk_rows:
        is_bench = "基准" in r["group"]
        ep_txt = f"{r['n_episodes']} 次 ({r['n_days']}d)" if r["n_episodes"] > 0 else f"— ({r['n_days']}d)"
        lift_s = f"{r['lift_10pct']:.2f}x" if r.get("lift_10pct") is not None else "—"
        if r.get("lift_ci"):
            lift_s += f" <span class='muted small'>[{r['lift_ci'][0]:.2f}, {r['lift_ci'][1]:.2f}]</span>"
        r_tr.append(
            f"<tr class='{'bench-row' if is_bench else ''}'>"
            f"<td class='nowrap'><strong>{_esc(r['group'])}</strong></td>"
            f"<td class='mono num nowrap'>{ep_txt}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(r.get('mae63_median'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(r.get('hit_5pct'), 0, False)}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(r.get('hit_10pct'), 0, False)}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(r.get('false_alarm'), 0, False)}</td>"
            f"<td class='mono num nowrap'>{lift_s}</td>"
            f"</tr>"
        )

    n_maj = major.get("n_major_drawdowns", 0)
    det_maj = major.get("detected_before_5pct", 0)
    miss_s = _fmt_pct(major.get("miss_rate"), 0, False)
    lead_s = _fmt_num(major.get("median_lead_days_vs_5pct"), 0, False, " 天")
    pc_lead_s = _fmt_num(major.get("procyc_median_lead_days_vs_5pct"), 0, False, " 天")

    o_tr: List[str] = []
    for o in opp_rows:
        is_bench = "基准" in o["group"]
        ep_txt = f"{o['n_episodes']} 次 ({o['n_days']}d)" if o["n_episodes"] > 0 else f"— ({o['n_days']}d)"
        o_tr.append(
            f"<tr class='{'bench-row' if is_bench else ''}'>"
            f"<td class='nowrap'><strong>{_esc(o['group'])}</strong></td>"
            f"<td class='mono num nowrap'>{ep_txt}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(o.get('fwd21_med'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(o.get('fwd63_med'))} <span class='muted'>({_fmt_pct(o.get('win63'), 0, False)})</span></td>"
            f"<td class='mono num nowrap'>{_fmt_pct(o.get('fwd126_med'))} <span class='muted'>({_fmt_pct(o.get('win126'), 0, False)})</span></td>"
            f"<td class='mono num nowrap'>{_fmt_pct(o.get('mae63_med'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(o.get('p10_63'))}</td>"
            f"<td class='mono num nowrap'>{_fmt_pct(o.get('smh63_med'))}</td>"
            f"</tr>"
        )

    rep_tr: List[str] = []
    for ep in replay_rows:
        opp_out = "—"
        if ep.get("opp_spy_fwd63") is not None:
            opp_out = f"{_fmt_pct(ep['opp_spy_fwd63'])} <span class='muted'>(MAE {_fmt_pct(ep.get('opp_spy_mae63'))})</span>"
        rep_tr.append(
            f"<tr>"
            f"<td class='nowrap'><strong>{_esc(ep['episode'])}</strong></td>"
            f"<td class='mono nowrap'>{_esc(ep['peak_to_trough'])}</td>"
            f"<td class='mono small nowrap'>{_esc(ep.get('val_regime', '—'))}</td>"
            f"<td class='mono num nowrap neg'>{_fmt_pct(ep.get('spy_max_dd'))}</td>"
            f"<td class='mono nowrap'>{_esc(ep['first_risk_alert'])} <span class='muted small'>({_esc(ep['max_risk_label'])} · F={_fmt_num(ep.get('peak_F'), 0)})</span></td>"
            f"<td class='mono num nowrap'>{_fmt_num(ep.get('peak_S'), 0)}</td>"
            f"<td class='mono nowrap'>{_esc(ep['first_opp_alert'])} <span class='muted small'>({_esc(ep['max_opp_label'])})</span></td>"
            f"<td class='mono num nowrap'>{opp_out}</td>"
            f"</tr>"
        )

    return f"""
    <h3>高位风险预警有效性检验（21日冷却独立事件）</h3>
    {ab_html}
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>评估分组</th>
            <th class="num">独立事件 (总天数)</th>
            <th class="num">63d中位最大回撤</th>
            <th class="num">63d ≥5%回撤率</th>
            <th class="num">126d ≥10%深跌率</th>
            <th class="num">误报率 (&lt;5%回撤)</th>
            <th class="num">回撤概率提升倍数 [90%CI]</th>
          </tr>
        </thead>
        <tbody>{''.join(r_tr)}</tbody>
      </table>
    </div>
    <p class="explain">对照同处于价格高位（P_price≥55）但未触发预警的基准期。2013 至今共 {n_maj} 次 ≥10% 级别大盘峰值回撤：高位风险预警在跌满 5% 前捕获 <strong>{det_maj}/{n_maj}</strong> 次（漏报率 {miss_s}），相对 -5% 破位中位领先 <strong>{lead_s}</strong>（原顺周期破位规则中位领先 {pc_lead_s}）。</p>

    <h3>低位机会预警有效性检验（收益分布与尾部回撤）</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>评估分组</th>
            <th class="num">独立事件 (总天数)</th>
            <th class="num">SPY 21d中位</th>
            <th class="num">SPY 63d中位 (胜率)</th>
            <th class="num">SPY 126d中位 (胜率)</th>
            <th class="num">信号后中位MAE63</th>
            <th class="num">63d P10尾部损失</th>
            <th class="num">SMH 63d中位</th>
          </tr>
        </thead>
        <tbody>{''.join(o_tr)}</tbody>
      </table>
    </div>
    <p class="explain">验证口径（2026-12-21 起）：发布滞后入账 + 次日收盘入场（t+1），捕获率/分桶为因果口径重算；样本内调参成分仍在，只作背景不作有效性证明。</p>

    <h3>跨周期历史回放（1999–2026：含 2000 互联网泡沫与 2007–2009 金融危机）</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>历史周期</th>
            <th>峰值 → 谷底</th>
            <th>峰值估值锚</th>
            <th class="num">最大回撤</th>
            <th>高位首次风险预警 (最高等级 · 峰值F)</th>
            <th class="num">峰值压力 S</th>
            <th>调整期首次机会预警</th>
            <th class="num">首次机会后 63d (MAE)</th>
          </tr>
        </thead>
        <tbody>{''.join(rep_tr)}</tbody>
      </table>
    </div>
    <p class="explain">2000 与 2007–2009 周期采用 1990 起日频 S&amp;P 500、VIX、10Y 美债、Moody's Baa/Aaa 信用利差、芝加哥联储 NFCI 及无前视月度滞后 Shiller CAPE/ERP 因果回放；2015–2026 采用全量 22 指标 + Forward P/E 与细分信用回放。长周期模型与现行模型参数不同、单独命名披露；其回放结果见上表（无数据行则无结论），亦诚实反映：在 2000–2002 与 2008 这种长达两年的盈利衰退熊市中，左侧首次出清信号仍可能遭遇二次去杠杆探底。</p>
"""


def render_ledger_section_html(
    evaluated_ledger: Optional[List[Dict[str, Any]]],
    version_meta: Optional[Dict[str, str]] = None,
) -> str:
    """Render Section 7.5: Immutable Signal & Falsification Ledger ('历史预警与证伪记录')."""
    if evaluated_ledger is None:
        return ""

    live_recs = [r for r in evaluated_ledger if r.get("origin") == "live"]
    live_cnt = len(live_recs)
    bf_cnt = sum(1 for r in evaluated_ledger if r.get("origin") == "backfill")
    replay_cnt = sum(1 for r in evaluated_ledger if r.get("origin") in ("replay", "offline"))
    # Headline verdicts count LIVE records only; backfill/replay are
    # in-sample replay and must not pose as a track record.
    hit_cnt = sum(1 for r in live_recs if str(r.get("verdict", "")).startswith("命中"))
    falsified_cnt = sum(
        1
        for r in live_recs
        if any(k in str(r.get("verdict", "")) for k in ("证伪", "过早", "条件失效"))
    )
    open_cnt = live_cnt - hit_cnt - falsified_cnt

    def _row_html(r: Dict[str, Any]) -> str:
        _orig = r.get("origin", "backfill")
        orig_badge = {
            "live": "<span class='pill ok'>实时留痕</span>",
            "backfill": "<span class='ver-chip'>历史回填</span>",
            "replay": "<span class='ver-chip'>历史回放</span>",
            "offline": "<span class='ver-chip'>离线运行</span>",
        }.get(_orig, "<span class='ver-chip'>历史回填</span>")
        is_risk = r.get("signal_type") == "risk"
        type_cls = "neg" if is_risk else "ok"
        type_name = "风险预警" if is_risk else "机会预警"
        sc = r.get("scores", {})
        sc_txt = f"P={_fmt_num(sc.get('P'),0)} F={_fmt_num(sc.get('F'),0)} S={_fmt_num(sc.get('S'),0)} O={_fmt_num(sc.get('O'),0)}"

        r21 = _fmt_pct(r.get("spy_ret_21d"))
        r63 = (
            _fmt_pct(r.get("spy_ret_63d"))
            if r.get("spy_ret_63d") is not None
            else (f"{_fmt_pct(r.get('spy_mtm_63d'))}*" if r.get("spy_mtm_63d") is not None else "—")
        )
        mdd = _fmt_pct(r.get("spy_mdd_63d"))
        v_tone = r.get("verdict_tone", "mid")
        ver_short = str(r.get("config_hash", ""))[:6] or "—"

        return (
            f"<tr>"
            f"<td class='mono nowrap'><strong>{_esc(r.get('eval_date'))}</strong><div class='ind-sub'>{orig_badge}</div></td>"
            f"<td class='nowrap'><span class='pill {type_cls}'>{type_name}</span><div class='ind-sub'>{_esc(r.get('level_label'))}</div></td>"
            f"<td class='mono small nowrap'>{_esc(sc_txt)}</td>"
            f"<td class='small'><div class='ind-name'>{_esc(r.get('thesis'))}</div>"
            f"<div class='ind-guide'>反方：{_esc(r.get('counter_evidence'))} ｜ 失效：{_esc(r.get('invalidation'))}</div></td>"
            f"<td class='mono num nowrap'>{r21} / {r63}</td>"
            f"<td class='mono num nowrap'>{mdd}</td>"
            f"<td class='nowrap'><span class='pill {v_tone}'>{_esc(r.get('verdict'))}</span></td>"
            f"<td class='mono small muted nowrap'>{_esc(r.get('git_commit', '—'))}:{_esc(ver_short)}</td>"
            f"</tr>"
        )

    visible_records = evaluated_ledger[:12]
    older_records = evaluated_ledger[12:]
    visible_html = "".join(_row_html(r) for r in visible_records) or (
        "<tr><td colspan='8' class='muted'>台账已初始化，当前暂无触发信号记录。</td></tr>"
    )

    older_accordion = ""
    if older_records:
        older_html = "".join(_row_html(r) for r in older_records)
        older_accordion = (
            f"<details class='ind-details' style='margin-top:10px;'>"
            f"<summary><span>展开更早期的历史预警与证伪记录（另有 {len(older_records)} 条）</span>"
            f"<span class='mono muted'>只追加 · 不可篡改</span></summary>"
            f"<div class='table-scroll'><table class='sub-table'><thead><tr>"
            f"<th>信号日期</th><th>类型 / 等级</th><th>触发评分</th><th>核心判断 · 反方 · 失效条件</th>"
            f"<th class='num'>SPY 21d / 63d</th><th class='num'>63d最大不利</th><th>复盘结论</th><th>版本指纹</th>"
            f"</tr></thead><tbody>{older_html}</tbody></table></div></details>"
        )

    return f"""
  <!-- 7.5 历史预警与证伪记录（不可覆盖信号台账） -->
  <section>
    <h2>历史预警与证伪记录</h2>
    <p class="small muted" style="margin-top:-8px;margin-bottom:14px;">
      只追加哈希链台账 <code>state/signals_ledger.jsonl</code> · 共 <strong>{len(evaluated_ledger)}</strong> 条（实时留痕 {live_cnt} 条 / 历史种子 {bf_cnt} 条 / 回放·离线 {replay_cnt} 条）·
      实时记录中命中 <strong>{hit_cnt}</strong> 条 · 过早/条件失效/已证伪 <strong>{falsified_cnt}</strong> 条 · 进行中 <strong>{open_cnt}</strong> 条（回填与回放不计入战绩）
    </p>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>信号日期</th>
            <th>类型 / 等级</th>
            <th>当时 P/F/S/O</th>
            <th>核心判断 · 反方证据 · 失效条件</th>
            <th class="num">SPY 21d / 63d</th>
            <th class="num">63d最大不利</th>
            <th>客观复盘结论</th>
            <th>版本指纹</th>
          </tr>
        </thead>
        <tbody>{visible_html}</tbody>
      </table>
    </div>
    {older_accordion}
    <p class="explain">每次触发风险或机会预警自动追加写入不可覆盖 JSONL 台账，并在后续交易日实时联动校验「信用否决 / 盈利否决 / 期限深度倒挂」等失效条件：一旦触发立即标记为「条件失效」，杜绝事后掩盖误报。</p>
  </section>
"""


def render_pfso_brief_lines(
    pfso_res: Optional[Any],
    version_meta: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Render concise Markdown lines for 1-page brief.md & daily email body."""
    if pfso_res is None:
        return []
    sc = pfso_res.latest_scores
    ungated = getattr(pfso_res, "latest_ungated", {}) or {}
    dual = getattr(pfso_res, "position_dual", {})
    ver_id = (version_meta or {}).get("version_id", config.MODEL_VERSION_TAG)
    lines = [
        "",
        "## 逆周期风险与机会（P · F · S · O）",
        (
            f"- **联合识别**：**{pfso_res.joint_state}** ｜ "
            f"位置 P={_fmt_num(sc.get('P'), 0)}（价格 {_fmt_num(dual.get('P_price'),0)} / 估值 {_fmt_num(dual.get('P_val'),0)}）· "
            f"脆弱性 F={_fmt_num(sc.get('F'), 0)}（门控后；未门控 {_fmt_num(ungated.get('F'), 0)}，F 低不等于不脆弱）· "
            f"现实压力 S={_fmt_num(sc.get('S'), 0)}（＝综合分映射，非独立证据）· "
            f"潜在机会 O={_fmt_num(sc.get('O'), 0)}（门控后；未门控修复 {_fmt_num(ungated.get('O'), 0)}，改善主要来自位置门，不读作独立机会确认）"
        ),
        "- **P/F/O 读法**：P 是位置描述、F/O 是门控后数值，与综合分同源，非独立确认；只看相对变化。",
        f"- **双向预警**：高位风险【{pfso_res.risk_alert['label']}】 ｜ 低位机会【{pfso_res.opp_alert['label']}】",
    ]
    vs = getattr(pfso_res, "valuation_summary", {}) or {}
    etfs = vs.get("etfs", {})
    cape = vs.get("cape", {})
    if etfs.get("SPY"):
        sp = etfs["SPY"]
        qq = etfs.get("QQQ", {})
        sm = etfs.get("SMH", {})
        _erp = sp.get("erp_pp")
        _erp_txt = f"{_erp:+.2f}% {sp.get('erp_zone','')}" if _erp is not None else "N/A（10Y 数据缺失）"
        val_parts = [
            f"SPY FwdPE {sp['forward_pe']:.1f}x（ERP {_erp_txt}，63d EPS {sp.get('feps_63d_chg') or 0:+.1f}%）"
        ]
        if qq.get("forward_pe"):
            _qerp = qq.get("erp_pp")
            val_parts.append(f"QQQ {qq['forward_pe']:.1f}x（前20大子集，ERP {f'{_qerp:+.2f}%' if _qerp is not None else 'N/A'}）")
        if sm.get("forward_pe"):
            val_parts.append(f"SMH {sm['forward_pe']:.1f}x（63d EPS {sm.get('feps_63d_chg') or 0:+.1f}%）")
        if cape.get("cape"):
            val_parts.append(f"CAPE {cape['cape']:.1f}x")
        lines.append(f"- **远期估值与盈利锚**：{' ｜ '.join(val_parts)}")

    lines.append(f"- **风险预算校准**：{pfso_res.risk_budget_calibration}")
    lines.append(f"- **版本指纹**：`{ver_id}`")
    return lines
