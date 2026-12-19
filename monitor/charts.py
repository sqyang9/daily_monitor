"""Interactive offline chart data specs (rendered to crisp interactive SVG in HTML via vanilla JS)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import config
from .indicators import IndicatorBundle
from .scoring import ScoringResult

P = config.PALETTE

PILLAR_COLORS: Dict[str, str] = {
    "L": "#1d7a74",  # teal
    "V": "#b4282f",  # crimson
    "C": "#c87a28",  # amber/copper
    "T": "#24578a",  # steel navy
    "M": "#7a5490",  # muted plum
}


def _slice_years(df_or_s, eval_ts: pd.Timestamp, years: int):
    start = eval_ts - pd.DateOffset(years=years)
    return df_or_s.loc[(df_or_s.index >= start) & (df_or_s.index <= eval_ts)]


def _to_vals(series: pd.Series, index: pd.DatetimeIndex, digits: int = 3) -> List[Optional[float]]:
    aligned = series.reindex(index)
    out: List[Optional[float]] = []
    for v in aligned.values:
        if v is None or pd.isna(v) or not np.isfinite(float(v)):
            out.append(None)
        else:
            out.append(round(float(v), digits))
    return out


def _last_valid(vals: List[Optional[float]]) -> Optional[float]:
    for v in reversed(vals):
        if v is not None:
            return v
    return None


def spec_pillars_spx(scoring_res: ScoringResult, bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> Dict[str, Any]:
    hist = _slice_years(scoring_res.history, eval_ts, 3)
    idx = hist.index
    dates = [d.strftime("%Y-%m-%d") for d in idx]
    spx = bundle.aux.get("SPX", bundle.aux["SPY"])

    spx_vals = _to_vals(spx, idx, digits=2)
    series: List[Dict[str, Any]] = [
        {
            "key": "SPX",
            "name": "SPX 标普500（右轴）",
            "axis": "right",
            "color": P["ink"],
            "width": 2.3,
            "dash": "",
            "area": True,
            "digits": 1,
            "signed": False,
            "prefix": "",
            "suffix": "",
            "values": spx_vals,
        }
    ]

    styles = {
        "V": (1.85, ""),
        "T": (1.70, ""),
        "C": (1.60, ""),
        "L": (1.55, ""),
        "M": (1.40, "5,3"),
    }
    for p in config.CORE_PILLARS:
        lw, dash = styles[p]
        vals = _to_vals(hist[f"pillar_{p}"], idx, digits=3)
        series.append(
            {
                "key": f"pillar_{p}",
                "name": f"{config.PILLAR_NAMES[p]}（{int(config.PILLAR_WEIGHTS[p]*100)}%）",
                "axis": "left",
                "color": PILLAR_COLORS[p],
                "width": lw,
                "dash": dash,
                "area": False,
                "digits": 2,
                "signed": True,
                "prefix": "",
                "suffix": "",
                "values": vals,
            }
        )

    return {
        "id": "pillars_1y",
        "title": "五大支柱走势与 SPX 对照",
        "subtitle": "",
        "caption": (
            "黑线为标普 500 指数（右轴），五条彩线为各支柱 3 年滚动 z 分（左轴，0 为中枢，-1.0 为 G3 警示线）。"
            "可用于观察各维度领先或同步于大盘的拐点。"
        ),
        "height": 420,
        "default_range": "1Y",
        "ranges": ["3M", "6M", "1Y", "3Y"],
        "dates": dates,
        "left_axis": {
            "label": "支柱 z 分",
            "min_floor": -2.2,
            "max_ceil": 2.2,
            "digits": 1,
            "signed": True,
            "log": False,
            "color": P["navy"],
        },
        "right_axis": {"label": "SPX", "digits": 0, "signed": False, "log": False, "color": P["ink"]},
        "bands": [
            {"axis": "left", "y0": "min", "y1": -1.0, "color": P["red"], "alpha": 0.055},
        ],
        "hlines": [
            {"axis": "left", "y": 0.0, "color": P["muted"], "dash": "2,3", "label": "中枢 0"},
            {"axis": "left", "y": -1.0, "color": P["red"], "dash": "5,4", "label": "G3 警示 -1.0"},
            {"axis": "left", "y": 1.0, "color": P["green"], "dash": "5,4", "label": "+1.0"},
        ],
        "series": series,
    }


def spec_composite_spy(scoring_res: ScoringResult, bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> Dict[str, Any]:
    hist = _slice_years(scoring_res.history, eval_ts, 3)
    idx = hist.index
    dates = [d.strftime("%Y-%m-%d") for d in idx]

    comp_vals = _to_vals(hist["composite"], idx, digits=3)
    spy_vals = _to_vals(bundle.aux["SPY"], idx, digits=2)
    regimes = [None if pd.isna(v) else str(v) for v in hist["regime_raw"].values]

    return {
        "id": "composite_spy",
        "title": "综合风险状态分与 SPY 对数走势",
        "subtitle": "",
        "caption": (
            "深蓝线为五支柱加权综合 z 分（左轴），铜线为 SPY 复权价（右轴对数刻度），背景色带对应五档状态。"
            "需结合斜率判读：高位拐头下行提示左侧减仓，低位急跌后回升往往对应恐慌出清与修复。"
        ),
        "height": 340,
        "default_range": "3Y",
        "ranges": ["6M", "1Y", "3Y"],
        "dates": dates,
        "left_axis": {
            "label": "综合 z 分",
            "min_floor": -1.8,
            "max_ceil": 1.6,
            "digits": 1,
            "signed": True,
            "log": False,
            "color": P["navy"],
        },
        "right_axis": {"label": "SPY（对数）", "digits": 0, "signed": False, "log": True, "color": P["copper"]},
        "bands": [
            {"axis": "left", "y0": 0.75, "y1": "max", "color": P["green"], "alpha": 0.09},
            {"axis": "left", "y0": 0.25, "y1": 0.75, "color": P["teal"], "alpha": 0.06},
            {"axis": "left", "y0": -0.25, "y1": 0.25, "color": P["copper"], "alpha": 0.04},
            {"axis": "left", "y0": -0.75, "y1": -0.25, "color": P["copper"], "alpha": 0.11},
            {"axis": "left", "y0": "min", "y1": -0.75, "color": P["red"], "alpha": 0.10},
        ],
        "hlines": [
            {"axis": "left", "y": 0.75, "color": P["green"], "dash": "4,4", "label": "进攻 +0.75"},
            {"axis": "left", "y": 0.0, "color": P["muted"], "dash": "2,3", "label": ""},
            {"axis": "left", "y": -0.75, "color": P["red"], "dash": "4,4", "label": "防守 -0.75"},
        ],
        "series": [
            {
                "key": "composite",
                "name": "综合状态分（左轴）",
                "axis": "left",
                "color": P["navy"],
                "width": 1.9,
                "dash": "",
                "area": False,
                "digits": 2,
                "signed": True,
                "prefix": "",
                "suffix": "",
                "values": comp_vals,
            },
            {
                "key": "SPY",
                "name": "SPY 复权价（右轴·对数）",
                "axis": "right",
                "color": P["copper"],
                "width": 1.5,
                "dash": "",
                "area": False,
                "digits": 2,
                "signed": False,
                "prefix": "$",
                "suffix": "",
                "values": spy_vals,
            },
        ],
        "regime_by_idx": regimes,
    }


def spec_vix_term(bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> Dict[str, Any]:
    vix_full = _slice_years(bundle.aux["VIX"], eval_ts, 3)
    idx = vix_full.index
    dates = [d.strftime("%Y-%m-%d") for d in idx]

    vix_vals = _to_vals(bundle.aux["VIX"], idx, digits=2)
    ratio_vals = _to_vals(bundle.aux["VIX_VIX3M"], idx, digits=3)

    return {
        "id": "vix_term",
        "title": "隐含波动率 VIX 与期限结构",
        "subtitle": "",
        "caption": (
            "VIX（左轴）反映 30 日隐含波动水平；VIX/VIX3M（右轴）反映近端相对远端的恐慌溢价。"
            "常态 <0.92，突破 1.00 为期限倒挂（触发 G1 护栏）；若 VIX 仍在高位但比值回落至 0.92 下方，通常意味着恐慌峰值正在过去。"
        ),
        "height": 320,
        "default_range": "1Y",
        "ranges": ["3M", "6M", "1Y", "3Y"],
        "dates": dates,
        "left_axis": {"label": "VIX 水平（左轴）", "digits": 1, "signed": False, "log": False, "color": P["navy"]},
        "right_axis": {"label": "VIX / VIX3M（右轴）", "digits": 2, "signed": False, "log": False, "color": P["red"]},
        "bands": [],
        "hlines": [
            {"axis": "right", "y": 1.0, "color": P["red"], "dash": "5,4", "label": "倒挂线 1.00 (G1)"},
        ],
        "series": [
            {
                "key": "VIX",
                "name": "VIX（左轴）",
                "axis": "left",
                "color": P["navy"],
                "width": 1.7,
                "dash": "",
                "area": False,
                "digits": 2,
                "signed": False,
                "prefix": "",
                "suffix": "",
                "values": vix_vals,
            },
            {
                "key": "VIX_VIX3M",
                "name": "VIX / VIX3M（右轴）",
                "axis": "right",
                "color": P["red"],
                "width": 1.55,
                "dash": "",
                "area": False,
                "digits": 3,
                "signed": False,
                "prefix": "",
                "suffix": "",
                "above_ref": 1.0,
                "values": ratio_vals,
            },
        ],
    }


def spec_smh_spy(bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> Dict[str, Any]:
    ratio_all = bundle.aux["SMH_SPY"]
    ma200_all = ratio_all.rolling(200, min_periods=120).mean()
    sub = _slice_years(ratio_all, eval_ts, 3)
    idx = sub.index
    dates = [d.strftime("%Y-%m-%d") for d in idx]

    ratio_vals = _to_vals(ratio_all, idx, digits=4)
    ma200_vals = _to_vals(ma200_all, idx, digits=4)

    return {
        "id": "smh_spy",
        "title": "AI / 半导体相对强弱：SMH / SPY",
        "subtitle": "",
        "caption": (
            "SMH 与 SPY 的价格比值及其 200 日均线。站稳 200 日线上方代表半导体主线跑赢大盘，跌破则说明相对 Alpha 退潮。"
        ),
        "height": 300,
        "default_range": "1Y",
        "ranges": ["3M", "6M", "1Y", "3Y"],
        "dates": dates,
        "left_axis": {"label": "SMH / SPY 比值", "digits": 3, "signed": False, "log": False, "color": P["navy"]},
        "right_axis": None,
        "bands": [],
        "hlines": [],
        "series": [
            {
                "key": "SMH_SPY",
                "name": "SMH / SPY 比值",
                "axis": "left",
                "color": P["teal"],
                "width": 1.85,
                "dash": "",
                "area": False,
                "digits": 4,
                "signed": False,
                "prefix": "",
                "suffix": "",
                "values": ratio_vals,
            },
            {
                "key": "SMH_SPY_MA200",
                "name": "200 日均线",
                "axis": "left",
                "color": P["copper"],
                "width": 1.4,
                "dash": "5,4",
                "area": False,
                "digits": 4,
                "signed": False,
                "prefix": "",
                "suffix": "",
                "values": ma200_vals,
            },
        ],
    }


def spec_netliq_spy(bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> Dict[str, Any]:
    sub = _slice_years(bundle.aux["SPY"], eval_ts, 3)
    idx = sub.index
    dates = [d.strftime("%Y-%m-%d") for d in idx]

    nl_vals = _to_vals(bundle.aux["net_liq_bil"], idx, digits=1)
    spy_vals = _to_vals(bundle.aux["SPY"], idx, digits=2)

    return {
        "id": "netliq_spy",
        "title": "美联储净流动性与 SPY",
        "subtitle": "",
        "caption": (
            "净流动性 = 美联储总资产(WALCL) − 财政部存款(TGA) − 隔夜逆回购(RRP)，单位十亿美元。"
            "重在观察边际方向（4 周与 13 周斜率），上行提供估值缓冲，收缩则放大市场脆弱度。"
        ),
        "height": 320,
        "default_range": "3Y",
        "ranges": ["6M", "1Y", "3Y"],
        "dates": dates,
        "left_axis": {"label": "净流动性 ($B)", "digits": 0, "signed": False, "log": False, "color": P["teal"]},
        "right_axis": {"label": "SPY（右轴）", "digits": 0, "signed": False, "log": False, "color": P["navy"]},
        "bands": [],
        "hlines": [],
        "series": [
            {
                "key": "net_liq_bil",
                "name": "美联储净流动性（左轴，$B）",
                "axis": "left",
                "color": P["teal"],
                "width": 1.65,
                "dash": "",
                "area": False,
                "digits": 1,
                "signed": False,
                "prefix": "$",
                "suffix": "B",
                "values": nl_vals,
            },
            {
                "key": "SPY",
                "name": "SPY（右轴）",
                "axis": "right",
                "color": P["navy"],
                "width": 1.55,
                "dash": "",
                "area": False,
                "digits": 2,
                "signed": False,
                "prefix": "$",
                "suffix": "",
                "values": spy_vals,
            },
        ],
    }


def spec_pfso_cycle(pfso_res: Any, bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> Dict[str, Any]:
    hist = _slice_years(pfso_res.history, eval_ts, 3)
    idx = hist.index
    dates = [d.strftime("%Y-%m-%d") for d in idx]
    spy_vals = _to_vals(bundle.aux["SPY"], idx, digits=2)

    series_defs = [
        ("S", "S · 现实风险压力", P["red"], 1.85, ""),
        ("F", "F · 潜在脆弱性", "#c87a28", 1.75, ""),
        ("O", "O · 潜在机会", P["green"], 1.80, ""),
        ("P", "P · 市场位置", "#24578a", 1.45, "5,3"),
    ]
    series: List[Dict[str, Any]] = [
        {
            "key": "SPY",
            "name": "SPY 复权价（右轴·对数）",
            "axis": "right",
            "color": P["ink"],
            "width": 2.1,
            "dash": "",
            "area": True,
            "digits": 2,
            "signed": False,
            "prefix": "$",
            "suffix": "",
            "values": spy_vals,
        }
    ]
    for key, label, color, lw, dash in series_defs:
        series.append(
            {
                "key": f"pfso_{key}",
                "name": f"{label}（左轴）",
                "axis": "left",
                "color": color,
                "width": lw,
                "dash": dash,
                "area": False,
                "digits": 1,
                "signed": False,
                "prefix": "",
                "suffix": "",
                "values": _to_vals(hist[key], idx, digits=1),
            }
        )

    return {
        "id": "pfso_cycle",
        "title": "逆周期四维评分（P · F · S · O）与 SPY 对照",
        "subtitle": "",
        "caption": (
            "左轴 0–100 分：高位看 F（潜在脆弱性·琥珀色）是否在 P 偏高时背离抬升；"
            "下跌期看 S（现实压力·红色）释放同时 O（潜在机会·绿色）是否率先边际走强。60/75 分别为一/二级预警参考线。"
        ),
        "height": 380,
        "default_range": "1Y",
        "ranges": ["3M", "6M", "1Y", "3Y"],
        "dates": dates,
        "left_axis": {
            "label": "评分 (0–100)",
            "min": 0,
            "max": 100,
            "digits": 0,
            "signed": False,
            "log": False,
            "color": P["navy"],
        },
        "right_axis": {"label": "SPY（对数）", "digits": 0, "signed": False, "log": True, "color": P["ink"]},
        "bands": [
            {"axis": "left", "y0": 75, "y1": 100, "color": P["copper"], "alpha": 0.06},
        ],
        "hlines": [
            {"axis": "left", "y": 75.0, "color": P["red"], "dash": "5,4", "label": "二级确认 75"},
            {"axis": "left", "y": 60.0, "color": P["copper"], "dash": "3,4", "label": "一级观察 60"},
        ],
        "series": series,
    }


def spec_valuation_erp(bundle: IndicatorBundle, eval_ts: pd.Timestamp) -> Optional[Dict[str, Any]]:
    spy_fpe = bundle.aux.get("VAL_SPY_FPE_CHART")
    if spy_fpe is None or spy_fpe.dropna().empty:
        spy_fpe = bundle.aux.get("VAL_SPY_FPE")
    if spy_fpe is None or spy_fpe.dropna().empty:
        return None

    sub = _slice_years(spy_fpe.dropna(), eval_ts, 5)
    if sub.empty:
        return None
    idx = bundle.calendar[(bundle.calendar >= sub.index[0]) & (bundle.calendar <= eval_ts)]
    dates = [d.strftime("%Y-%m-%d") for d in idx]

    qqq_fpe = bundle.aux.get("VAL_QQQ_FPE_CHART", bundle.aux.get("VAL_QQQ_FPE", pd.Series(dtype="float64")))
    smh_fpe = bundle.aux.get("VAL_SMH_FPE_CHART", bundle.aux.get("VAL_SMH_FPE", pd.Series(dtype="float64")))
    spy_erp = bundle.aux.get("VAL_SPY_ERP_CHART", bundle.aux.get("VAL_SPY_ERP", pd.Series(dtype="float64")))

    return {
        "id": "valuation_erp",
        "title": "SPY / QQQ / SMH Forward P/E 与股权风险溢价（ERP）",
        "subtitle": "",
        "caption": (
            "左轴为重建 FY+1 Forward P/E 倍数，右轴（红线）为 SPY Forward ERP = 100 / Forward P/E − 10Y 美债收益率（百分点）。"
            "ERP < 0.5% 属风险溢价极薄区（对利率上行高度脆弱），≥1.5% 属正常风险补偿区间。"
        ),
        "height": 360,
        "default_range": "5Y",
        "ranges": ["6M", "1Y", "3Y", "5Y"],
        "dates": dates,
        "left_axis": {"label": "Forward P/E (x)", "digits": 1, "signed": False, "log": False, "color": P["navy"]},
        "right_axis": {"label": "SPY ERP (百分点)", "digits": 2, "signed": True, "log": False, "color": P["red"]},
        "bands": [
            {"axis": "right", "y0": "min", "y1": 0.5, "color": P["red"], "alpha": 0.055},
        ],
        "hlines": [
            {"axis": "right", "y": 1.5, "color": P["green"], "dash": "4,4", "label": "ERP 正常 1.5%"},
            {"axis": "right", "y": 0.0, "color": P["red"], "dash": "5,4", "label": "ERP 零轴 0.0%"},
        ],
        "series": [
            {
                "key": "SPY_FPE",
                "name": "SPY Forward P/E（左轴）",
                "axis": "left",
                "color": P["navy"],
                "width": 2.0,
                "dash": "",
                "area": False,
                "digits": 2,
                "signed": False,
                "prefix": "",
                "suffix": "x",
                "values": _to_vals(spy_fpe, idx, digits=2),
            },
            {
                "key": "QQQ_FPE",
                "name": "QQQ Forward P/E（左轴）",
                "axis": "left",
                "color": "#24578a",
                "width": 1.55,
                "dash": "5,3",
                "area": False,
                "digits": 2,
                "signed": False,
                "prefix": "",
                "suffix": "x",
                "values": _to_vals(qqq_fpe, idx, digits=2),
            },
            {
                "key": "SMH_FPE",
                "name": "SMH Forward P/E（左轴）",
                "axis": "left",
                "color": P["teal"],
                "width": 1.6,
                "dash": "",
                "area": False,
                "digits": 2,
                "signed": False,
                "prefix": "",
                "suffix": "x",
                "values": _to_vals(smh_fpe, idx, digits=2),
            },
            {
                "key": "SPY_ERP",
                "name": "SPY Forward ERP（右轴）",
                "axis": "right",
                "color": P["red"],
                "width": 1.85,
                "dash": "",
                "area": False,
                "digits": 2,
                "signed": True,
                "prefix": "",
                "suffix": "%",
                "values": _to_vals(spy_erp, idx, digits=2),
            },
        ],
    }


def build_charts(
    scoring_res: ScoringResult,
    bundle: IndicatorBundle,
    pfso_res: Optional[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build interactive chart specifications for all research charts."""
    eval_ts = pd.Timestamp(scoring_res.eval_date)
    specs = {
        "pillars_1y": spec_pillars_spx(scoring_res, bundle, eval_ts),
        "composite_spy": spec_composite_spy(scoring_res, bundle, eval_ts),
        "vix_term": spec_vix_term(bundle, eval_ts),
        "smh_spy": spec_smh_spy(bundle, eval_ts),
        "netliq_spy": spec_netliq_spy(bundle, eval_ts),
    }
    if pfso_res is not None:
        specs["pfso_cycle"] = spec_pfso_cycle(pfso_res, bundle, eval_ts)
    val_spec = spec_valuation_erp(bundle, eval_ts)
    if val_spec is not None:
        specs["valuation_erp"] = val_spec
    return specs
