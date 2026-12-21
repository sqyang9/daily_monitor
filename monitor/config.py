"""Centralized configuration: paths, indicator registry, weights, thresholds, templates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MONITOR_DIR = PROJECT_ROOT / "monitor"
MARKET_CACHE_DIR = MONITOR_DIR / "cache" / "market"
REPORTS_DIR = PROJECT_ROOT / "reports"
STATE_DIR = PROJECT_ROOT / "state"
COMPOSITE_HISTORY_PATH = STATE_DIR / "composite_history.csv"
COMPOSITE_RUNS_PATH = STATE_DIR / "composite_runs.csv"
SIGNALS_LEDGER_PATH = STATE_DIR / "signals_ledger.jsonl"

MODEL_VERSION_TAG = "v2.5-val-lc"

LIQ_ROOT = PROJECT_ROOT / "01_liquidity_monitor"
OPT_ROOT = PROJECT_ROOT / "02_option_risk"
WHALE_ROOT = PROJECT_ROOT / "04_whale_monitor"

MARKET_START_DATE = "2010-01-01"
MARKET_INCREMENTAL_OVERLAP_DAYS = 10

SECTOR_ETFS: List[str] = [
    "XLK",
    "XLF",
    "XLV",
    "XLY",
    "XLP",
    "XLE",
    "XLI",
    "XLB",
    "XLU",
    "XLRE",
    "XLC",
]

BREADTH_INDICES: List[str] = [
    "^GSPC",
    "^NDX",
    "^IXIC",
    "IWM",
]

MARKET_TICKERS: List[str] = [
    "SPY",
    "QQQ",
    "SMH",
    "RSP",
    "IWM",
    "HYG",
    "IEF",
    "^GSPC",
    "^NDX",
    "^IXIC",
    "^VIX",
    "^VIX3M",
    "^VIX9D",
    "^VVIX",
    "^SKEW",
    "DX-Y.NYB",
    "^TNX",
    "USDJPY=X",
    *SECTOR_ETFS,
]


def safe_ticker_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", ticker).strip("_")


# ---------------------------------------------------------------------------
# Pillars & Indicator Registry
# ---------------------------------------------------------------------------

CORE_PILLARS: List[str] = ["L", "V", "C", "T", "M"]

PILLAR_NAMES: Dict[str, str] = {
    "L": "流动性",
    "V": "波动结构",
    "C": "信用",
    "T": "趋势与广度",
    "M": "宏观跨资产",
    "S": "AI/半导体领导力",
}

PILLAR_WEIGHTS: Dict[str, float] = {
    "L": 0.15,
    "V": 0.30,
    "C": 0.20,
    "T": 0.25,
    "M": 0.10,
}

# Standardization parameters
Z_WINDOW = 756
Z_MIN_PERIODS = 504
Z_CLIP = 3.0
MIN_CORE_PILLARS_FOR_COMPOSITE = 4
# Coverage floors (repair batch 1, deep_audit fatal-2; candidate thresholds
# pending endu sign-off): a pillar scores only if >=50% of its indicator
# weight is fresh; the composite requires >=4 scoring pillars AND >=70%
# fresh core-indicator weight, otherwise it reports 数据不足 (None).
PILLAR_MIN_COVERAGE = 0.50
COMPOSITE_MIN_COVERAGE = 0.70

# Ffill limits when aligning to NY trading calendar (SPY index)
DAILY_FFILL_LIMIT = 5
WEEKLY_FFILL_LIMIT = 10


@dataclass(frozen=True)
class IndicatorSpec:
    id: str
    pillar: str
    name_cn: str
    calc_desc: str
    sign: int  # +1 higher is risk-on, -1 higher is risk-off
    weight: float
    max_stale_days: int
    unit: str = ""
    z_window: int = Z_WINDOW
    min_periods: int = Z_MIN_PERIODS
    guide_cn: str = ""


INDICATORS: List[IndicatorSpec] = [
    # L: 流动性 (0.15)
    IndicatorSpec("L1", "L", "净流动性13周变化", "lsi.net_liq_bil 63日变动率", +1, 1.0, 12, "%", guide_cn="美联储总资产扣减TGA与RRP后的13周增幅；为正代表美元流动性净投放（利多），转负代表净回笼（利空）。"),
    IndicatorSpec("L2", "L", "LSI流动性水平", "lsi.LSI 综合流动性指数", +1, 1.0, 12, "z", guide_cn="综合资产负债表与货币市场状态的标准化水平；高于0偏宽松，低于0偏紧缩，反映估值扩张的宏观水温。"),
    IndicatorSpec("L3", "L", "准备金13周变化", "reserves 63日变动率", +1, 0.5, 12, "%", guide_cn="商业银行在美联储的准备金余额13周变化；持续下行往往预示银行体系缓冲变薄、易引发融资波动。"),
    IndicatorSpec("L4", "L", "资金面压力", "(SOFR-IORB)*100 20日均值(bp)", -1, 0.5, 7, "bp", guide_cn="隔夜担保融资利率高于准备金利率的基点数；数值抬升（尤其>5bp）说明回购市场资金紧张（负向指标）。"),
    # V: 波动结构 (0.30)
    IndicatorSpec("V1", "V", "VIX水平", "log(^VIX)", -1, 1.0, 4, "pt", guide_cn="标普500未来30日隐含波动率（取对数标准化）；越高代表市场恐慌定价越重（负向指标）。"),
    IndicatorSpec("V2", "V", "波动期限结构", "^VIX / ^VIX3M", -1, 1.5, 4, "x", guide_cn="1个月与3个月隐含波动率之比；常态<0.92，>1.00为期限倒挂，说明近端危机定价超过远端（触发G1护栏）。"),
    IndicatorSpec("V3", "V", "短端恐慌比", "^VIX9D / ^VIX", -1, 0.5, 4, "x", guide_cn="9日超短端波动与30日VIX之比；>1.0说明事件性/日内急跌恐慌高度集中于当下，常对应短期压力峰值。"),
    IndicatorSpec("V4", "V", "VVIX波动之波动", "^VVIX 水平", -1, 0.5, 4, "pt", guide_cn="VIX期权自身的隐含波动率；>100提示机构正在抢购尾部看涨期权，防范VIX本身剧烈飙升。"),
    IndicatorSpec("V5", "V", "波动风险溢价", "^VIX - SPY 20日年化实现波动率", +1, 1.0, 4, "pt", guide_cn="隐含波动减去已实现波动；温和为正属正常保险溢价，转负意味着实际剧震已超过期权预期（风险失控）。"),
    IndicatorSpec("V6", "V", "尾部偏度SKEW", "^SKEW 水平", -1, 0.25, 4, "pt", guide_cn="深度虚值看跌期权相对平值期权的贵贱；>145代表左尾黑天鹅保险需求高企，但权重较低仅作辅助。"),
    IndicatorSpec("V7", "V", "做市商Gamma(GEX)", "opt_panel.gex (超7天自动排除)", +1, 0.75, 7, "B", guide_cn="期权做市商净Gamma敞口（十亿美元）；高位正GEX抑制日内振幅，低位或转负时做市商追涨杀跌放大波动。"),
    # C: 信用 (0.20)
    IndicatorSpec("C1", "C", "高收益信用63日", "log(HYG/IEF) 63日变化", +1, 1.0, 4, "%", guide_cn="高收益债ETF相对中期国债的3个月超额表现；走强代表信用风险偏好稳健，转负且大盘破200日线触发G2护栏。"),
    IndicatorSpec("C2", "C", "高收益信用20日", "log(HYG/IEF) 20日变化", +1, 1.0, 4, "%", guide_cn="高收益债相对国债的近1个月动量；比63日更灵敏，用于捕捉信用利差刚刚开始走阔的早期拐点。"),
    IndicatorSpec("C3", "C", "HY OAS 20日变化", "hy_oas 20日差分(bp)", -1, 0.75, 7, "bp", min_periods=250, guide_cn="美国高收益企业债期权调整利差20日变动（基点）；快速走阔（正值扩大）是典型的信用紧缩警报（负向指标）。"),
    # T: 趋势与广度 (0.25)
    IndicatorSpec("T1", "T", "SPY偏离200日线", "(SPY / 200DMA - 1)*100", +1, 1.0, 4, "%", guide_cn="大盘相对长期牛熊分界线（200日均线）的乖离率；站稳上方属多头趋势，跌破后下行波动显著放大。"),
    IndicatorSpec("T2", "T", "SPY 63日动量", "SPY 63日涨跌幅", +1, 0.75, 4, "%", guide_cn="标普500近一个季度（63个交易日）累计收益；刻画1周–3个月周期的中期价格惯性。"),
    IndicatorSpec("T3", "T", "11行业均线广度", "11个标普行业ETF站上MA50与MA100的平均占比", +1, 1.25, 4, "%", guide_cn="衡量美国11个一级行业中站上50/100日均线的比例；直接度量全市场真实扩散度，不受权重科技股单边下跌制造的假广度干扰。"),
    IndicatorSpec("T4", "T", "四大指数均线广度", "SPX/NDX/IXIC/IWM 站上MA20/50/100的综合占比", +1, 1.0, 4, "%", guide_cn="考察标普、纳指100、纳综与罗素2000分别站上20/50/100日线的比例（共12项），反映大中小盘与科技股是否同步处于多头结构。"),
    IndicatorSpec("T5", "T", "SPY距52周高点回撤", "(SPY / 252日高点 - 1)*100", +1, 0.5, 4, "%", guide_cn="当前大盘距离过去一年最高点的回撤幅度（≤0%）；越接近0%趋势越健康，回撤加深压低趋势分。"),
    # M: 宏观/跨资产 (0.10)
    IndicatorSpec("M1", "M", "美元兑日元21日变化", "USDJPY 21日变动率(急跌=套息平仓)", +1, 1.0, 5, "%", guide_cn="美元兑日元近1个月涨跌幅；急跌（日元快速升值，如<-3%）代表全球日元套息交易去杠杆，对风险资产形成抽血。"),
    IndicatorSpec("M2", "M", "美元指数21日变化", "DXY 21日变动率", -1, 1.0, 5, "%", guide_cn="美元指数近1个月变化；美元快速走强等同于全球金融条件收紧，通常压制美股跨国企业盈利与估值（负向指标）。"),
    IndicatorSpec("M3", "M", "10年美债收益率21日变化", "^TNX 21日差分(百分点)", -1, 1.0, 5, "pt", guide_cn="美国10年期国债收益率近1个月升降幅度（百分点）；利率短期急升会直接冲击高久期成长股估值（负向指标）。"),
    # S: AI/半导体领导力 (不进综合分，单独输出倾斜)
    IndicatorSpec("S1", "S", "半导体相对强弱63日", "log(SMH/SPY) 63日变化", +1, 1.0, 4, "%", guide_cn="半导体ETF相对标普500的3个月超额收益；衡量AI硬件主线是否仍具备显著领涨Alpha。"),
    IndicatorSpec("S2", "S", "SMH偏离200日线", "(SMH / 200DMA - 1)*100", +1, 1.0, 4, "%", guide_cn="半导体板块相对自身200日均线的位置；判断板块自身是否处于健康上升趋势。"),
    IndicatorSpec("S3", "S", "纳指相对强弱63日", "log(QQQ/SPY) 63日变化", +1, 0.5, 4, "%", guide_cn="纳斯达克100相对标普500的3个月表现；验证科技成长大盘与半导体是否同步共振。"),
    IndicatorSpec("S4", "S", "SMH 20日实现波动", "SMH 20日年化实现波动率(%)", -1, 0.5, 4, "%", guide_cn="半导体板块近20日年化已实现波动率；波动率过高意味着板块进入高振幅出清期，应降低仓位弹性（负向指标）。"),
]

INDICATOR_BY_ID: Dict[str, IndicatorSpec] = {spec.id: spec for spec in INDICATORS}
CORE_INDICATORS: List[IndicatorSpec] = [spec for spec in INDICATORS if spec.pillar in CORE_PILLARS]
AI_INDICATORS: List[IndicatorSpec] = [spec for spec in INDICATORS if spec.pillar == "S"]

# ---------------------------------------------------------------------------
# Regimes, Guardrails, Confidence & Action Mapping
# ---------------------------------------------------------------------------

REGIME_ORDER: List[str] = ["防守", "谨慎", "中性", "偏多", "进攻"]
REGIME_RANK: Dict[str, int] = {r: i for i, r in enumerate(REGIME_ORDER)}

REGIME_THRESHOLDS: List[Tuple[float, str]] = [
    (0.75, "进攻"),
    (0.25, "偏多"),
    (-0.25, "中性"),
    (-0.75, "谨慎"),
]
REGIME_DEFAULT_LOW = "防守"

CONFIDENCE_HIGH = 0.85
CONFIDENCE_MEDIUM = 0.65

# Repair batch 2 (deep_audit): Beta/hedge mechanical mapping retired.
# It double-de-risked and ran against the system's own regime buckets
# (defensive bucket had the best forward 63d median). The monitor now
# speaks risk-budget language only; BETA_RANGE/HEDGE_RANGE below are kept
# for backward compatibility and must not be rendered as instructions.
RISK_BUDGET_LANGUAGE: Dict[str, str] = {
    "进攻": "风险预算可正常使用；新开仓门槛常规，仍盯触发器防高位钝化",
    "偏多": "风险预算常规偏积极；加仓需个股信号确认，不因环境顺风放大单笔风险",
    "中性": "风险预算中性；新开仓门槛常规，单笔风险不放大",
    "谨慎": "风险预算收紧：抬高新开仓门槛、压低单笔风险预算、克制浮盈加仓；不作机械减仓指令",
    "防守": "风险预算显著收紧：新开仓从严、单笔风险预算压至低位、暂停浮盈加仓；低位不追空，分批节奏看反弹确认",
}

# Publication lags in NY trading days (deep_audit fatal-1). A series value
# dated t only becomes usable at t+lag: H.4.1 Wednesday levels publish
# Thursday afternoon; NFCI weekly publishes the following Wednesday;
# OAS/SOFR/rates publish next day; GEX is post-close.
RELEASE_LAG_TRADING_DAYS: Dict[str, int] = {
    "net_liq_bil": 1, "LSI": 1, "reserves": 1,
    "sofr": 1, "iorb": 1, "hy_oas": 1, "ig_oas": 1, "ccc_oas": 1,
    "bb_oas": 1, "baa10y": 1, "aaa10y": 1,
    "dgs10": 1, "dfii10": 1, "t10y2y": 1,
    "nfci": 3, "gex": 1,
}

# Valuation anchor freshness gate (calendar days). Older anchors are
# flagged stale and excluded from "current" display values.
VALUATION_ANCHOR_MAX_AGE_DAYS = 45

BETA_RANGE: Dict[str, str] = {
    "进攻": "1.00–1.20",
    "偏多": "0.85–1.00",
    "中性": "0.65–0.85",
    "谨慎": "0.45–0.65",
    "防守": "0.25–0.45",
}

HEDGE_RANGE: Dict[str, str] = {
    "进攻": "0–10%",
    "偏多": "10–20%",
    "中性": "20–35%",
    "谨慎": "35–50%",
    "防守": "50–70%",
}

AI_TILT_OVERWEIGHT_THRESHOLD = 0.5
AI_TILT_UNDERWEIGHT_THRESHOLD = -0.5

# Evidence parameters
FWD_HORIZONS: List[int] = [5, 21, 63]
ANALOG_EXCLUDE_RECENT_DAYS = 126
ANALOG_MIN_SPACING_DAYS = 21
ANALOG_TOP_K = 15
IC_STEP_DAYS = 21
IC_RECENT_WINDOW = 756

# ---------------------------------------------------------------------------
# Phase 1 & Phase 2: P/F/S/O Engines, Bidirectional Alerts & Validation
# ---------------------------------------------------------------------------

PFSO_Z_WINDOW = 756
PFSO_MIN_PERIODS = 252
PFSO_STRESS_Z_SCALE = 0.65  # maps ±0.75 regime cutoffs to ~12 / 88 on 0-100 scale

# Position (P) dual sub-items & gates for Fragility (F) and Opportunity (O)
PFSO_PRICE_POS_WEIGHT = 0.65
PFSO_VAL_POS_WEIGHT = 0.35
PFSO_OPP_EMA_SPAN = 8
PFSO_OPP_CONFIRM_DAYS = 3

PFSO_HIGH_GATE_FLOOR = 25.0
PFSO_HIGH_GATE_SPAN = 45.0
PFSO_HIGH_GATE_MIN_WEIGHT = 0.20

PFSO_LOW_GATE_CEIL = 65.0
PFSO_LOW_GATE_SPAN = 35.0

# 2-Level Bidirectional Alert Thresholds (kept parsimonious to avoid overfitting)
RISK_ALERT_L1_MIN_P = 55.0
RISK_ALERT_L1_MIN_F = 65.0
RISK_ALERT_L2_MIN_P = 60.0
RISK_ALERT_L2_MIN_F = 75.0
RISK_ALERT_L2_MIN_CHANNELS = 2
RISK_ALERT_CHANNEL_Z = 0.50

OPP_ALERT_L1_MAX_P = 42.0
OPP_ALERT_L1_MIN_O = 60.0
OPP_ALERT_L2_MAX_P = 35.0
OPP_ALERT_L2_MIN_O = 75.0

# Validation parameters (fixed pre-evaluation)
VAL_SIGNAL_COOLDOWN_DAYS = 21
VAL_DRAWDOWN_MOD_THRESH = -0.05
VAL_DRAWDOWN_SEVERE_THRESH = -0.10
VAL_OPP_HORIZONS: List[int] = [21, 63, 126]
VAL_BOOTSTRAP_BLOCKS = 200
VAL_BOOTSTRAP_BLOCK_LEN = 21

# ---------------------------------------------------------------------------
# Pillar Narrative Templates (positive / negative)
# ---------------------------------------------------------------------------

PILLAR_TEMPLATES: Dict[str, Dict[str, str]] = {
    "L": {
        "pos": "净流动性13周变动 {l1}，LSI处于 {l2}，银行准备金与资金面偏宽松，为风险资产提供边际缓冲。",
        "neg": "净流动性13周变动 {l1}，LSI处于 {l2}，资金面压力 {l4}，流动性边际收紧制约估值扩张。",
    },
    "V": {
        "pos": "隐含波动率处于3年 {vix_pct} 分位，期限结构 VIX/VIX3M={v2}（正斜率），波动风险溢价 {v5}，期权定价平稳。",
        "neg": "隐含波动处于3年 {vix_pct} 分位，期限结构 VIX/VIX3M={v2}（>1为倒挂），VVIX={v4}，市场正在为近端尾部风险付费。",
    },
    "C": {
        "pos": "高收益信用代理 HYG/IEF 63日变动 {c1}、20日变动 {c2}，信用利差稳定，未见系统性再定价迹象。",
        "neg": "高收益信用代理 HYG/IEF 63日变动 {c1}、20日变动 {c2}（HY OAS 20日变动 {c3}），信用端走弱提示风险偏好收缩。",
    },
    "T": {
        "pos": "SPY 位于200日线 {t1}，63日动量 {t2}，11行业均线广度 {t3}、四大指数自身均线达标 {t4}，趋势与真实广度共振向上。",
        "neg": "SPY 相对200日线 {t1}，63日动量 {t2}，11行业均线广度 {t3}、四大指数自身均线达标 {t4}，价格结构与市场广度同步承压。",
    },
    "M": {
        "pos": "美元兑日元21日变动 {m1}，美元指数 {m2}，10年美债收益率变动 {m3}，跨资产金融条件温和。",
        "neg": "美元兑日元21日变动 {m1}，美元指数 {m2}，10年美债收益率变动 {m3}，跨资产压力（利率/美元/套息平仓）抬升。",
    },
}

# Editorial chart palette
PALETTE: Dict[str, str] = {
    "paper": "#f6f1e7",
    "ink": "#14202b",
    "muted": "#5c6b78",
    "navy": "#173549",
    "copper": "#b56d39",
    "teal": "#1d7a74",
    "red": "#b4282f",
    "green": "#1a7a4a",
    "grid": "#d8d0c2",
}
