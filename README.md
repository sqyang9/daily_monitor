# 市场风险与机会监控系统（daily_monitor · v2.5）

面向**美股指数/ETF（SPY / QQQ / SMH）与 AI/半导体方向**、**1 周至 3 个月**配置周期的客观量化监测与逆周期风险/机会研究框架。系统输出单文件离线交互式 HTML 报告、一页式 Markdown 简报、结构化 JSON 快照，并内置版本指纹与不可覆盖信号证伪台账。

> **免责声明**：本项目仅用于客观市场状态研究与量化证据归档，不构成投资建议。

## 系统架构

```mermaid
flowchart LR
  subgraph 原生数据源 monitor/
    YF[market.py<br/>yfinance + Yahoo v8 29只行情与11行业ETF]
    FR[fred.py<br/>FRED API 16项流动性/利率/细分信用/NFCI]
    VL[valuation.py<br/>Forward P/E · ERP · 隐含EPS · Shiller CAPE]
    GX[gex.py + scripts/<br/>SqueezeMetrics CSV GEX]
    BR[breadth.py<br/>SPX/NDX/IXIC/IWM 成分股均线广度]
  end

  subgraph 核心引擎 monitor/
    IND[indicators.py<br/>纽约交易日对齐 & 观测日新鲜度追踪]
    SCR[scoring.py<br/>无前视756日滚动z · 五支柱 · 相位 · 护栏]
    PFSO[pfso.py<br/>逆周期四维 P/F/S/O · EMA降噪 · 信用/盈利否决]
    VAL[validation.py<br/>21日冷却回测 · 消融检验 · 1999–2026回放]
    LDG[ledger.py<br/>Git+参数指纹 · 只追加审计与证伪台账]
    EV[evidence.py + narrative.py<br/>分桶收益 · 类比 · IC · 触发器]
    PLT[charts.py + report.py<br/>7张离线交互式SVG图 · HTML/简报/邮件]
  end

  YF & FR & VL & GX & BR --> IND --> SCR --> PFSO
  PFSO --> VAL & LDG
  SCR --> EV & NAR[narrative.py] & PLT
  VAL & LDG & EV & NAR --> PLT
```

## 快速复现

### 1. 环境准备（Python 3.11+，推荐 3.13）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 在 .env 中填入免费申请的 FRED_API_KEY：
# https://fred.stlouisfed.org/docs/api/api_key.html
```

可选配置：
- **邮件推送**：`cp .env.email.example .env.email`，填入 SMTP 授权码与收件人（`--send-email` 时启用）。
- **SqueezeMetrics GEX 自动抓取**（可选）：需 Node.js 及全局/本地安装 `playwright` 与 Chromium（`npx playwright install chromium`）；未安装时系统自动将 `V7`（GEX）标记缺失并降级置信度，不影响主流程运行。

### 3. 运行测试与监控管道

```bash
# 运行全部离线单元测试（纯合成数据，无需联网）
python3 -m unittest discover -s monitor/tests -v

# 首次完整在线运行（自动拉取行情、FRED、估值锚点、成分股广度并生成报告）
python3 -m monitor.run --no-open

# 离线快速重跑（仅读取本地缓存）
python3 -m monitor.run --offline --no-open

# 发送邮件（需配置 .env.email）
python3 -m monitor.run --no-open --send-email
```

### 4. macOS 定时任务（可选）

将 [scripts/trading_monitor.weekday12.plist.example](scripts/trading_monitor.weekday12.plist.example) 中的 `__PROJECT_ROOT__` 替换为实际项目路径，并复制到 `~/Library/LaunchAgents/` 后执行 `launchctl bootstrap gui/$(id -u) <plist>`。

## 五大核心支柱与逆周期四维评分

| 维度 | 说明 |
|---|---|
| **流动性（L · 15%）** | 净流动性 13w、LSI、银行准备金 13w、SOFR-IORB |
| **波动结构（V · 30%）** | VIX、VIX/VIX3M、VIX9D/VIX、VVIX、VRP、SKEW、GEX（超 7 天自动排除） |
| **信用（C · 20%）** | HYG/IEF 63d/20d、HY OAS 20d |
| **趋势与广度（T · 25%）** | SPY/200DMA、63d 动量、11 行业 MA50/100 广度、四大指数自身均线达标、52w 回撤 |
| **宏观跨资产（M · 10%）** | USDJPY 21d、DXY 21d、10Y 美债 21d |
| **AI/半导体（S · 独立）** | SMH/SPY、SMH/200DMA、QQQ/SPY、SMH 实现波动（不进综合分） |
| **P / F / S / O（0–100）** | `P`（价格+基本面估值双子项门控）· `F`（高位估值/信用/广度/NFCI 残差背离）· `S`（五支柱现实压力映射）· `O`（EMA 降噪 + 3 日确认的纯边际修复，含信用/盈利双否决） |

## 关键输出位置

- `reports/latest.html`：最新完整离线交互式研究报告（内嵌 7 张 SVG 交互图，支持 `3M–5Y` 切换与悬浮读数）。
- `reports/daily/market_monitor_<YYYY-MM-DD>.html` & `reports/<YYYY-MM-DD>/report.html`：每日独立归档。
- `reports/index.html`：历史报告索引页。
- `reports/latest_brief.md`：一页式 Markdown 简报。
- `reports/<YYYY-MM-DD>/snapshot.json`：结构化快照。
- `state/composite_runs.csv`：按 `run_id` 只追加的运行审计台账。
- `state/signals_ledger.jsonl`：只追加、不可事后覆盖的预警信号与自动证伪台账。

## 调整参数与口径

所有路径、指标注册表、权重、阈值与护栏均集中定义在 [monitor/config.py](monitor/config.py)。修改后运行 `python3 -m unittest discover -s monitor/tests -v` 验证即可。
