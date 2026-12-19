# 项目记忆：01_监控系统（市场状态 · 客观参考 v2）

> 本文档用于沉淀本项目的定位边界、架构设计、关键技术决策、运行运维与已知踩坑，供后续维护或任何新会话快速接手。

---

## 1. 项目定位与核心边界

- **定位**：主观定量交易中的**客观市场监测层**（市场水温、流动性水温、期权潜在波动、信用与跨资产环境、成分股广度、国会议员巨鲸动向）。
- **服务对象与周期**：美股指数/ETF（SPY / QQQ / SMH）与 AI/半导体方向，1 周 – 3 个月中期视角。
- **明确不做的事（边界）**：
  - 不做组合管理、持仓 Beta 测算或主观交易决策台账；
  - 不做个股买卖推荐（AI/半导体倾斜仅停留在板块层面）；
  - 已放弃 LPPL 拟合（`03_LPPL` 已归档）与旧综合层（`00_risk_regime` 已归档）；
  - 国会议员交易（`04_whale_monitor`）仅作附录事件栏展示，**不参与主评分**（样本稀疏且有最高 45 天法定披露滞后）；
  - 不生成 PDF / zip 打包 / 多套重复看板，只保留**单文件离线交互式 HTML 报告 + 一页 Markdown 简报 + `snapshot.json`**。

---

## 2. 当前架构与核心模块（`monitor/`）

全量在线刷新耗时约 **25 秒**，离线重跑约 **0.3 秒**，零外部 JS/CDN 依赖，零第三方 Python 额外依赖（仅用系统 Homebrew Python 3.13 自带的 `pandas / numpy / scipy / yfinance / requests` 与标准库）。

| 模块 | 职责 | 缓存 / 输出 |
|---|---|---|
| `monitor/config.py` | 唯一参数中枢：29 只行情代码、26 项指标注册表（含中文读法 `guide_cn`）、支柱权重、状态阈值、护栏与模板 | — |
| `monitor/market.py` | yfinance 增量拉取 29 只核心行情与 11 个标普一级行业 ETF（2010 至今），合并 CBOE 缓存 | `monitor/cache/market/*.csv` |
| `monitor/fred.py` | 直连 FRED API 拉取 16 个流动性/利率/细分信用/NFCI 序列（含 1990 起长周期序列）并计算净流动性与 LSI | `monitor/cache/fred/*.csv` |
| `monitor/valuation.py` | 原生重建 SPY/QQQ/SMH/IWM 无前视 Forward P/E、63d 隐含 EPS 修正、Forward ERP 及 1990 起 Shiller CAPE | `monitor/data/valuation/`、`monitor/cache/valuation/` |
| `monitor/gex.py` | 通过 Playwright 无头点击 SqueezeMetrics 页面右侧 `#fileRequest`（CSV）抓取 DIX/GEX；当日新鲜时自动跳过 | `monitor/cache/gex/sqzme_dix_gex.csv` |
| `monitor/breadth.py` | 拉取 SPX(502) / NDX(101) / IXIC(3,390) / IWM-RUT(1,896) 全部成分股站上 MA20/50/100 占比 | `monitor/cache/breadth/constituent_latest.json`、`state/constituent_breadth_history.csv` |
| `monitor/ingest.py` | 统一组装原生 FRED/GEX/广度数据，按需调用轻量 `04_whale_monitor` 读取近 30 天 sqlite 披露记录 | — |
| `monitor/indicators.py` | 对齐纽约交易日（SPY 日历），计算 22 项核心指标 + 4 项 AI 指标，并逐日追踪底层真实观测日期 | — |
| `monitor/scoring.py` | 无前视 756 日滚动 z 分数（±3 截断）、按自然日剔除过期指标、五支柱加权、周期相位（Phase）、向下护栏（G1–G3）与置信度 | — |
| `monitor/evidence.py` | 前瞻收益（5/21/63d + mdd63）、按 `regime_raw` 分桶、按周期相位拆解、五支柱欧氏历史类比、非重叠 Spearman IC | — |
| `monitor/narrative.py` | 确定性中文一句话结论、周期相位解读、Top 3 核心判断、近 5 日边际变化、反方证据、6 项客观触发器 | — |
| `monitor/charts.py` | 生成 5 张交互式图表 JSON 规格（含 3 年历史与动态自适应 Y 轴量程） | — |
| `monitor/report.py` | 渲染完全离线交互式 HTML（内嵌原生 SVG+JS 引擎：悬浮十字准星、图例点击开关、`3M–3Y` 缩放）+ `brief.md` + `snapshot.json` + 每日归档与索引 | `reports/latest.html`、`reports/daily/market_monitor_YYYY-MM-DD.html`、`reports/index.html`、`state/composite_history.csv` |
| `monitor/mailer.py` | SMTP SSL/STARTTLS 发信，正文为简报 MD，附带当日 HTML 与 MD 附件 | 读取 `.env.email` |
| `monitor/ledger.py` | Git+配置 SHA-256 版本指纹、只追加运行台账与不可覆盖预警信号证伪台账 | `state/composite_runs.csv`、`state/signals_ledger.jsonl` |
| `monitor/pfso.py` | 逆周期四维评分（P 位置门控 · F 残差脆弱性 · S 现实压力 · O 纯边际修复机会）与两级双向预警 | — |
| `monitor/validation.py` | 21 日冷却独立事件有效性检验、条件概率提升倍数（分块 Bootstrap）与 2015–2026 历史周期回放 | — |
| `monitor/report_v2_sections.py` | P/F/S/O 卡片、历史检验表与证伪台账的同版式 HTML/MD 递补渲染组件 | — |
| `monitor/run.py` | CLI 主入口（`--asof-date / --skip-modules / --offline / --no-open / --send-email`） | — |

---

## 3. 核心建模逻辑与关键设计决策

1. **五大核心支柱权重**：波动结构 `V (30%)` · 趋势与广度 `T (25%)` · 信用 `C (20%)` · 流动性 `L (15%)` · 宏观跨资产 `M (10%)`。AI/半导体组 `S` 独立计算，不进综合分。
2. **严格无前视 + 过期自动剔除**：滚动 z 分数只用截至当日数据；逐指标按自然日核对原始观测日（日频 4–7 天，周频 12 天，GEX 7 天），超限当日直接排除并降低置信度（`<65%` 时向中性收敛一档）。
3. **单向向下护栏（只压不抬）**：
   - `G1`：`VIX/VIX3M > 1.0`（倒挂）→ 上限压至「谨慎」；
   - `G2`：`SPY < 200DMA` 且 `HYG/IEF 63d < 0` → 上限压至「中性」；
   - `G3`：至少两个核心支柱 `≤ -1.0` → 上限压至「谨慎」。
4. **水平 × 周期相位（解决底部滞后问题）**：
   - 低位（`≤ -0.25`）拆分为「**低位恶化**」（下行扩散，回撤最深）与「**低位修复**」（近 5 日回升 `> +0.15` 且距 20 日低点反弹 `≥ +0.25`，提示恐慌峰值大概率已过、不宜追空或高价追买保护）；
   - 中高位快速回落（近 5 日 `≤ -0.20`）提前标记「**高位转弱**」。
5. **消除「假广度」盲区**：
   - 旧版用 `RSP/SPY` 做广度代理，在科技权重股补跌时会出现被动拉高（`z = +2.19` 假多头信号）。
   - 已升级为 **T3（11 个标普行业 ETF 站上 MA50/MA100 均比）+ T4（SPX/NDX/IXIC/IWM 站上 MA20/50/100 占比）**，并单独展示 **SPX / NDX / IXIC / IWM 全部 5,889 只成分股均线广度矩阵**。

---

## 4. 运维、密钥与定时调度

- **常用命令**：
  - 双击一键运行：`一键监控.command`（或 `./run_monitor.command`）
  - 命令行全量运行：`python3 -m monitor.run`
  - 离线快速重跑：`python3 -m monitor.run --offline --no-open`
  - 单元测试：`python3 -m unittest discover -s monitor/tests -v`（14 项纯离线合成数据测试）
  - 测试发信：`python3 -m monitor.mailer --test`
- **定时任务（macOS `launchd`）**：
  - 配置文件：`scripts/trading_monitor.weekday12.plist.example`（将 `__PROJECT_ROOT__` 替换为实际目录后安装至 `~/Library/LaunchAgents/`）
  - 调度时间：**每周一至周五 北京时间 12:00**（若休眠，唤醒后自动补跑）
  - 执行脚本：`scripts/run_scheduled_monitor.sh`（自动探测 Homebrew Python 与 `$HOME/.nvm` Node `PATH`）
  - 运行日志：`logs/scheduled_*.log`、`logs/launchd_stdout.log`、`logs/launchd_stderr.log`
  - 停用命令：`launchctl bootout gui/$(id -u)/com.example.daily_monitor.weekday12`
- **本地密钥文件（均已加入 `.gitignore`，切勿提交）**：
  - `01_liquidity_monitor/.env`（存 `FRED_API_KEY`，`monitor/fred.py` 会自动读取并去除首尾引号）
  - `.env.email`（权限 `600`，存 `SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASS / EMAIL_FROM / EMAIL_TO`）

---

## 5. 已知踩坑备忘

- **SqueezeMetrics GEX 抓取**：网页右侧下载按钮为 `<span class="toggle" id="fileRequest">CSV</span>`；旧脚本先匹配弹窗内隐藏 PDF 链接且未给 `waitForEvent("download")` 挂 `.catch()` 导致 Node 崩溃，修复版脚本已内置于 `monitor/scripts/fetch_sqzme_browser.js`。
- **FRED `HY OAS`（`BAMLH0A0HYM2`）**：FRED API 对免费 key 返回近约 3 年数据（2023-12 起），因此 `C3` 的 `min_periods` 保持为 `250`。
- **历史旧文件**：`00_risk_regime`、`03_LPPL` 及 29 份 v1 规格文档已安全移至 `archive/`，`integration/` 保留历史记录，均未删除且已排除出 Git。
