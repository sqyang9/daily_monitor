# 开发与迭代日志（CHANGELOG）

## 2026-12-10 — v2.5 接入远期估值与 ERP、细分信用/NFCI、1999–2026 长周期回放与 O 分降噪（阶段 3）
- **版本回退保障**：保留 `backups/20261210_v2.4_pre_valuation/` 完整快照（以及更早的 `v2.3-stable` 一键回退脚本）。
- **整合 `05_forwardPE跟踪` 与 `06_forward_pe_ERP-valuation`（`monitor/valuation.py`）**：
  - 将 SPY / QQQ / SMH / IWM / IGV / XLK 历史 Forward P/E 锚点与观测日志内聚至 `monitor/data/valuation/`，支持 SSGA 官方 SPY FY1 P/E 与成分股加权调和 Forward P/E 在线增量刷新；
  - 严格按无前视结转隐含 EPS 重建每日 Forward P/E、63 日隐含 Forward EPS 修正率、名义与实际股权风险溢价（`Forward ERP = 100/FPE − DGS10`、`Real ERP = 100/FPE − DFII10`），并构建 1990 至今月度滞后无前视的日频 Shiller CAPE 与超额席勒收益率（ECY）。
- **接入 FRED 高价值前瞻序列（`monitor/fred.py`、`indicators.py`）**：
  - 新增 `DGS10`（10Y 美债）、`DFII10`（10Y 实际利率）、`T10Y2Y`（期限利差）、`NFCI`（芝加哥联储金融条件指数）、`BAA10Y / AAA10Y`（Moody's 信用与等级利差，1990 起）、`IG OAS` 及 `CCC / BB OAS`（高收益内部质量利差）。
- **P/F/S/O 精细升级、O 分降噪与台账失效闭环（`monitor/pfso.py`、`ledger.py`）**：
  - `P` 拆分为「价格位置子项」与「基本面估值子项」独立列示；`F` 引入低 ERP 利率压缩与盈利滞后背离（2013 至今 ≥10% 大级别回撤跌前捕获率升至 `5/7`，新增捕获 2021 Q4 顶部）；
  - `O` 实施 8 日因果 EMA 平滑 + 近期恐慌压力门槛 + 3 日持续确认 + 信用/盈利双否决，近 5 日平均跳动幅度下降 **47%**；
  - 台账评估器自动检测信号发出后的信用否决、盈利下修否决与期限深度倒挂，实时联动改判为「条件失效」（如 2026-12-07 机会观察信号在 12-09/10 信用走阔后自动标记为 `条件失效（信用走阔否决）`）。
- **解锁 1999–2026 长周期回放与消融检验（`monitor/validation.py`、`charts.py`、`report_v2_sections.py`）**：
  - 新增 **2000–2002 互联网泡沫**（`1999-12-22` 提前 3 个月触发二级结构背离）与 **2007–2009 全球金融危机**（`2007-05-14` 提前 5 个月触发二级结构背离）因果回放；新增 5 年期 `SPY / QQQ / SMH Forward P/E 与 ERP` 交互图表及 `v2.4 → v2.5` 消融对照条；离线单元测试扩充至 **27 项**。

## 2026-12-09 — v2.4 逆周期 P/F/S/O 双引擎、有效性检验与不可覆盖信号台账（阶段 0–2）
- **版本回退保障**：保留 `v2.3-stable` Git 标签、`backup/v2.3-stable` 分支与 `backups/20261208_v2.3_pre_pfso/restore_v2.3.sh` 一键回退快照。
- **阶段 0（不可覆盖留痕与版本指纹，`monitor/ledger.py`）**：
  - 自动生成 Git 提交 + 参数配置 SHA-256 指纹（`version_id`）；
  - 新增按 `run_id` 只追加的运行审计表 `state/composite_runs.csv`（保留原 `state/composite_history.csv` 向后兼容）；
  - 新增只追加、不可事后篡改的预警信号台账 `state/signals_ledger.jsonl`（区分 `live` 实时留痕与 `backfill` 历史回放种子，支持动态事后收益、最大不利变动与命中/过早/证伪判定）。
- **阶段 2（因果 P/F/S/O 四维引擎与两级双向预警，`monitor/pfso.py`）**：
  - 基于既有 22 项指标构建 `P`（价格与广度位置门控）、`S`（五支柱综合分映射现实路径压力）、`F`（高位门控下信用/广度/流动性/低波尾部四项等权残差背离）、`O`（低位开关下恐慌回落与信用/流动性/广度纯边际修复，含信用恶化否决），消除与 `P` 的重复计算。
- **阶段 1（历史有效性检验与周期回放，`monitor/validation.py`）**：
  - 按 21 日冷却期去重独立信号事件，对照同高位/同低位未触发条件基准检验回撤命中率、误报率、漏报率、相对 -5% 破位领先天数、概率提升倍数（含分块 Bootstrap 区间）及 2015–2026 七段历史周期回放。
- **同版式报告递补（`monitor/report_v2_sections.py`、`charts.py`、`report.py`）**：
  - 在不改变原有首屏、五大支柱、定时发信与运行入口的前提下，向 HTML 报告、一页简报与 `snapshot.json` 递补 P/F/S/O 评估卡片、四维交互图、有效性检验表及「历史预警与证伪记录」专区；离线单元测试扩充至 23 项。

## 2026-12-06 — v2.3 原生全量提速、真实成分股广度与 Git 基线
- **广度升级（修复假广度盲区）**：
  - 新增 `monitor/breadth.py`，通过公开扫描接口实时计算 SPX(502) / NDX(101) / IXIC(3,390) / IWM-RUT(1,896) 全部 5,889 只成分股站上 MA20/MA50/MA100 的占比，并写入 `state/constituent_breadth_history.csv`。
  - 新增 11 个标普一级行业 ETF（XLK–XLC）及 `^GSPC / ^NDX / ^IXIC` 至行情缓存（共 29 只）。
  - 将 T 支柱的 `T3 / T4` 从 `RSP/SPY`、`IWM/SPY` 替换为「11 行业均线广度（MA50/100）」与「四大指数均线广度（MA20/50/100）」，消除权重股补跌制造的假广度失真。
  - HTML 报告与一页简报新增「成分股均线广度矩阵」。
- **剥离老 01/02 上游运行包袱**：
  - 新增 `monitor/fred.py`（直连 FRED API 拉取 7 个流动性/信用序列并本地计算净流动性与 LSI）与 `monitor/gex.py`（直连 `#fileRequest` CSV 抓取 GEX，当日新鲜自动跳过）。
  - `monitor/run.py` 切换为全原生管道，不再触发老 `01/02` 生成旧 PNG/Excel/Word，全量在线运行耗时从 ~150s 压缩至 **~25s**（离线 **0.3s**）。
- **工程化与记忆**：
  - 初始化 Git 仓库（基线提交 `903286e`），完善 `.gitignore` 严格隔离密钥、缓存与运行产物。
  - 新增 `PROJECT_MEMORY.md` 与 `CHANGELOG.md`。

## 2026-12-06 — v2.2 定时调度、自动邮件、周期相位与交互体验精修
- **工作日 12:00 定时任务与邮件推送**：
  - 新增 `monitor/mailer.py`（支持 SMTP SSL 465 / STARTTLS 587），正文发送一页简报并附带当日 HTML 与 MD 附件。
  - 新增 `scripts/run_scheduled_monitor.sh` 与 `scripts/trading_monitor.weekday12.plist.example`，支持 macOS `launchd` 工作日北京时间 12:00 自动任务。
  - 新增 `monitor/tests/test_mailer.py`（单元测试增至 14 项）。
- **周期相位（水平 × 动量）**：
  - 在 `monitor/scoring.py`、`evidence.py`、`narrative.py`、`report.py` 中新增 5 档周期相位（`顺风扩张 / 高位转弱 / 平稳震荡 / 低位恶化 / 低位修复`）及历史相位拆解表，避免低位恐慌出清反弹阶段仍机械提示追空或高价加买保护。
- **交互图表与版式精修**：
  - 修复 3Y 周期下纵轴固定量程导致极端值被裁切的问题，改为动态自适应量程且背景色带全覆盖。
  - 清理所有章节和图表标题里的冗余括号解释，精简全报告说明文字使其更客观易读。

## 2026-12-06 — v2.1 交互式 SVG 图表、GEX 自动下载修复与每日归档
- **完全离线交互式图表**：重写 `monitor/charts.py` 与 `monitor/report.py` 内嵌原生 SVG+JS 图表引擎，支持光标悬浮十字准星读数、点击图例开关曲线、`3M/6M/1Y/3Y` 周期切换；五大支柱近一年升级为叠加 SPX 的双轴全景大图，彻底解决图例与曲线重叠问题。
- **全量指标与图表解释**：在 `monitor/config.py` 为全部 26 项指标补充 `guide_cn` 中文读法，并在 HTML 报告每个图表、表格与指标下方配齐小字说明。
- **修复 SqueezeMetrics GEX 自动抓取**：定位并修复 `02_option_risk/scripts/fetch_sqzme_browser.js`（新增 `#fileRequest` CSV 选择器、过滤隐藏 PDF 链接、捕获未处理 Promise 异常），成功拉取最新 GEX 数据（核心指标覆盖率升至 22/22 = 100%）。
- **一键入口与每日归档**：新增根目录 `一键监控.command`、扁平每日归档 `reports/daily/market_monitor_YYYY-MM-DD.html` 与历史索引页 `reports/index.html`。

## 2026-12-06 — v2.0 监控系统核心重构
- 保留上游抓取器，在 `monitor/` 下重写分析层、综合层、历史证据层、叙事层与报告层；放弃 LPPL 与 PDF/zip 冗余产物，巨鲸降为附录事件栏。
- 建立 5 支柱无前视 756 日滚动 z 分数体系、单向向下护栏（G1–G3）、自然日新鲜度自动排除机制、历史分桶/欧氏类比/Spearman IC 验证与 12 项离线合成数据单元测试。
- 归档 `00_risk_regime`、`03_LPPL` 及 29 份 v1 规格文档至 `archive/`；重写 `run_monitor.py`、`scripts/update_production_report.sh` 与 `README.md`。

## 2026-12-01 ~ 2026-12-06 — v1 系统诊断与过渡修复
- 完成对旧系统（`00_risk_regime` ~ `04_whale_monitor` + `integration/`）的全面体检，定位综合层与期权结论矛盾、低覆盖数据未降级、GEX 断更 150+ 天、Playwright Chromium 缺失、01 流动性覆盖率告警漏报等问题。
- 安装 Playwright Chromium，完成过渡性置信度限幅与告警识别补丁，随后启动 v2 架构重构。
