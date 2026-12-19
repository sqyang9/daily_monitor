#!/bin/bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TODAY="$(date +%Y-%m-%d)"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$ROOT_DIR/logs"
LOG_FILE="$LOG_DIR/production_update_${STAMP}.log"
LOCK_DIR="$ROOT_DIR/.production_update.lock"

mkdir -p "$LOG_DIR"

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "已有生产报告更新任务正在运行。"
  exit 2
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "一键更新生产报告（v2 市场状态 · 客观参考）"
echo "日期: $TODAY"
echo "日志: $LOG_FILE"
echo "============================================================"

export SQZME_BROWSER_DOWNLOAD=1
export OPTIONS_RISK_FORCE_REFRESH=1

cd "$ROOT_DIR" || exit 1
python3 -m monitor.run --asof-date "$TODAY" --no-open
RUN_STATUS=$?

if [ "$RUN_STATUS" -ne 0 ]; then
  echo ""
  echo "[失败] 生产报告更新失败，退出码: $RUN_STATUS"
  osascript -e 'display notification "请查看运行日志" with title "生产报告更新失败"' 2>/dev/null || true
  exit "$RUN_STATUS"
fi

REPORT_HTML="$ROOT_DIR/reports/latest.html"
DAILY_HTML="$ROOT_DIR/reports/daily/market_monitor_${TODAY}.html"
if [ ! -f "$REPORT_HTML" ] || ! grep -q "$TODAY" "$REPORT_HTML" || [ ! -f "$DAILY_HTML" ]; then
  echo "[失败] 最新报告校验失败：$REPORT_HTML 或 $DAILY_HTML 缺失，或不包含日期 $TODAY"
  exit 3
fi

echo ""
echo "[完成] 最新生产报告: $REPORT_HTML"
echo "[归档] 每日HTML存档: $DAILY_HTML"
echo "[索引] 历史归档页面: $ROOT_DIR/reports/index.html"

if [ -d "/Applications/Google Chrome.app" ]; then
  open -a "Google Chrome" "$REPORT_HTML" || true
elif [ -d "/Applications/Safari.app" ] || [ -d "/System/Applications/Safari.app" ]; then
  open -a "Safari" "$REPORT_HTML" || true
else
  open "$REPORT_HTML" || true
fi

osascript -e 'display notification "最新市场状态研究报告已生成并打开" with title "生产报告更新完成"' 2>/dev/null || true
echo "日志保存在: $LOG_FILE"
