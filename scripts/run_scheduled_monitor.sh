#!/bin/bash
set -uo pipefail

# launchd runs with a minimal PATH; explicitly include Homebrew Python & optional nvm Node (for Playwright/GEX)
NVM_NODE_BIN=""
for _cand in "$HOME"/.nvm/versions/node/*/bin; do
  if [ -x "$_cand/node" ]; then
    NVM_NODE_BIN="$_cand"
  fi
done
export PATH="/opt/homebrew/bin${NVM_NODE_BIN:+:$NVM_NODE_BIN}:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export TZ="Asia/Shanghai"
export LANG="zh_CN.UTF-8"
export LC_ALL="zh_CN.UTF-8"
export SQZME_BROWSER_DOWNLOAD=1
export OPTIONS_RISK_FORCE_REFRESH=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TODAY="$(date +%Y-%m-%d)"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$ROOT_DIR/logs"
LOG_FILE="$LOG_DIR/scheduled_${STAMP}.log"
LOCK_DIR="$ROOT_DIR/.scheduled_monitor.lock"

mkdir -p "$LOG_DIR"

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] 已有定时监控任务在运行，跳过本次触发。" >> "$LOG_FILE"
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "工作日 12:00 定时监控任务"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "目录: $ROOT_DIR"
echo "============================================================"

cd "$ROOT_DIR" || exit 1
/opt/homebrew/bin/python3 -m monitor.run --asof-date "$TODAY" --no-open --send-email
STATUS=$?

echo ""
echo "[结束] 退出码: $STATUS | 日志: $LOG_FILE"
if [ "$STATUS" -eq 0 ]; then
  osascript -e 'display notification "报告已生成并归档，邮件已触发发送" with title "市场状态监控（工作日 12:00）"' 2>/dev/null || true
else
  osascript -e 'display notification "请查看 logs/scheduled_*.log" with title "市场状态定时监控异常"' 2>/dev/null || true
fi
exit "$STATUS"
