#!/bin/bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$ROOT_DIR/scripts/update_production_report.sh"
STATUS=$?

echo ""
if [ "$STATUS" -eq 0 ]; then
  echo "每日归档目录: $ROOT_DIR/reports/daily/"
  echo "历史汇总索引: $ROOT_DIR/reports/index.html"
else
  echo "运行异常（退出码 $STATUS），请检查上方日志。"
fi
exit "$STATUS"
