#!/usr/bin/env python3
"""Thin CLI launcher forwarding to Unified Trading Monitor v2 (`python3 -m monitor.run`)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="市场状态 · 客观参考监控系统入口")
    parser.add_argument("--asof-date", default=None, help="数据日期 YYYY-MM-DD")
    parser.add_argument("--no-open", action="store_true", help="生成后不自动打开报告")
    parser.add_argument("--skip-modules", action="store_true", help="跳过上游 01/02/04 抓取")
    parser.add_argument("--offline", action="store_true", help="仅读取本地行情缓存")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="兼容旧参数：等同于 --skip-modules --offline",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    project_root = Path(__file__).resolve().parent
    cmd = [sys.executable, "-m", "monitor.run"]
    if args.asof_date:
        cmd.extend(["--asof-date", args.asof_date])
    if args.no_open:
        cmd.append("--no-open")
    if args.skip_modules or args.summary_only:
        cmd.append("--skip-modules")
    if args.offline or args.summary_only:
        cmd.append("--offline")

    env = dict(os.environ)
    env.setdefault("SQZME_BROWSER_DOWNLOAD", "1")
    env.setdefault("OPTIONS_RISK_FORCE_REFRESH", "1")
    return subprocess.run(cmd, cwd=str(project_root), env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
