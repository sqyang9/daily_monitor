"""CLI entrypoint for Unified Trading Monitor v2 (100% native fast fetchers)."""

from __future__ import annotations

import argparse
import subprocess
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from . import (
    charts,
    config,
    evidence,
    indicators,
    ingest,
    ledger,
    mailer,
    market,
    narrative,
    pfso,
    report,
    scoring,
    validation,
)


def _default_asof() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")


def _generate_run_id() -> str:
    now = datetime.now(timezone.utc).astimezone()
    return f"{now.strftime('%Y%m%d_%H%M%S_%z')}-{uuid.uuid4().hex[:8]}"


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="市场状态 · 客观参考监控系统 v2")
    parser.add_argument("--asof-date", default=None, help="数据日期 YYYY-MM-DD（默认今日）")
    parser.add_argument("--skip-modules", action="store_true", help="跳过 04 巨鲸附录刷新")
    parser.add_argument("--offline", action="store_true", help="不联网，仅读取本地全部缓存")
    parser.add_argument("--no-open", action="store_true", help="生成后不自动打开 reports/latest.html")
    parser.add_argument("--send-email", action="store_true", help="生成后通过 SMTP 发送 HTML 与简版 MD 报告")
    parser.add_argument("--reseed-ledger", action="store_true", help="显式重建历史种子台账（台账被删时默认不自动重建）")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    t_start = time.monotonic()
    args = _parse_args(argv)
    asof = args.asof_date or _default_asof()
    run_id = _generate_run_id()
    log_dir = config.REPORTS_DIR / asof / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    module_runs = []
    if (
        not args.offline
        and not args.skip_modules
        and (config.WHALE_ROOT / "run_with_adapter.command").exists()
    ):
        module_runs.append(ingest.run_whale_refresh(asof=asof, run_id=run_id, log_dir=log_dir))

    t_mkt = time.monotonic()
    mkt = market.fetch_market(offline=args.offline)
    if not args.offline:
        module_runs.append(
            {
                "name": "monitor.market (yfinance 行情与11行业ETF)",
                "exit_code": 0 if not mkt.series.get("SPY", []).empty else 1,
                "seconds": round(time.monotonic() - t_mkt, 2),
                "log_path": "monitor/cache/market/",
            }
        )

    src = ingest.load_sources(asof=asof, offline=args.offline, module_runs=module_runs)

    bundle = indicators.build_indicators(mkt, src)
    scoring_res = scoring.score_indicators(bundle.raw, bundle.obs_dates, asof_date=asof)

    prices = {k: bundle.aux[k] for k in ("SPY", "QQQ", "SMH") if k in bundle.aux}
    ev_data = evidence.build_evidence(
        scoring_res.history,
        prices,
        scoring_res.latest_pillars,
        eval_date=scoring_res.eval_date,
    )
    narr = narrative.build_narrative(scoring_res, bundle, ev_data)

    # Phase 0-2: Version metadata, P/F/S/O 4-engine scoring, validation & append-only ledgers
    version_meta = ledger.get_version_meta()
    # Live eligibility (fatal-6): historical --asof-date reruns and offline
    # runs are replay/offline, never live.
    _issued = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
    run_origin = ledger.determine_origin(
        eval_date=scoring_res.eval_date,
        calendar=bundle.calendar,
        issued_date=_issued,
        offline=args.offline,
    )
    pfso_res = pfso.compute_pfso(scoring_res, bundle, version_meta=version_meta, origin=run_origin)
    val_data = validation.build_validation(pfso_res, scoring_res, prices, bundle=bundle)

    if not config.SIGNALS_LEDGER_PATH.exists() and (
        args.reseed_ledger or not config.COMPOSITE_RUNS_PATH.exists()
    ):
        seed_records = validation.build_historical_backfill_signals(
            pfso_res=pfso_res,
            scoring_res=scoring_res,
            spy_close=prices.get("SPY"),
            smh_close=prices.get("SMH"),
            version_meta=version_meta,
        )
        ledger.record_signals(new_signals=seed_records, calendar=bundle.calendar)
    elif not config.SIGNALS_LEDGER_PATH.exists():
        print("[台账缺失] 已有运行记录但信号台账不存在，默认不自动重建种子；确认无误后加 --reseed-ledger 显式重建。")

    if pfso_res.active_ledger_Payloads:
        ledger.record_signals(new_signals=pfso_res.active_ledger_Payloads, calendar=bundle.calendar)

    ledger.append_composite_run(
        run_id=run_id,
        scoring_res=scoring_res,
        pfso_res=pfso_res,
        version_meta=version_meta,
        origin=run_origin,
    )

    all_ledger_records = ledger.load_signals_ledger()
    evaluated_ledger = ledger.evaluate_ledger_outcomes(
        all_ledger_records,
        spy_close=prices.get("SPY"),
        smh_close=prices.get("SMH"),
        eval_date=scoring_res.eval_date,
        pfso_history=pfso_res.history,
        aux=bundle.aux,
    )

    chart_specs = charts.build_charts(scoring_res, bundle, pfso_res=pfso_res)

    paths = report.write_outputs(
        scoring_res=scoring_res,
        narrative=narr,
        evidence_data=ev_data,
        charts=chart_specs,
        bundle=bundle,
        sources=src,
        market_warnings=mkt.warnings,
        pfso_res=pfso_res,
        validation_data=val_data,
        evaluated_ledger=evaluated_ledger,
        version_meta=version_meta,
    )

    elapsed = time.monotonic() - t_start
    print(narr["one_liner"])
    print(f"总耗时:    {elapsed:.1f}s")
    print(f"HTML 报告: {paths['latest_html']}")
    print(f"当日存档:  {paths['daily_html']}")
    print(f"历史索引:  {paths['index_html']}")
    print(f"一页简报:  {paths['latest_brief']}")
    print(f"快照 JSON: {paths['snapshot_json']}")

    if args.send_email:
        try:
            mailer.send_report(
                asof_date=asof,
                html_path=paths["report_html"],
                brief_path=paths["brief_md"],
                snapshot_path=paths["snapshot_json"],
            )
        except Exception as exc:
            print(f"[邮件发送失败] {type(exc).__name__}: {exc}")

    if not args.no_open:
        subprocess.run(["open", str(paths["latest_html"])], check=False)

    return 0 if scoring_res.latest_composite is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
