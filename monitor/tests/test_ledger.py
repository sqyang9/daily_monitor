"""Unit tests for monitor.ledger (Phase 0 append-only audit & signal falsification ledger)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from monitor import ledger


class TestLedger(unittest.TestCase):
    def test_version_meta_format(self) -> None:
        h1 = ledger.compute_config_hash()
        h2 = ledger.compute_config_hash()
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 10)
        meta = ledger.get_version_meta()
        self.assertIn("version_id", meta)
        self.assertIn(h1, meta["version_id"])

    def test_append_composite_run_never_overwrites_same_day(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_p = Path(tmp) / "composite_runs.csv"
            s1 = SimpleNamespace(
                asof_date="2026-12-08",
                eval_date="2026-12-07",
                latest_composite=-0.68,
                latest_regime="谨慎",
                latest_phase="低位修复",
                latest_confidence="高",
                latest_pillars={"L": -0.2, "V": -1.0, "C": -0.5, "T": -0.6, "M": -0.6},
                latest_ai_score=-2.1,
            )
            s2 = SimpleNamespace(**{**s1.__dict__, "latest_composite": -1.03, "latest_regime": "防守"})
            pf = SimpleNamespace(
                latest_scores={"P": 13.2, "F": 2.0, "S": 94.3, "O": 69.7},
                risk_alert={"level": 0},
                opp_alert={"level": 1},
            )
            ver = ledger.get_version_meta()

            ledger.append_composite_run(run_id="run_morning", scoring_res=s1, pfso_res=pf, version_meta=ver, path=runs_p)
            ledger.append_composite_run(run_id="run_evening", scoring_res=s2, pfso_res=pf, version_meta=ver, path=runs_p)

            with runs_p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["run_id"], "run_morning")
            self.assertEqual(rows[0]["regime"], "谨慎")
            self.assertEqual(rows[1]["run_id"], "run_evening")
            self.assertEqual(rows[1]["regime"], "防守")

    def test_signals_ledger_cooldown_and_escalation(self) -> None:
        idx = pd.bdate_range("2026-01-01", periods=30)
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "signals_ledger.jsonl"
            sig_d1 = {
                "signal_id": "s1",
                "eval_date": idx[0].strftime("%Y-%m-%d"),
                "origin": "live",
                "signal_type": "opportunity",
                "level": 1,
                "level_label": "一级 · 机会观察",
            }
            # Exact duplicate -> skipped
            app1 = ledger.record_signals(new_signals=[sig_d1], calendar=idx, path=lp, cooldown_days=10)
            app_dup = ledger.record_signals(new_signals=[sig_d1], calendar=idx, path=lp, cooldown_days=10)
            self.assertEqual(len(app1), 1)
            self.assertEqual(len(app_dup), 0)

            # Next day same level within cooldown -> suppressed
            sig_d2_same = {**sig_d1, "signal_id": "s2", "eval_date": idx[1].strftime("%Y-%m-%d")}
            self.assertEqual(len(ledger.record_signals(new_signals=[sig_d2_same], calendar=idx, path=lp, cooldown_days=10)), 0)

            # Day 3 escalates to level 2 -> recorded!
            sig_d3_esc = {**sig_d1, "signal_id": "s3", "eval_date": idx[2].strftime("%Y-%m-%d"), "level": 2}
            self.assertEqual(len(ledger.record_signals(new_signals=[sig_d3_esc], calendar=idx, path=lp, cooldown_days=10)), 1)

            recs = ledger.load_signals_ledger(lp)
            self.assertEqual([r["signal_id"] for r in recs], ["s1", "s3"])

    def test_evaluate_ledger_outcomes_verdicts(self) -> None:
        idx = pd.bdate_range("2025-01-01", periods=100)
        # Path 1: drops 12% by day 15, then recovers to +8% by day 63
        px = [100.0] * 100
        for i in range(1, 20):
            px[i] = 100.0 - i * 0.7  # reaches 86.7 (-13.3%) at i=19
        for i in range(20, 100):
            px[i] = 86.7 + (i - 19) * 0.45  # reaches ~106.5 (+6.5%) at i=63
        spy = pd.Series(px, index=idx)

        recs = [
            {"eval_date": idx[0].strftime("%Y-%m-%d"), "issued_at": "1", "signal_type": "risk", "level": 2},
            {"eval_date": idx[0].strftime("%Y-%m-%d"), "issued_at": "2", "signal_type": "opportunity", "level": 1},
            {"eval_date": idx[95].strftime("%Y-%m-%d"), "issued_at": "3", "signal_type": "opportunity", "level": 1},
        ]
        out = ledger.evaluate_ledger_outcomes(recs, spy, None, eval_date=idx[-1].strftime("%Y-%m-%d"))
        by_key = {(r["eval_date"], r["signal_type"]): r for r in out}

        self.assertEqual(by_key[(idx[0].strftime("%Y-%m-%d"), "risk")]["verdict"], "命中（深幅回撤）")
        # Opportunity on day 0 suffered -13.3% drawdown before finishing +6.5% at day 63 -> "过早（先跌后涨）"
        self.assertEqual(by_key[(idx[0].strftime("%Y-%m-%d"), "opportunity")]["verdict"], "过早（先跌后涨）")
        # Day 95 only has 4 days elapsed -> "进行中 (4/63d)"
        self.assertIn("进行中", by_key[(idx[95].strftime("%Y-%m-%d"), "opportunity")]["verdict"])


if __name__ == "__main__":
    unittest.main()
