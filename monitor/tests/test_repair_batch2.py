"""Repair batch 2 regression tests (deep_audit fatal-1/5/6/7 + items 4/5/6)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from monitor import breadth, config, evidence, ledger, narrative, valuation


def _sig(eval_date="2026-12-18", origin="live", s_type="risk", level=1):
    return {
        "signal_id": f"{eval_date}_{s_type}_L{level}_{origin}",
        "issued_at": "2026-12-18T20:00:00+08:00",
        "eval_date": eval_date,
        "origin": origin,
        "signal_type": s_type,
        "level": level,
    }


class TestLedgerChain(unittest.TestCase):
    def test_hash_chain_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.jsonl"
            cal = pd.bdate_range("2026-12-01", periods=30)
            ledger.record_signals(new_signals=[_sig()], calendar=cal, path=p)
            ledger.record_signals(
                new_signals=[_sig("2026-12-17", s_type="opportunity")], calendar=cal, path=p
            )
            recs = ledger.load_signals_ledger(p)
            self.assertEqual(len(recs), 2)
            self.assertTrue(ledger.verify_ledger_chain(recs)["ok"])
            recs[0]["level"] = 2  # tamper
            self.assertFalse(ledger.verify_ledger_chain(recs)["ok"])

    def test_corrupt_line_raises_not_swallowed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.jsonl"
            p.write_text('{"eval_date": "2026-12-18", "signal_type": "risk", "level": 1}\n{"torn', encoding="utf-8")
            with self.assertRaises(ledger.LedgerCorruptError):
                ledger.load_signals_ledger(p)

    def test_schema_gate_rejects_bad_records(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.jsonl"
            cal = pd.bdate_range("2026-12-01", periods=30)
            bad = [_sig(s_type="unknown"), _sig(eval_date="2099-99-99"), _sig(level=9)]
            out = ledger.record_signals(new_signals=bad, calendar=cal, path=p)
            self.assertEqual(out, [])

    def test_live_eligibility(self):
        cal = pd.bdate_range("2026-12-14", periods=5)  # last = 2026-12-18 Fri
        last = cal[-1].strftime("%Y-%m-%d")
        self.assertEqual(
            ledger.determine_origin(eval_date=last, calendar=cal, issued_date=last), "live"
        )
        # historical rerun -> replay, never live
        self.assertEqual(
            ledger.determine_origin(eval_date="2026-12-15", calendar=cal, issued_date=last),
            "replay",
        )
        # offline -> offline even on latest day
        self.assertEqual(
            ledger.determine_origin(eval_date=last, calendar=cal, issued_date=last, offline=True),
            "offline",
        )
        # issued long after eval -> replay
        self.assertEqual(
            ledger.determine_origin(eval_date=last, calendar=cal, issued_date="2027-01-20"),
            "replay",
        )

    def test_version_fingerprint_moves_with_config_and_code(self):
        meta = ledger.get_version_meta()
        self.assertIn("+code", meta["version_id"])
        h1 = ledger.compute_config_hash()
        old = config.COMPOSITE_MIN_COVERAGE
        try:
            config.COMPOSITE_MIN_COVERAGE = 0.71
            self.assertNotEqual(h1, ledger.compute_config_hash())
        finally:
            config.COMPOSITE_MIN_COVERAGE = old


class TestCausalValidation(unittest.TestCase):
    def test_forward_returns_t_plus_1_entry(self):
        idx = pd.bdate_range("2024-01-01", periods=80)
        px = pd.Series([100.0] * 80, index=idx)
        px.iloc[1] = 50.0   # entry close t+1
        px.iloc[6] = 55.0   # +10% 5d after entry
        fwd = evidence.compute_forward_returns({"SPY": px}, horizons=(5,))["SPY"]
        self.assertAlmostEqual(float(fwd["fwd_5d"].iloc[0]), 0.10, places=8)

    def test_release_lag_config(self):
        self.assertEqual(config.RELEASE_LAG_TRADING_DAYS["nfci"], 3)
        self.assertEqual(config.RELEASE_LAG_TRADING_DAYS["hy_oas"], 1)
        self.assertEqual(config.RELEASE_LAG_TRADING_DAYS["gex"], 1)


class TestValuationGate(unittest.TestCase):
    def test_no_bfill_and_stale_flag(self):
        cal = pd.bdate_range("2026-01-01", periods=120)
        px = pd.Series(np.linspace(100, 120, len(cal)), index=cal)
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            # anchor only near the end, and stale relative to a later calendar
            pd.DataFrame(
                {"date": [cal[10].strftime("%Y-%m-%d")], "forward_pe": [20.0]}
            ).to_csv(data_dir / "SPY_etf_forward_pe_anchors.csv", index=False)
            vb = valuation.build_valuation_bundle(
                calendar=cal,
                prices={"SPY": px, "SPX": px * 10},
                fred_panel=pd.DataFrame(index=cal),
                asof_date=cal[-1].strftime("%Y-%m-%d"),
                offline=True,
                data_dir=data_dir,
                live_path=data_dir / "live.csv",
            )
            fpe = vb.daily["SPY_FPE"]
            self.assertTrue(fpe.iloc[:10].isna().all())  # no bfill lookahead
            self.assertTrue(vb.current["SPY"]["anchor_stale"])  # >45d old

    def test_qqq_subset_note(self):
        self.assertGreater(sum(valuation.QQQ_TOP_WEIGHTS.values()), 55)
        self.assertLess(sum(valuation.QQQ_TOP_WEIGHTS.values()), 80)


class TestBreadthStamp(unittest.TestCase):
    def test_ny_completed_close_before_open(self):
        # Monday 2026-12-21 12:00 Beijing = Sunday night NY -> Friday close
        now = datetime(2026, 12, 21, 4, 0, tzinfo=timezone.utc)
        self.assertEqual(breadth.ny_completed_close_date(now), "2026-12-18")


class TestRiskBudgetLanguage(unittest.TestCase):
    def test_language_exists_no_beta_instruction(self):
        for regime in config.REGIME_ORDER:
            txt = config.RISK_BUDGET_LANGUAGE[regime]
            self.assertNotIn("Beta", txt)
            self.assertNotIn("对冲比例", txt)


if __name__ == "__main__":
    unittest.main()
