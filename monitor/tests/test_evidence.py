"""Unit tests for monitor.evidence (synthetic data, offline)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from monitor import config, evidence


class TestEvidence(unittest.TestCase):
    def test_forward_returns_alignment_exact(self) -> None:
        idx = pd.bdate_range("2020-01-01", periods=100)
        # Price doubles every 5 days: close[i] = 100 * (1.01 ** i)
        close = pd.Series([100.0 * (1.01**i) for i in range(100)], index=idx)
        fwd = evidence.compute_forward_returns({"SPY": close}, horizons=(5, 21, 63))["SPY"]

        expected_5 = (1.01**5) - 1.0
        expected_21 = (1.01**21) - 1.0
        expected_63 = (1.01**63) - 1.0
        self.assertAlmostEqual(float(fwd["fwd_5d"].iloc[0]), expected_5, places=8)
        self.assertAlmostEqual(float(fwd["fwd_21d"].iloc[0]), expected_21, places=8)
        self.assertAlmostEqual(float(fwd["fwd_63d"].iloc[0]), expected_63, places=8)
        # Last 5 days have NaN fwd_5d
        self.assertTrue(fwd["fwd_5d"].iloc[-5:].isna().all())
        # Monotonically increasing -> mdd63 is 0.0 on valid rows
        self.assertAlmostEqual(float(fwd["mdd63"].iloc[0]), 0.0, places=8)

        # Test drawdown when price drops 10% on day 10
        dip = close.copy()
        dip.iloc[10] = dip.iloc[0] * 0.90
        fwd_dip = evidence.compute_forward_returns({"SPY": dip}, horizons=(5, 21, 63))["SPY"]
        # t+1 entry at close[1]=101, trough 90 -> 90/101-1 (causal entry)
        self.assertAlmostEqual(float(fwd_dip["mdd63"].iloc[0]), 90.0/101.0-1.0, places=8)

    def test_analogs_spacing_and_exclude_recent(self) -> None:
        idx = pd.bdate_range("2020-01-01", periods=400)
        hist = pd.DataFrame(index=idx)
        for p in config.CORE_PILLARS:
            hist[f"pillar_{p}"] = np.sin(np.linspace(0, 12, len(idx)))
        hist["composite"] = hist["pillar_L"]
        hist["available_pillars"] = 5
        hist["regime_raw"] = "中性"

        close = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
        fwd_map = evidence.compute_forward_returns({"SPY": close, "SMH": close})
        cur = {p: float(hist[f"pillar_{p}"].iloc[-1]) for p in config.CORE_PILLARS}

        res = evidence.find_historical_analogs(
            hist, fwd_map, cur, top_k=10, exclude_recent=126, min_spacing=21
        )
        analogs = res["analogs"]
        self.assertGreater(len(analogs), 0)

        pos_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(idx)}
        cutoff_pos = len(idx) - 126
        positions = [pos_map[a["date"]] for a in analogs]

        # None in the last 126 trading days
        for pos in positions:
            self.assertLess(pos, cutoff_pos)
        # Pairwise spacing >= 21 trading days
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                self.assertGreaterEqual(abs(positions[i] - positions[j]), 21)

    def test_bucket_stats_n_and_win_rate(self) -> None:
        idx = pd.bdate_range("2020-01-01", periods=30)
        hist = pd.DataFrame(
            {
                "composite": [1.0] * 10 + [-1.0] * 10 + [0.0] * 10,
                "available_pillars": [5] * 30,
                "regime_raw": ["进攻"] * 10 + ["防守"] * 10 + ["中性"] * 10,
            },
            index=idx,
        )
        # Make known fwd_5d: +0.05 for first 8 of 进攻, -0.02 for next 2 -> win_rate = 0.8
        fwd_df = pd.DataFrame(
            {
                "fwd_5d": [0.05] * 8 + [-0.02] * 2 + [-0.05] * 10 + [0.01] * 10,
                "fwd_21d": [0.02] * 30,
                "fwd_63d": [0.04] * 30,
                "mdd63": [-0.05] * 30,
            },
            index=idx,
        )
        buckets = evidence.regime_bucket_stats(hist, {"SPY": fwd_df}, assets=("SPY",), horizons=(5, 21, 63))
        by_name = {b["bucket"]: b for b in buckets}

        self.assertEqual(by_name["进攻"]["n_days"], 10)
        self.assertEqual(by_name["进攻"]["assets"]["SPY"]["fwd_5d"]["n"], 10)
        self.assertAlmostEqual(by_name["进攻"]["assets"]["SPY"]["fwd_5d"]["win_rate"], 0.8, places=6)
        self.assertEqual(by_name["防守"]["assets"]["SPY"]["fwd_5d"]["win_rate"], 0.0)
        self.assertEqual(by_name["全样本基准"]["n_days"], 30)


if __name__ == "__main__":
    unittest.main()
