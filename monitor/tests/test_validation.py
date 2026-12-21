"""Unit tests for monitor.validation (Phase 1 episode deduplication & excursion metrics)."""

from __future__ import annotations

import unittest

import pandas as pd

from monitor import validation
from monitor.tests.test_pfso import _make_synthetic_bundle
from monitor import pfso


class TestValidation(unittest.TestCase):
    def test_extract_signal_episodes_cooldown(self) -> None:
        idx = pd.bdate_range("2024-01-01", periods=60)
        lvls = [0] * 60
        # Cluster 1: days 5, 6, 7, 12 -> only day 5 should be picked (cooldown=21)
        for i in (5, 6, 7, 12):
            lvls[i] = 1
        # Day 25 is 20 days after day 5 (<21) -> still suppressed
        lvls[25] = 2
        # Day 26 is 21 days after day 5 -> picked!
        lvls[26] = 2
        s = pd.Series(lvls, index=idx)
        eps = validation.extract_signal_episodes(s, min_level=1, cooldown=21)
        self.assertEqual(list(eps), [idx[5], idx[26]])

    def test_compute_excursion_metrics_exact(self) -> None:
        idx = pd.bdate_range("2024-01-01", periods=140)
        px = [100.0] * 140
        px[10] = 90.0   # -10% trough inside 63d
        px[30] = 115.0  # +15% peak inside 63d
        px[64] = 108.0  # +8% 63d after t+1 entry (causal entry, fatal-1)
        close = pd.Series(px, index=idx)
        exc = validation.compute_excursion_metrics(close)

        self.assertAlmostEqual(float(exc["mae_63d"].iloc[0]), -0.10, places=8)
        self.assertAlmostEqual(float(exc["mfe_63d"].iloc[0]), 0.15, places=8)
        self.assertAlmostEqual(float(exc["fwd_63d"].iloc[0]), 0.08, places=8)

    def test_build_validation_end_to_end(self) -> None:
        bundle, sres = _make_synthetic_bundle(n=620, seed=55)
        pres = pfso.compute_pfso(sres, bundle)
        val = validation.build_validation(pres, sres, {"SPY": bundle.aux["SPY"], "SMH": bundle.aux["SMH"]})
        self.assertIn("risk", val)
        self.assertIn("opportunity", val)
        self.assertIn("replay", val)
        self.assertEqual(len(val["risk"]["rows"]), 4)
        self.assertEqual(len(val["opportunity"]["rows"]), 4)


if __name__ == "__main__":
    unittest.main()
