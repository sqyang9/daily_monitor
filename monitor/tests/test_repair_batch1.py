"""Regression tests for repair batch 1 (deep_audit fatal-2/3/4).

1. Keyless cache poisoning: bad fresh data must not overwrite good cache.
2. RRP gap fill-0: missing RRP must degrade net liquidity, obs date = min.
3. Coverage floor: pillar >=50%, composite >=4 pillars & >=70% coverage,
   low confidence must never raise a defensive regime.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from monitor import config, fred, gex, scoring


def _series(vals, start="2024-01-01", freq="B"):
    idx = pd.bdate_range(start, periods=len(vals), freq=freq)
    return pd.Series(vals, index=idx, dtype="float64")


class TestCachePoisoning(unittest.TestCase):
    def test_validate_rejects_100x_and_truncation_and_regression(self):
        cached = _series(np.linspace(3.0, 3.5, 300))
        bad100x = cached * 100.0
        self.assertIsNotNone(fred._validate_fresh("hy_oas", bad100x, cached, full_history=True))
        truncated = cached.iloc[-30:]
        self.assertIsNotNone(fred._validate_fresh("hy_oas", truncated, cached, full_history=True))
        regressed = _series(np.linspace(3.0, 3.4, 300), start="2023-01-02")
        self.assertIsNotNone(fred._validate_fresh("hy_oas", regressed, cached, full_history=True))
        good = _series(np.linspace(3.0, 3.6, 310))
        self.assertIsNone(fred._validate_fresh("hy_oas", good, cached, full_history=True))

    def test_keyless_bad_fresh_does_not_overwrite_cache(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            cached = _series(np.linspace(3.0, 3.5, 300))
            fred._write_cache(cache_dir / "hy_oas.csv", cached)
            before = (cache_dir / "hy_oas.csv").read_bytes()

            def fake_fetch(name):
                if name == "hy_oas":
                    return cached * 100.0
                return pd.Series(dtype="float64")

            with mock.patch.object(fred, "_get_fred_api_key", return_value=None), \
                 mock.patch.object(fred, "_connector_helper", return_value=None), \
                 mock.patch.object(fred, "_fetch_keyless", side_effect=fake_fetch):
                res = fred.fetch_fred(offline=False, cache_dir=cache_dir)
            self.assertEqual((cache_dir / "hy_oas.csv").read_bytes(), before)
            self.assertTrue(any("validation_rejected:hy_oas" in w for w in res.warnings))
            pd.testing.assert_series_equal(res.series["hy_oas"], cached, check_names=False)

    def test_write_cache_atomic_with_backup(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.csv"
            fred._write_cache(p, _series([1.0, 2.0, 3.0]))
            fred._write_cache(p, _series([1.0, 2.0, 4.0]))
            self.assertTrue((Path(td) / "x.csv.bak").exists())
            self.assertIn("3.0", (Path(td) / "x.csv.bak").read_text())
            self.assertIn("4.0", p.read_text())
            self.assertEqual(list(Path(td).glob("*.tmp")), [])

    def test_gex_garbage_does_not_overwrite_cache(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "sqzme_dix_gex.csv"
            idx = pd.bdate_range("2020-01-01", periods=500)
            pd.DataFrame({"date": idx.strftime("%Y-%m-%d"),
                          "gex": np.linspace(1e9, 2e9, 500),
                          "dix": 0.45}).to_csv(csv_path, index=False)
            before = csv_path.read_bytes()
            garbage = b"date,gex,dix\n2026-12-18,999999999999999,9.9\n"
            resp = mock.Mock(content=garbage)
            resp.raise_for_status = lambda: None
            with mock.patch("requests.get", return_value=resp), \
                 mock.patch.object(gex, "_find_node_and_node_path", return_value=(None, None)):
                res = gex.fetch_gex(offline=False, force=True, csv_path=csv_path)
            self.assertEqual(csv_path.read_bytes(), before)
            self.assertTrue(any("gex_validation_rejected" in w for w in res.warnings))
            self.assertEqual(len(res.gex), 500)


class TestRrpGap(unittest.TestCase):
    def _inputs(self, rrp_end_offset=0, rrp_empty=False):
        idx = pd.bdate_range("2024-01-01", periods=400)
        walcl = pd.Series(6_500_000.0, index=idx[::5])
        tga = pd.Series(800_000.0, index=idx[::5])
        if rrp_empty:
            rrp = pd.Series(dtype="float64")
        else:
            rrp = pd.Series(500.0, index=idx[: len(idx) - rrp_end_offset])
        return {"walcl": walcl, "tga": tga, "rrp": rrp}

    def test_rrp_missing_entirely_no_net_liq(self):
        df = fred._compute_lsi_df(self._inputs(rrp_empty=True))
        self.assertTrue(df.empty)

    def test_rrp_stale_tail_not_filled_zero_and_end_is_min(self):
        series = self._inputs(rrp_end_offset=60)  # RRP stops 60 bdays early
        df = fred._compute_lsi_df(series)
        self.assertFalse(df.empty)
        # End truncated to last RRP obs + ffill limit, never to walcl end,
        # and net_liq never jumps by the full RRP amount (500).
        self.assertLessEqual(df.index.max(), series["rrp"].index.max() + pd.Timedelta(days=10))
        self.assertLess(df["net_liq_bil"].max() - df["net_liq_bil"].min(), 100.0)
        self.assertTrue((df["rrp_bil"] > 0).all())


class TestCoverageFloor(unittest.TestCase):
    def _specs(self, per_pillar=2):
        specs = []
        for p in config.CORE_PILLARS:
            for i in range(per_pillar):
                specs.append(config.IndicatorSpec(
                    f"{p}{i+1}", p, f"{p}{i+1}", "", +1, 1.0, 4, "",
                    z_window=100, min_periods=50))
        return specs

    def _run(self, fresh_ids):
        specs = self._specs()
        idx = pd.bdate_range("2024-01-01", periods=300)
        rng = np.random.default_rng(3)
        raw = pd.DataFrame({s.id: rng.normal(0, 1, len(idx)) for s in specs}, index=idx)
        obs = pd.DataFrame({s.id: idx for s in specs}, index=idx)
        for s in specs:
            if s.id not in fresh_ids:
                obs.iloc[-1, obs.columns.get_loc(s.id)] = idx[-1] - pd.Timedelta(days=30)
        return scoring.score_indicators(raw, obs, asof_date=idx[-1].strftime("%Y-%m-%d"), specs=specs)

    def test_only_three_indicators_fresh_is_data_insufficient(self):
        res = self._run({"V1", "T1", "M1"})
        self.assertIsNone(res.latest_composite)
        self.assertIsNone(res.latest_regime)

    def test_four_pillars_but_coverage_below_70pct_is_insufficient(self):
        # 4 pillars at exactly 50% coverage each -> conf 4/10 = 40% < 70%
        res = self._run({"L1", "V1", "C1", "T1"})
        self.assertIsNone(res.latest_composite)
        self.assertIsNone(res.latest_regime)

    def test_pillar_below_50pct_coverage_no_score(self):
        specs = self._specs(per_pillar=4)
        idx = pd.bdate_range("2024-01-01", periods=300)
        rng = np.random.default_rng(5)
        raw = pd.DataFrame({s.id: rng.normal(0, 1, len(idx)) for s in specs}, index=idx)
        obs = pd.DataFrame({s.id: idx for s in specs}, index=idx)
        # V pillar: only 1 of 4 fresh (25% < 50%)
        for col in ("V2", "V3", "V4"):
            obs.iloc[-1, obs.columns.get_loc(col)] = idx[-1] - pd.Timedelta(days=30)
        res = scoring.score_indicators(raw, obs, asof_date=idx[-1].strftime("%Y-%m-%d"), specs=specs)
        self.assertIsNone(res.latest_pillars["V"])

    def test_full_coverage_still_scores(self):
        res = self._run({f"{p}{i}" for p in config.CORE_PILLARS for i in (1, 2)})
        self.assertIsNotNone(res.latest_composite)
        self.assertIsNotNone(res.latest_regime)

    def test_low_confidence_never_raises_defensive(self):
        pillars = {p: 0.0 for p in config.CORE_PILLARS}
        r, _ = scoring.apply_guardrails(
            "防守", vix_vix3m=0.9, spy_vs_200dma=1.0, c1_raw=1.0,
            pillar_scores=pillars, confidence_label="低")
        self.assertEqual(r, "防守")
        r2, _ = scoring.apply_guardrails(
            "谨慎", vix_vix3m=0.9, spy_vs_200dma=1.0, c1_raw=1.0,
            pillar_scores=pillars, confidence_label="低")
        self.assertEqual(r2, "谨慎")


if __name__ == "__main__":
    unittest.main()
