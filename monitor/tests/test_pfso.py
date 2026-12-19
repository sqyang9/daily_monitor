"""Unit tests for monitor.pfso (Phase 2 causal 4-engine scoring & position gating)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from monitor import config, indicators, pfso, scoring


def _make_synthetic_bundle(n: int = 620, seed: int = 123) -> tuple[indicators.IndicatorBundle, scoring.ScoringResult]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    spy = pd.Series(400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, size=n))), index=idx)
    smh = pd.Series(200.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.016, size=n))), index=idx)

    specs = [
        config.IndicatorSpec(
            s.id, s.pillar, s.name_cn, s.calc_desc, s.sign, s.weight, s.max_stale_days, s.unit, z_window=260, min_periods=120
        )
        for s in config.INDICATORS
    ]
    raw_cols = {}
    for s in specs:
        raw_cols[s.id] = rng.normal(0.0, 1.0, size=n)
    raw_cols["T1"] = (spy / spy.rolling(100, min_periods=40).mean() - 1.0) * 100.0
    raw_cols["T2"] = spy.pct_change(63).fillna(0.0) * 100.0
    raw_cols["T3"] = np.clip(50.0 + rng.normal(0, 18, size=n), 0.0, 100.0)
    raw_cols["T4"] = np.clip(50.0 + rng.normal(0, 22, size=n), 0.0, 100.0)
    raw_cols["T5"] = (spy / spy.rolling(150, min_periods=40).max() - 1.0) * 100.0
    raw_cols["C3"] = np.abs(rng.normal(10.0, 15.0, size=n))

    raw_df = pd.DataFrame(raw_cols, index=idx)
    obs_df = pd.DataFrame({s.id: idx for s in specs}, index=idx)
    sres = scoring.score_indicators(raw_df, obs_df, asof_date=idx[-1].strftime("%Y-%m-%d"), specs=specs)
    bundle = indicators.IndicatorBundle(
        calendar=idx,
        raw=raw_df,
        obs_dates=obs_df,
        series_last_dates={k: idx[-1].strftime("%Y-%m-%d") for k in ("SPY", "SMH")},
        aux={"SPY": spy, "SMH": smh},
    )
    return bundle, sres


class TestPFSO(unittest.TestCase):
    def test_pfso_strictly_causal_no_lookahead(self) -> None:
        bundle1, sres1 = _make_synthetic_bundle(n=620, seed=99)
        res1 = pfso.compute_pfso(sres1, bundle1)

        # Mutate everything strictly after index 480
        cut = 480
        raw2 = bundle1.raw.copy()
        raw2.iloc[cut + 1 :] = raw2.iloc[cut + 1 :] * -5.0 + 30.0
        spy2 = bundle1.aux["SPY"].copy()
        spy2.iloc[cut + 1 :] = spy2.iloc[cut + 1 :] * 0.55
        specs = [
            config.IndicatorSpec(
                s.id, s.pillar, s.name_cn, s.calc_desc, s.sign, s.weight, s.max_stale_days, s.unit, z_window=260, min_periods=120
            )
            for s in config.INDICATORS
        ]
        sres2 = scoring.score_indicators(raw2, bundle1.obs_dates, asof_date=bundle1.calendar[-1].strftime("%Y-%m-%d"), specs=specs)
        bundle2 = indicators.IndicatorBundle(
            calendar=bundle1.calendar,
            raw=raw2,
            obs_dates=bundle1.obs_dates,
            series_last_dates=bundle1.series_last_dates,
            aux={"SPY": spy2, "SMH": bundle1.aux["SMH"]},
        )
        res2 = pfso.compute_pfso(sres2, bundle2)

        for col in ("P", "F", "S", "O", "risk_level", "opp_level"):
            pd.testing.assert_series_equal(res1.history[col].iloc[: cut + 1], res2.history[col].iloc[: cut + 1])

    def test_pfso_bounds_and_low_position_switch(self) -> None:
        bundle, sres = _make_synthetic_bundle(n=620, seed=77)
        res = pfso.compute_pfso(sres, bundle)
        valid = res.history.dropna(subset=["P", "F", "S", "O"])
        self.assertGreater(len(valid), 100)

        for col in ("P", "F", "S", "O"):
            self.assertTrue(((valid[col] >= -1e-9) & (valid[col] <= 100.0 + 1e-9)).all(), msg=f"{col} out of [0,100]")

        # When P >= PFSO_LOW_GATE_CEIL (65), O must be strictly 0 (switch OFF at market highs)
        high_p = valid[valid["P"] >= config.PFSO_LOW_GATE_CEIL]
        self.assertGreater(len(high_p), 5)
        self.assertTrue((high_p["O"] == 0.0).all())
        self.assertTrue((high_p["opp_level"] == 0).all())

        # Credit veto blocks Level-2 Opportunity Alert
        veto_days = valid[valid["credit_veto"]]
        if len(veto_days) > 0:
            self.assertTrue((veto_days["opp_level"] <= 1).all())


if __name__ == "__main__":
    unittest.main()
