"""Unit tests for monitor.scoring (synthetic data, offline)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from monitor import config, scoring


class TestScoring(unittest.TestCase):
    def test_rolling_z_no_lookahead(self) -> None:
        rng = np.random.default_rng(42)
        idx = pd.bdate_range("2020-01-01", periods=700)
        s1 = pd.Series(rng.normal(0.0, 1.0, size=700), index=idx)
        z1 = scoring.rolling_z(s1, window=252, min_periods=100, sign=1, clip=3.0)

        # Mutate everything strictly after index 400
        s2 = s1.copy()
        s2.iloc[401:] = s2.iloc[401:] * 10.0 + 50.0
        z2 = scoring.rolling_z(s2, window=252, min_periods=100, sign=1, clip=3.0)

        pd.testing.assert_series_equal(z1.iloc[:401], z2.iloc[:401])

    def test_sign_and_clip(self) -> None:
        idx = pd.bdate_range("2020-01-01", periods=120)
        vals = np.linspace(1.0, 2.0, 120)
        vals[-1] = 100.0  # huge positive spike
        s = pd.Series(vals, index=idx)

        z_pos = scoring.rolling_z(s, window=100, min_periods=50, sign=+1, clip=3.0)
        z_neg = scoring.rolling_z(s, window=100, min_periods=50, sign=-1, clip=3.0)
        self.assertAlmostEqual(float(z_pos.iloc[-1]), 3.0, places=6)
        self.assertAlmostEqual(float(z_neg.iloc[-1]), -3.0, places=6)

    def test_regime_boundaries(self) -> None:
        self.assertEqual(scoring.classify_regime(0.75), "进攻")
        self.assertEqual(scoring.classify_regime(0.7499), "偏多")
        self.assertEqual(scoring.classify_regime(0.25), "偏多")
        self.assertEqual(scoring.classify_regime(0.2499), "中性")
        self.assertEqual(scoring.classify_regime(0.0), "中性")
        self.assertEqual(scoring.classify_regime(-0.2499), "中性")
        self.assertEqual(scoring.classify_regime(-0.25), "谨慎")
        self.assertEqual(scoring.classify_regime(-0.7499), "谨慎")
        self.assertEqual(scoring.classify_regime(-0.75), "防守")
        self.assertIsNone(scoring.classify_regime(np.nan))

    def test_stale_indicator_excluded_and_reduces_confidence(self) -> None:
        idx = pd.bdate_range("2022-01-03", periods=600)
        specs = [
            config.IndicatorSpec("L1", "L", "L1", "", +1, 1.0, 4, "%", z_window=200, min_periods=100),
            config.IndicatorSpec("V1", "V", "V1", "", -1, 1.0, 4, "pt", z_window=200, min_periods=100),
            config.IndicatorSpec("C1", "C", "C1", "", +1, 1.0, 4, "%", z_window=200, min_periods=100),
            config.IndicatorSpec("T1", "T", "T1", "", +1, 1.0, 4, "%", z_window=200, min_periods=100),
        ]
        rng = np.random.default_rng(7)
        raw = pd.DataFrame({s.id: rng.normal(0, 1, size=len(idx)) for s in specs}, index=idx)
        obs = pd.DataFrame({s.id: idx for s in specs}, index=idx)

        # Make V1 stale by 20 days at the end
        obs.iloc[-1, obs.columns.get_loc("V1")] = idx[-1] - pd.Timedelta(days=20)
        res = scoring.score_indicators(raw, obs, asof_date=idx[-1].strftime("%Y-%m-%d"), specs=specs)

        self.assertFalse(res.indicator_details["V1"]["fresh"])
        self.assertEqual(res.indicator_details["V1"]["status"], "已过期")
        self.assertIsNone(res.indicator_details["V1"]["z"])
        self.assertIsNone(res.latest_pillars["V"])
        # 3 of 4 equal-weight core indicators fresh -> conf_ratio = 0.75 -> 中
        self.assertAlmostEqual(res.latest_conf_ratio, 0.75, places=6)
        self.assertEqual(res.latest_confidence, "中")

    def test_guardrails_g1_g2_g3_and_downward_only(self) -> None:
        neutral_pillars = {"L": 0.5, "V": 0.5, "C": 0.5, "T": 0.5, "M": 0.5}

        # G1 caps 进攻 -> 谨慎
        r1, g1 = scoring.apply_guardrails(
            "进攻", vix_vix3m=1.05, spy_vs_200dma=5.0, c1_raw=2.0, pillar_scores=neutral_pillars, confidence_label="高"
        )
        self.assertEqual(r1, "谨慎")
        self.assertTrue(any("G1" in msg for msg in g1))

        # G1 does NOT push 防守 up
        r1_low, _ = scoring.apply_guardrails(
            "防守", vix_vix3m=1.05, spy_vs_200dma=5.0, c1_raw=2.0, pillar_scores=neutral_pillars, confidence_label="高"
        )
        self.assertEqual(r1_low, "防守")

        # G2 caps 偏多 -> 中性
        r2, g2 = scoring.apply_guardrails(
            "偏多", vix_vix3m=0.90, spy_vs_200dma=-2.0, c1_raw=-1.0, pillar_scores=neutral_pillars, confidence_label="高"
        )
        self.assertEqual(r2, "中性")
        self.assertTrue(any("G2" in msg for msg in g2))

        # G3 caps 进攻 -> 谨慎 when >= 2 pillars <= -1.0
        weak = {"L": -1.2, "V": -1.1, "C": 0.8, "T": 1.0, "M": 0.5}
        r3, g3 = scoring.apply_guardrails(
            "进攻", vix_vix3m=0.90, spy_vs_200dma=3.0, c1_raw=1.0, pillar_scores=weak, confidence_label="高"
        )
        self.assertEqual(r3, "谨慎")
        self.assertTrue(any("G3" in msg for msg in g3))

    def test_low_confidence_converges_toward_neutral(self) -> None:
        # Repair batch 1 (deep_audit fatal-2): low confidence converges
        # toward 中性 from above only; it must never raise 防守/谨慎.
        pillars = {"L": 0.0, "V": 0.0, "C": 0.0, "T": 0.0, "M": 0.0}
        r_low, g_low = scoring.apply_guardrails(
            "防守", vix_vix3m=0.9, spy_vs_200dma=1.0, c1_raw=1.0, pillar_scores=pillars, confidence_label="低"
        )
        self.assertEqual(r_low, "防守")
        self.assertIn("数据不足，维持原档位（不向中性抬档）", g_low)

        # 进攻 -> 偏多
        r_hi, g_hi = scoring.apply_guardrails(
            "进攻", vix_vix3m=0.9, spy_vs_200dma=1.0, c1_raw=1.0, pillar_scores=pillars, confidence_label="低"
        )
        self.assertEqual(r_hi, "偏多")
        self.assertIn("数据不足，向中性收敛", g_hi)

        # 中性 stays 中性
        r_mid, _ = scoring.apply_guardrails(
            "中性", vix_vix3m=0.9, spy_vs_200dma=1.0, c1_raw=1.0, pillar_scores=pillars, confidence_label="低"
        )
        self.assertEqual(r_mid, "中性")

    def test_classify_phase(self) -> None:
        self.assertEqual(scoring.classify_phase(-0.68, 0.21, 0.61), "低位修复")
        self.assertEqual(scoring.classify_phase(-0.80, -0.30, 0.05), "低位恶化")
        self.assertEqual(scoring.classify_phase(0.10, -0.25, 0.10), "高位转弱")
        self.assertEqual(scoring.classify_phase(0.50, 0.05, 0.20), "顺风扩张")
        self.assertEqual(scoring.classify_phase(0.05, 0.02, 0.10), "平稳震荡")


if __name__ == "__main__":
    unittest.main()
