"""Unit tests for monitor.narrative (synthetic data, offline)."""

from __future__ import annotations

import unittest

import pandas as pd

from monitor import config, indicators, narrative, scoring


class TestNarrative(unittest.TestCase):
    def test_trigger_three_states(self) -> None:
        # trigger_when="below", threshold=0.0, ref_span=10.0 -> near if 0 < v < 2.5
        self.assertEqual(narrative.classify_trigger_status(-0.5, 0.0, trigger_when="below", ref_span=10.0), "触发")
        self.assertEqual(narrative.classify_trigger_status(0.0, 0.0, trigger_when="below", ref_span=10.0), "触发")
        self.assertEqual(narrative.classify_trigger_status(1.5, 0.0, trigger_when="below", ref_span=10.0), "接近")
        self.assertEqual(narrative.classify_trigger_status(3.0, 0.0, trigger_when="below", ref_span=10.0), "安全")

        # trigger_when="above", threshold=1.0, ref_span=0.20 -> near if 0.95 < v < 1.0
        self.assertEqual(narrative.classify_trigger_status(1.02, 1.0, trigger_when="above", ref_span=0.20), "触发")
        self.assertEqual(narrative.classify_trigger_status(0.97, 1.0, trigger_when="above", ref_span=0.20), "接近")
        self.assertEqual(narrative.classify_trigger_status(0.88, 1.0, trigger_when="above", ref_span=0.20), "安全")

    def test_ai_tilt_downgraded_when_regime_caution_or_defensive(self) -> None:
        details = {"S1": {"raw": 10.0}, "S2": {"raw": 15.0}, "S3": {"raw": 3.0}, "S4": {"raw": 25.0}}

        t_bull = narrative.compute_ai_tilt(0.8, "偏多", details)
        self.assertEqual(t_bull["label"], "超配")

        t_caut = narrative.compute_ai_tilt(0.8, "谨慎", details)
        self.assertEqual(t_caut["label"], "标配（领导力强但系统性风险压制）")

        t_def = narrative.compute_ai_tilt(0.8, "防守", details)
        self.assertEqual(t_def["label"], "标配（领导力强但系统性风险压制）")

        t_under = narrative.compute_ai_tilt(-0.8, "偏多", details)
        self.assertEqual(t_under["label"], "低配")

    def test_one_liner_contains_regime_and_confidence(self) -> None:
        idx = pd.bdate_range("2025-01-01", periods=10)
        hist = pd.DataFrame(
            {
                "pillar_L": [0.5] * 10,
                "pillar_V": [-1.2] * 10,
                "pillar_C": [0.2] * 10,
                "pillar_T": [0.3] * 10,
                "pillar_M": [-0.1] * 10,
                "pillar_S": [0.7] * 10,
                "composite": [-0.4] * 10,
                "available_pillars": [5] * 10,
                "regime_raw": ["谨慎"] * 10,
                "conf_ratio": [0.9] * 10,
            },
            index=idx,
        )
        details = {
            s.id: {
                "id": s.id,
                "pillar": s.pillar,
                "name_cn": s.name_cn,
                "unit": s.unit,
                "weight": s.weight,
                "raw": 1.0,
                "z": 0.1,
                "z_5d_ago": 0.0,
                "z_5d_delta": 0.1,
                "last_date": "2025-01-14",
                "age_days": 0,
                "fresh": True,
                "status": "正常",
            }
            for s in config.INDICATORS
        }
        sres = scoring.ScoringResult(
            history=hist,
            z_scores=pd.DataFrame(index=idx),
            z_unmasked=pd.DataFrame(index=idx),
            fresh_mask=pd.DataFrame(index=idx),
            asof_date="2025-01-14",
            eval_date="2025-01-14",
            latest_composite=-0.40,
            latest_regime_raw="谨慎",
            latest_regime="谨慎",
            latest_phase="低位修复",
            latest_comp_5d_delta=0.25,
            latest_comp_20d_min=-1.10,
            latest_comp_bounce_20d=0.70,
            latest_confidence="高",
            latest_conf_ratio=0.90,
            latest_pillars={"L": 0.5, "V": -1.2, "C": 0.2, "T": 0.3, "M": -0.1},
            latest_ai_score=0.7,
            latest_guardrails=[],
            indicator_details=details,
        )
        raw_df = pd.DataFrame({"M1": [0.5] * 10}, index=idx)
        bundle = indicators.IndicatorBundle(
            calendar=idx,
            raw=raw_df,
            obs_dates=pd.DataFrame(index=idx),
            series_last_dates={},
            aux={
                "SPY": pd.Series([500.0] * 10, index=idx),
                "SPY_200DMA": pd.Series([480.0] * 10, index=idx),
                "VIX_VIX3M": pd.Series([0.92] * 10, index=idx),
                "HYG_IEF": pd.Series([0.80] * 10, index=idx),
                "SMH": pd.Series([250.0] * 10, index=idx),
                "SMH_50DMA": pd.Series([240.0] * 10, index=idx),
                "net_liq_4w_chg": pd.Series([0.5] * 10, index=idx),
                "VIX_3Y_PCT": pd.Series([45.0] * 10, index=idx),
            },
        )
        narr = narrative.build_narrative(sres, bundle, {"buckets": [], "analogs": {}, "ic": []})
        self.assertIn("谨慎", narr["one_liner"])
        self.assertIn("置信度高", narr["one_liner"])


if __name__ == "__main__":
    unittest.main()
