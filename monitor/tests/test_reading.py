"""Tests for brief reading presentation (logic_review sample, 2026-12-21).

Presentation only: split pressure/slow, weight-perturbation band,
boundary noise distance, guardrail binding annotation, F/O gating
labels, trigger status-only wording, AI relative-strength wording.
No parameter/weight/threshold changes are asserted here beyond the
frozen config values used to renormalize the decomposition.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from monitor import narrative, report, report_v2_sections, scoring


def _sres(**over):
    idx = pd.bdate_range("2025-01-01", periods=60)
    comp = [-0.69 + (0.01 if i % 2 else -0.01) for i in range(60)]
    hist = pd.DataFrame({"composite": comp}, index=idx)
    kw = dict(
        history=hist,
        z_scores=pd.DataFrame(index=idx),
        z_unmasked=pd.DataFrame(index=idx),
        fresh_mask=pd.DataFrame(index=idx),
        asof_date="2026-12-21",
        eval_date="2025-03-25",
        latest_composite=-0.69,
        latest_regime_raw="谨慎",
        latest_regime="谨慎",
        latest_phase="低位修复",
        latest_comp_5d_delta=0.57,
        latest_comp_20d_min=-1.47,
        latest_comp_bounce_20d=0.78,
        latest_confidence="高",
        latest_conf_ratio=1.0,
        # V/C/T reproduce sample pressure -0.88; L/M give slow -0.12
        latest_pillars={"L": -0.10, "V": -0.27, "C": -1.00, "T": -1.52, "M": -0.15},
        latest_ai_score=-1.90,
        latest_guardrails=["G2 趋势破200日线且信用63日转负，状态上限压至中性"],
        indicator_details={},
    )
    kw.update(over)
    return scoring.ScoringResult(**kw)


class TestReadingState(unittest.TestCase):
    def test_split_and_perturbation_band(self) -> None:
        st = report.reading_state(_sres())
        self.assertAlmostEqual(st["pressure"], -0.88, places=2)
        self.assertAlmostEqual(st["slow"], -0.12, places=2)
        self.assertIsNotNone(st["equal_weight"])
        self.assertLess(st["drop_v"], st["equal_weight"])  # dropping V deepens here
        self.assertGreater(st["drop_t"], st["drop_v"])

    def test_boundary_noise_distance(self) -> None:
        st = report.reading_state(_sres())
        self.assertEqual(st["nearest_threshold"], -0.75)
        self.assertAlmostEqual(st["distance"], 0.06, places=2)
        self.assertIsNotNone(st["noise_units"])

    def test_reading_lines_guardrail_not_bound(self) -> None:
        text = "\n".join(report.render_reading_lines(_sres()))
        self.assertIn("同期压力分", text)
        self.assertIn("慢变量背景分", text)
        self.assertIn("权重扰动带", text)
        self.assertIn("护栏未实际绑定", text)
        self.assertNotIn("护栏生效", text.replace("不写护栏生效", ""))

    def test_boundary_noise_wording_graded_by_sd(self) -> None:
        # 2026-12-22 brief bug: 1.1 sd was labelled 边界噪声内.
        self.assertIn("边界噪声内", report.boundary_noise_wording(0.4))
        self.assertIn("不足一个日变动", report.boundary_noise_wording(0.8))
        self.assertNotIn("边界噪声内", report.boundary_noise_wording(1.1))
        self.assertIn("已离开紧贴边界的噪声区", report.boundary_noise_wording(1.1))
        self.assertIn("超过两个日变动", report.boundary_noise_wording(2.5))
        self.assertIn("噪声未知", report.boundary_noise_wording(None))

    def test_reading_lines_1p1_sd_not_boundary_noise(self) -> None:
        idx = pd.bdate_range("2025-01-01", periods=60)
        # Alternating steps give daily sd ~0.146, like the 2026-12-22 brief;
        # composite -0.41 is 0.16 from the -0.25 line, i.e. ~1.1 sd.
        comp = [-0.41 + (0.073 if i % 2 else -0.073) for i in range(60)]
        hist = pd.DataFrame({"composite": comp}, index=idx)
        text = "\n".join(report.render_reading_lines(
            _sres(history=hist, latest_composite=-0.41)))
        self.assertIn("1.1 个日变动标准差", text)
        self.assertNotIn("档位在边界噪声内", text)
        self.assertIn("已离开紧贴边界的噪声区", text)

    def test_reading_lines_guardrail_bound(self) -> None:
        text = "\n".join(report.render_reading_lines(
            _sres(latest_regime="谨慎", latest_regime_raw="偏多")))
        self.assertIn("护栏实际绑定", text)


class TestWording(unittest.TestCase):
    def test_ai_relative_strength_no_tilt_labels(self) -> None:
        details = {"S1": {"raw": -17.8}, "S2": {"raw": -10.9},
                   "S3": {"raw": -3.1}, "S4": {"raw": 91.8}}
        weak = narrative.compute_ai_tilt(-1.90, "谨慎", details)
        self.assertEqual(weak["label"], "相对强弱偏弱")
        self.assertIn("不给超配/低配指令", weak["reason"])
        strong = narrative.compute_ai_tilt(0.8, "谨慎", details)
        self.assertEqual(strong["label"], "相对强弱偏强")

    def test_trigger_implications_status_only(self) -> None:
        idx = pd.bdate_range("2025-01-01", periods=80)
        bundle = SimpleNamespace(
            aux={
                "SPY": pd.Series([700.0] * 80, index=idx),
                "SPY_200DMA": pd.Series([731.0] * 80, index=idx),
                "VIX_VIX3M": pd.Series([0.86] * 80, index=idx),
                "HYG_IEF": pd.Series([0.80] * 80, index=idx),
                "SMH": pd.Series([470.0] * 80, index=idx),
                "SMH_50DMA": pd.Series([487.0] * 80, index=idx),
                "net_liq_4w_chg": pd.Series([-0.57] * 80, index=idx),
            },
            raw=pd.DataFrame({"M1": [0.5] * 80}, index=idx),
        )
        trigs = narrative.build_triggers(bundle, idx[-1])
        joined = " ".join(t["implication"] for t in trigs)
        for banned in ("应收紧", "应下调", "收紧止损"):
            self.assertNotIn(banned, joined)
        self.assertIn("只报状态", joined)

    def test_pfso_brief_gating_labels(self) -> None:
        pfso = SimpleNamespace(
            latest_scores={"P": 25.0, "F": 4.0, "S": 86.0, "O": 33.0},
            latest_ungated={"F": 18.0, "O": 41.0},
            position_dual={"P_price": 10.0, "P_val": 55.0},
            joint_state="风险扩散期 · 等待止血信号",
            risk_alert={"label": "无预警"},
            opp_alert={"label": "无预警"},
            valuation_summary={},
            risk_budget_calibration="x",
        )
        text = "\n".join(report_v2_sections.render_pfso_brief_lines(pfso))
        self.assertIn("门控后；未门控 18", text)
        self.assertIn("F 低不等于不脆弱", text)
        self.assertIn("未门控修复 41", text)
        self.assertIn("非独立确认", text)


if __name__ == "__main__":
    unittest.main()
