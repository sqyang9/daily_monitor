"""Tests for the brief's rebound-confirmation / second-trigger reading.

Synthetic composite paths only, offline. Basis: bottom_test.md (2026-12-21):
first defensive entry = reserve budget for further downside; rebound
confirmation (bounce >= 0.9 off the 20-session low, still <= -0.25) = stage
in; a failed first trigger makes the next one a discounted second trigger.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from monitor import report


def _hist(vals, start="2026-09-01"):
    idx = pd.bdate_range(start, periods=len(vals))
    return pd.DataFrame({"composite": vals}, index=idx), idx


# Calm lead-in so the defensive entry satisfies "prior 21 sessions > -0.75".
CALM = [0.0] * 25


class TestBottomRhythmState(unittest.TestCase):
    def test_no_episode_when_calm(self):
        hist, idx = _hist(CALM + [0.1, -0.1, 0.2])
        st = report.bottom_rhythm_state(hist, idx[-1].strftime("%Y-%m-%d"))
        self.assertEqual(st["stage"], "none")
        self.assertEqual(st["triggers"], [])

    def test_first_defensive_entry_no_trigger_yet(self):
        hist, idx = _hist(CALM + [-0.85, -1.10, -1.30, -1.20])
        st = report.bottom_rhythm_state(hist, idx[-1].strftime("%Y-%m-%d"))
        self.assertEqual(st["stage"], "defensive_entry")
        self.assertEqual(st["entry_date"], idx[25].strftime("%Y-%m-%d"))
        self.assertEqual(st["triggers"], [])

    def test_first_rebound_trigger(self):
        # Entry, wash to -1.54, rebound to -0.60 (bounce 0.94, still <= -0.25).
        hist, idx = _hist(CALM + [-0.85, -1.20, -1.54, -1.10, -0.60])
        st = report.bottom_rhythm_state(hist, idx[-1].strftime("%Y-%m-%d"))
        self.assertEqual(st["stage"], "first_trigger")
        self.assertEqual(len(st["triggers"]), 1)
        self.assertEqual(st["triggers"][0]["date"], idx[-1].strftime("%Y-%m-%d"))
        self.assertTrue(st["cond_now"])

    def test_second_trigger_after_failed_first(self):
        # Mirrors the current round: trigger, fall back through defensive to a
        # lower trough, then rebound-confirm again.
        vals = CALM + [
            -0.85, -1.20, -1.54, -1.10, -0.63,  # first trigger at -0.63
            -0.85, -1.05, -1.41, -1.30,        # failure leg, trough -1.41
            -0.92, -0.60,                      # second trigger at -0.60
        ]
        hist, idx = _hist(vals)
        st = report.bottom_rhythm_state(hist, idx[-1].strftime("%Y-%m-%d"))
        self.assertEqual(st["stage"], "second_trigger")
        self.assertEqual(len(st["triggers"]), 2)
        self.assertEqual(len(st["failures"]), 1)
        self.assertAlmostEqual(st["failures"][0]["trough"], -1.41)
        self.assertEqual(st["triggers"][1]["date"], idx[-1].strftime("%Y-%m-%d"))

    def test_brief_recovery_does_not_reset_episode(self):
        # Two sessions above -0.25 inside the drawdown (as on 2026-10-27/28)
        # must not close the episode or lose the trigger count.
        vals = CALM + [
            -0.85, -0.49, -0.21, -0.18, -0.70, -1.54, -1.10, -0.63,
            -0.85, -1.41, -0.92, -0.60,
        ]
        hist, idx = _hist(vals)
        st = report.bottom_rhythm_state(hist, idx[-1].strftime("%Y-%m-%d"))
        self.assertEqual(st["stage"], "second_trigger")
        self.assertEqual(st["entry_date"], idx[25].strftime("%Y-%m-%d"))

    def test_sustained_recovery_closes_episode(self):
        vals = CALM + [-0.85, -1.54, -1.10, -0.60] + [0.0] * 25
        hist, idx = _hist(vals)
        st = report.bottom_rhythm_state(hist, idx[-1].strftime("%Y-%m-%d"))
        self.assertEqual(st["stage"], "none")
        self.assertEqual(st["triggers"], [])

    def test_trigger_while_still_defensive_not_instant_failure(self):
        # Trigger print itself <= -0.75 (deep bounce): staying defensive the
        # next session is not a failure until it first rises above -0.75.
        vals = CALM + [-0.85, -2.11, -1.60, -1.15, -1.20, -0.90, -0.60]
        hist, idx = _hist(vals)
        st = report.bottom_rhythm_state(hist, idx[-1].strftime("%Y-%m-%d"))
        self.assertEqual(len(st["triggers"]), 1)
        self.assertEqual(st["failures"], [])


class TestBottomRhythmFootnote(unittest.TestCase):
    """Footnote must agree with the stage (2026-12-22 brief bug: first
    trigger fired, footnote still said 还没确认)."""

    def _render(self, vals):
        hist, idx = _hist(vals)
        sres = SimpleNamespace(history=hist, eval_date=idx[-1].strftime("%Y-%m-%d"))
        return "\n".join(report.render_bottom_rhythm_lines(sres))

    def test_footnote_before_trigger_says_not_confirmed(self):
        text = self._render(CALM + [-0.85, -1.10, -1.30, -1.20])
        self.assertIn("尚未触发反弹确认", text)
        self.assertIn("还没确认", text)

    def test_footnote_after_first_trigger_not_contradictory(self):
        text = self._render(CALM + [-0.85, -1.20, -1.54, -1.10, -0.60])
        self.assertIn("反弹确认首次触发", text)
        self.assertIn("本轮反弹确认已触发", text)
        self.assertNotIn("还没确认", text)
        self.assertNotIn("尚未触发", text)

    def test_footnote_second_trigger_discounted(self):
        text = self._render(CALM + [
            -0.85, -1.20, -1.54, -1.10, -0.63,
            -0.85, -1.05, -1.41, -1.30,
            -0.92, -0.60,
        ])
        self.assertIn("二次触发", text)
        self.assertIn("本轮已是二次触发", text)
        self.assertNotIn("还没确认", text)

    def test_footnote_stage_wording_unit(self):
        self.assertIn("还没确认", report.bottom_rhythm_footnote("defensive_entry"))
        self.assertIn("已触发", report.bottom_rhythm_footnote("first_trigger"))
        self.assertIn("已触发并失败", report.bottom_rhythm_footnote("trigger_failed"))
        for stage in ("none", "defensive_entry", "first_trigger",
                      "first_trigger_passed", "trigger_failed",
                      "second_trigger", "second_trigger_passed"):
            self.assertIn("不读作精确扳机", report.bottom_rhythm_footnote(stage))


if __name__ == "__main__":
    unittest.main()
