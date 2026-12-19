"""Unit tests for Phase 3 valuation/ERP, O-score SNR smoothing, and ledger auto-invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from monitor import ledger, pfso, valuation
from monitor.tests.test_pfso import _make_synthetic_bundle


class TestValuationPhase3(unittest.TestCase):
    def test_causal_shiller_cape_no_intramonth_lookahead(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "shiller.csv"
            rows = [
                "Date,SP500,Dividend,Earnings,Consumer Price Index,Long Interest Rate,Real Price,Real Dividend,Real Earnings,PE10",
                "2024-01-01,4800,70,200,308,4.0,4800,70,200,32.0",
                "2024-02-01,5000,70,202,310,4.2,5000,70,202,33.333333",
                "2024-03-01,5200,71,205,312,4.2,5200,71,205,34.0",
            ]
            csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

            idx = pd.bdate_range("2024-01-02", "2024-03-29")
            gspc = pd.Series(np.linspace(4800.0, 5250.0, len(idx)), index=idx)
            dgs10 = pd.Series(4.1, index=idx)

            cape1, _ = valuation.build_causal_shiller_cape(gspc, dgs10, shiller_csv=csv_p)

            # Mutate March 2024 Shiller row drastically -> must NOT affect any trading day inside March 2024!
            rows_mut = rows[:-1] + ["2024-03-01,5200,71,205,312,4.2,5200,71,205,10.0"]
            csv_p.write_text("\n".join(rows_mut) + "\n", encoding="utf-8")
            cape2, _ = valuation.build_causal_shiller_cape(gspc, dgs10, shiller_csv=csv_p)

            pd.testing.assert_series_equal(cape1, cape2)
            # February days should use January's 10Y real earnings base (4800 / 32.0 = 150.0)
            feb_day = pd.Timestamp("2024-02-15")
            self.assertAlmostEqual(float(cape1.at[feb_day]), float(gspc.at[feb_day]) / 150.0, places=5)

    def test_erp_zone_classification(self) -> None:
        self.assertIn("极端预警", valuation.classify_erp_zone(-0.25))
        self.assertIn("溢价很低", valuation.classify_erp_zone(0.34))
        self.assertIn("溢价偏低", valuation.classify_erp_zone(0.95))
        self.assertIn("溢价正常", valuation.classify_erp_zone(2.10))

    def test_o_snr_smoothing_reduces_5d_jitter(self) -> None:
        bundle, sres = _make_synthetic_bundle(n=620, seed=42)
        p_v24 = pfso.compute_pfso(sres, bundle, use_phase3_extensions=False)
        p_v25 = pfso.compute_pfso(sres, bundle, use_phase3_extensions=True)

        j24 = float((p_v24.history["O"] - p_v24.history["O"].shift(5)).abs().dropna().mean())
        j25 = float((p_v25.history["O"] - p_v25.history["O"].shift(5)).abs().dropna().mean())
        self.assertLess(j25, j24 * 0.85)

    def test_ledger_programmatic_credit_veto_invalidation(self) -> None:
        idx = pd.bdate_range("2026-12-01", periods=10)
        spy = pd.Series([720.0 + i * 0.5 for i in range(10)], index=idx)
        pf_hist = pd.DataFrame(
            {
                "credit_veto": [False, False, False, True, True, False, False, False, False, False],
                "val_eps_veto": [False] * 10,
                "F": [10.0] * 10,
            },
            index=idx,
        )
        recs = [
            {
                "eval_date": idx[1].strftime("%Y-%m-%d"),
                "issued_at": "1",
                "signal_type": "opportunity",
                "level": 1,
            }
        ]
        out = ledger.evaluate_ledger_outcomes(
            recs,
            spy_close=spy,
            smh_close=None,
            eval_date=idx[5].strftime("%Y-%m-%d"),
            pfso_history=pf_hist,
        )
        self.assertEqual(out[0]["verdict"], "条件失效（信用走阔否决）")
        self.assertEqual(out[0]["verdict_tone"], "neg")


if __name__ == "__main__":
    unittest.main()
