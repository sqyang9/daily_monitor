"""Unit tests for monitor.market (winter EST pre-midnight ETF close capture & intraday bar filter)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from monitor import market

NY_TZ = ZoneInfo("America/New_York")


class TestMarket(unittest.TestCase):
    def test_last_completed_ny_close_date_winter_noon_vs_night_intraday(self) -> None:
        # 2026-12-16 12:00:03+08:00 = 2026-12-15 23:00:03 EST (regular session closed 7h ago)
        noon_cst = datetime(2026, 12, 16, 4, 0, 3, tzinfo=timezone.utc)
        self.assertEqual(market.last_completed_ny_close_date(noon_cst), pd.Timestamp("2026-12-15"))

        # 2026-12-16 23:55:00+08:00 = 2026-12-16 10:55:00 EST (Wednesday session open intraday!)
        night_cst = datetime(2026, 12, 16, 15, 55, 0, tzinfo=timezone.utc)
        self.assertEqual(market.last_completed_ny_close_date(night_cst), pd.Timestamp("2026-12-15"))

    def test_extract_adjusted_close_preserves_unsettled_last_bar(self) -> None:
        idx = pd.to_datetime(["2026-12-11", "2026-12-14", "2026-12-15"])
        df = pd.DataFrame(
            {
                "Close": [705.0, 697.0, 688.57],
                "Adj Close": [697.95, 690.03, np.nan],  # 0.99 factor, last bar unsettled pre-midnight ET
            },
            index=idx,
        )
        s = market.extract_adjusted_close_from_df(df)
        self.assertEqual(len(s), 3)
        self.assertEqual(s.index[-1], pd.Timestamp("2026-12-15"))
        self.assertAlmostEqual(float(s.iloc[-1]), 688.57 * 0.99, places=4)

    def test_parse_yahoo_v8_payload_bridges_meta_close_and_filters_intraday(self) -> None:
        ts_14 = int(datetime(2026, 12, 14, 9, 30, tzinfo=NY_TZ).timestamp())
        ts_15_close = int(datetime(2026, 12, 15, 16, 0, tzinfo=NY_TZ).timestamp())
        ts_16_intra = int(datetime(2026, 12, 16, 10, 55, tzinfo=NY_TZ).timestamp())

        # Case 1: timestamp[] ends at 12-14, but meta.regularMarketTime is 12-15 16:00 ET close
        payload_pre_midnight = {
            "chart": {
                "result": [
                    {
                        "meta": {"regularMarketPrice": 688.57, "regularMarketTime": ts_15_close},
                        "timestamp": [ts_14],
                        "indicators": {
                            "quote": [{"close": [697.43]}],
                            "adjclose": [{"adjclose": [697.43]}],
                        },
                    }
                ]
            }
        }
        s1 = market.parse_yahoo_v8_payload(payload_pre_midnight, max_close_dt=pd.Timestamp("2026-12-15"))
        self.assertEqual(list(s1.index.strftime("%Y-%m-%d")), ["2026-12-14", "2026-12-15"])
        self.assertAlmostEqual(float(s1.iloc[-1]), 688.57, places=4)

        # Case 2: timestamp[] includes live 12-16 intraday bar while max_close_dt is 12-15 -> filter out 12-16
        payload_intraday = {
            "chart": {
                "result": [
                    {
                        "meta": {"regularMarketPrice": 690.66, "regularMarketTime": ts_16_intra},
                        "timestamp": [ts_14, ts_15_close, ts_16_intra],
                        "indicators": {
                            "quote": [{"close": [697.43, 688.57, 690.66]}],
                            "adjclose": [{"adjclose": [697.43, 688.57, 690.66]}],
                        },
                    }
                ]
            }
        }
        s2 = market.parse_yahoo_v8_payload(payload_intraday, max_close_dt=pd.Timestamp("2026-12-15"))
        self.assertEqual(list(s2.index.strftime("%Y-%m-%d")), ["2026-12-14", "2026-12-15"])
        self.assertAlmostEqual(float(s2.iloc[-1]), 688.57, places=4)

    def test_spy_bridged_from_gspc_when_spy_lags_one_day(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            pd.DataFrame({"date": ["2026-12-11", "2026-12-14"], "value": [705.29, 697.43]}).to_csv(cdir / "SPY.csv", index=False)
            pd.DataFrame(
                {"date": ["2026-12-11", "2026-12-14", "2026-12-15"], "value": [7066.17, 6984.58, 6893.46]}
            ).to_csv(cdir / "GSPC.csv", index=False)

            md = market.fetch_market(offline=True, tickers=["SPY", "^GSPC"], cache_dir=cdir)
            self.assertEqual(md.last_dates["SPY"], "2026-12-15")
            expected = 697.43 * (6893.46 / 6984.58)
            self.assertAlmostEqual(float(md.series["SPY"].at[pd.Timestamp("2026-12-15")]), expected, places=4)
            self.assertTrue(any("spy_bridged_from_gspc" in w for w in md.warnings))


if __name__ == "__main__":
    unittest.main()
