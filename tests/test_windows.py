import unittest

import numpy as np
import pandas as pd

import fta


class MovingMeanTest(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2026-01-05", periods=5, tz="UTC")
        self.frame = pd.DataFrame({"Close": [10, 12, 14, 16, 18]}, index=dates)

    def test_short_windows_keep_index_and_missing_prefix(self):
        original = self.frame.copy()
        expected = pd.Series([np.nan, np.nan, 12., 14., 16.], index=self.frame.index, name="sma")
        pd.testing.assert_series_equal(fta.sma(self.frame, 3), expected)
        for length in range(len(self.frame) + 1):
            actual = fta.sma(self.frame.Close.iloc[:length], 3)
            pd.testing.assert_series_equal(actual, expected.iloc[:length])
        pd.testing.assert_frame_equal(self.frame, original)

    def test_no_mixing_of_symbols_when_grouped(self):
        quotes = pd.concat([self.frame.assign(symbol="A"), (self.frame * 3).assign(symbol="B")]).sort_index()
        output = quotes.groupby("symbol")["Close"].transform(lambda s: fta.sma(s, 3))
        self.assertEqual(output[quotes.symbol == "A"].dropna().tolist(), [12., 14., 16.])
        self.assertEqual(output[quotes.symbol == "B"].dropna().tolist(), [36., 42., 48.])

    def test_missing_value_makes_window_incomplete(self):
        out = fta.sma(pd.Series(["2", None, "3", "5"]), 2)
        self.assertTrue(out.iloc[:3].isna().all())
        self.assertEqual(out.iloc[-1], 4.)

    def test_errors(self):
        for period in (0, -3, True, 1.5):
            with self.assertRaisesRegex(ValueError, "period"):
                fta.sma(self.frame, period)
        for data in (self.frame.rename(columns={"Close": "high"}), self.frame.assign(close=10)):
            with self.assertRaisesRegex(ValueError, "close"):
                fta.sma(data)
        for frame in (self.frame.iloc[::-1], pd.concat([self.frame] * 2)):
            with self.assertRaisesRegex(ValueError, "index"):
                fta.sma(frame)


class BulkIndicatorsTest(unittest.TestCase):
    def test_series_and_multiple_outputs_have_no_filled_prefix(self):
        price = pd.Series(range(1, 40), name="close")
        registry = fta.TA_Features.pantulipy_indicators
        self.assertTrue(registry["rsi"](price, period=5).iloc[:5].isna().all())
        bands = registry["bbands"](price, period=4)
        self.assertEqual(bands.shape, (39, 3))
        self.assertTrue(bands.iloc[:3].isna().all().all())
        self.assertTrue(bands.iloc[3].notna().all())

    def test_full_frame_keeps_index_and_original_data(self):
        price = pd.Series(range(10, 610), index=pd.date_range("2024-01-01", periods=600))
        data = pd.DataFrame(dict(Open=price, Close=price + 1, High=price + 2, Low=price - 1, Volume=price * 3))
        original = data.copy()
        result = fta.TA_Features().get_all_indicators(data)
        self.assertTrue(result.index.equals(original.index))
        self.assertTrue(result.columns.is_unique)
        pd.testing.assert_series_equal(result.sma, fta.sma(original))
        pd.testing.assert_frame_equal(data, original)


class InputContractTest(unittest.TestCase):
    def test_preserve_labels_and_reject_collisions(self):
        data = pd.DataFrame({"　Close　": [1.2, 2.2, 3.2]})
        self.assertAlmostEqual(fta.sma(data, 3).iloc[-1], 2.2)
        self.assertEqual(list(data.columns), ["　Close　"])
        with self.assertRaisesRegex(ValueError, "one close"):
            fta.sma(data.assign(CLOSE=1), 3)

    def test_machine_readable_history_limit(self):
        indicators = fta.TA_Features()
        for size in (0, 3, 500):
            data = pd.DataFrame({"close": range(size)})
            with self.assertWarnsRegex(RuntimeWarning, "501"):
                self.assertIs(indicators.get_all_indicators(data), data)
            with self.assertRaisesRegex(ValueError, f"501 rows, got {size}"):
                indicators.get_all_indicators(data, strict=True)

    def test_tema_warmup_is_not_an_invalid_option(self):
        tema = fta.TA_Features.pantulipy_indicators["tema"]
        for period in (2, 3, 14, 200):
            prefix = 3 * (period - 1)
            price = pd.Series(range(prefix + 2), name="close")
            short = tema(price.iloc[:prefix], period=period)
            self.assertTrue(short.isna().all())
            complete = tema(price, period=period)
            pd.testing.assert_series_equal(short, complete.iloc[:prefix])
            self.assertEqual(complete.count(), 2)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            tema(price, period=0)

    def test_minimum_full_frame_and_padded_columns(self):
        price = pd.Series(range(10, 511), index=pd.date_range("2024-01-01", periods=501))
        data = pd.DataFrame({" Open ": price, "High": price + 2, "Low": price - 1,
                             "　CLOSE ": price + 1, "Volume": price * 3})
        original = data.copy()
        result = fta.TA_Features().get_all_indicators(data, strict=True)
        pd.testing.assert_series_equal(result.sma, fta.sma(data))
        pd.testing.assert_frame_equal(data, original)
        with self.assertRaisesRegex(ValueError, "one close"):
            fta.TA_Features().get_all_indicators(data.assign(close=2), strict=True)
