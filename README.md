# FTA

Technical Analysis On Finance Data

[Python package](setup.py) · [Dependencies](requirements.txt) · [Tests](tests) · [License](LICENSE)

## Try a single indicator offline

In the cloned repository, install pandas with `python -m pip install pandas`.
Run this example from the project root. It uses five synthetic closes.

```python
import pandas as pd
import fta

quotes = pd.DataFrame(
    {"Close": [10, 12, 14, 16, 18]},
    index=pd.date_range("2026-01-05", periods=5),
)
quotes["mean_3"] = fta.sma(quotes, period=3)
print(quotes)
```

| Date | Close | mean_3 |
| --- | ---: | ---: |
| 2026-01-05 | 10 | NaN |
| 2026-01-06 | 12 | NaN |
| 2026-01-07 | 14 | 12.0 |
| 2026-01-08 | 16 | 14.0 |
| 2026-01-09 | 18 | 16.0 |

The first average uses (10 + 12 + 14) / 3. Incomplete windows stay missing,
including rows affected by a missing close. Older versions backfilled Tulip
results from the future. Recompute cached features before comparing runs.

For your own CSV, use one row per date per symbol. Each window counts rows.
A Series or a frame with a single `close` column is accepted, regardless of
the column's capitalization or surrounding whitespace. Use an increasing, unique time index per symbol.

```python
quotes = pd.read_csv("quotes.csv", parse_dates=["date"]).set_index("date").sort_index()
quotes["mean_3"] = quotes.groupby("symbol")["close"].transform(
    lambda series: fta.sma(series, period=3)
)
```

## All indicators

Install the full stack from this checkout with `python -m pip install .`.
Tulipy may require a C compiler. For a single symbol with more than 500
ordered observations, pass open, high, low, close and volume columns. Column
names are matched after trimming whitespace and ignoring case. Duplicate
price or volume columns are ambiguous and rejected.

For automated jobs, set `strict=True` to get a `ValueError` on fewer than
501 rows. The default preserves the legacy return value (the input frame
with no features added) and emits a `RuntimeWarning`. A short frame can
still be used with `fta.sma` above.

Individual indicators can require longer windows. In particular, the default
200-period triple exponential moving average (`tema`) needs 598 observations
for its first value. With 501–597 rows that column stays entirely missing
while the other indicators are computed.

```python
import pandas as pd
import fta

prices = pd.read_csv("ohlcv.csv", parse_dates=["date"]).set_index("date").sort_index()
features = fta.TA_Features().get_all_indicators(prices, strict=True)
print(features[["close", "sma"]].tail())
```

The provider examples below need a separate compatible installation of
`vectorbt`, network access and any credentials required by the provider.
Data availability depends on the provider and interval.

## Supported DataSource

### Yfinance
```python
import vectorbt as vbt

yf_data = vbt.YFData.download(
    "TSLA",
    start='1 day ago UTC',
    end='now UTC',
    interval='1m'
)
price = yf_data.get()
```

### Binance

```python
import fta
import vectorbt as vbt

binance_data = vbt.BinanceData.download(
  "BTCUSDT",
  start='1 day ago UTC',
  end='now UTC',
  interval='1m'
)
binance_data = binance_data.update()
price = binance_data.get()
```

### Alpaca

```python
import fta
import vectorbt as vbt

alpaca_data = vbt.AlpacaData.download(
  "AAPL",
  start='2 hours ago UTC',
  end='15 minutes ago UTC',
  interval='1m',
)
alpaca_data = alpaca_data.update()
price = alpaca_data.get()
alpaca_data.get()
```

### CCXT
```python
import vectorbt as vbt

ccxt_data = vbt.CCXTData.download(
     "BTC/USDT",
     start='2 hours ago UTC',
     end='now UTC',
     timeframe='1m'
)
ccxt_data = ccxt_data.update()
price = ccxt_data.get()
```



## Supported Metric

### **Momentum** 
* _Awesome Oscillator_: **ao**
* _Absolute Price Oscillator_: **apo**
* _Balance of Power_: **bop**
* _Commodity Channel Index_: **cci**
* _Chande Momentum Oscillator_: **cmo**
    * A wrapper for ```ta.linreg(series, r=True)```
* _Momentum_: **mom**
* _Percentage Price Oscillator_: **ppo**
* _Rate of Change_: **roc**
* _Relative Strength Index_: **rsi**
    * Default is John Carter's. Enable Lazybear's with ```lazybear=True```
    * Excluded from ```df.ta.strategy()```.
* _Trix_: **trix**
* _Williams %R_: **willr**

<br/>

### **Overlap**
* _Double Exponential Moving Average_: **dema**
* _Exponential Moving Average_: **ema**
    * Commonly known as 'Typical Price' in Technical Analysis literature
* _Hull Exponential Moving Average_: **hma**
    * Use: help(ta.ichimoku). Returns two DataFrames.
    * Drop the Chikou Span Column, the final column of the first resultant DataFrame, remove potential data leak.
* _Kaufman's Adaptive Moving Average_: **kama**
* _Linear Regression_: **linreg**
* _Simple Moving Average_: **sma**
* _Triple Exponential Moving Average_: **tema**
* _Triangular Moving Average_: **trima**
* _Variable Index Dynamic Average_: **vidya**
* _Volume Weighted Moving Average_: **vwma**
* _Weighted Moving Average_: **wma**

<br/>

### **Trend**
* _Average Directional Movement Index_: **adx**
* _Detrended Price Oscillator_: **dpo**
    * Set ```centered=False``` to remove potential data leak.
* _Parabolic Stop and Reverse_: **psar**
* _Q Stick_: **qstick**
* _Vertical Horizontal Filter_: **vhf**

<br/>

### **Volatility**
* _Average True Range_: **atr**
* _Normalized Average True Range_: **natr**

<br/>

### **Volume**
* _Accumulation/Distribution Index_: **ad**
* _Accumulation/Distribution Oscillator_: **adosc**
* _Klinger Volume Oscillator_: **kvo**
* _Money Flow Index_: **mfi**
* _Negative Volume Index_: **nvi**
* _On-Balance Volume_: **obv**
* _Positive Volume Index_: **pvi**
* _Price-Volume_: **pvol**
* _Price Volume Trend_: **pvt**

<br/>

### **Indicator**
* _Average Directional Movement Rating_: **adxr**
* _Aroon_: **aroon**
* _Chaikins Volatility_: **cvi**
* _Directional Movement Index_: **dx**
* _Ease of Movement_: **emv**
* _Forecast Oscillator_: **fosc**
* _Linear Regression Intercept_: **linregintercept**
* _Linear Regression Slope_: **linregslope**
* _Market Facilitation Index_: **marketfi**
* _Mass Index_: **mass**
* _Rate of Change Ratio_: **rocr**
* _True Range_: **tr**
* _Ultimate Oscillator_: **ultosc**
* _Volume Oscillator_: **vosc**
* _Williams Accumulation/Distribution_: **wad**

<br/>

### **Overlay**
* _Average Price_: **avgprice**
* _Bollinger Bands_: **bbands**
* _Time Series Forecast_: **tsf**
* _Typical Price_: **typprice**
* _Weighted Close Price_: **wcprice**
* _Wilders Smoothing_: **wilders**
* _Zero-Lag Exponential Moving Average_: **zlema**

<br/>

### **Math**
* _Mean Deviation Over Period_: **md**
* _Standard Error Over Period_: **stderr**

<br/>

Ref: https://tulipindicators.org/list  
Ref: https://github.com/twopirllc/pandas-ta~~  
