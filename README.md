# Serbian election turnout forecasting

Forecasts the final turnout of the 2026 Serbian parliamentary election during election day, from the official hourly turnout readings. Past elections are in `src/elections/data.csv`.

## Models

Every model has the same interface and is backtested the same way: leave one past election out, forecast its final turnout from the readings available at 9h, 11h, … 19h, and check the error and the 80% band.

- `model2.py`: past turnout curves shifted on the logit scale to fit today's readings
- `model_saturation.py`: Weibull saturation curve with a grid posterior
- `model_kalman.py`: Kalman filter on deviations from the typical curve
- `model_gp.py`: Gaussian process
- `model_regression.py`: regression
- `model_bayes.py`: hierarchical Bayes
- `ensemble.py`: all of the above, weighted by backtest error at the same hour

## Result

After the election I tested one more model: a pooled continuous-time AR(1) (Ornstein–Uhlenbeck) on the logit deviation from a typical election day. At 9h it forecast 69.1%; the final turnout was 69.1%. It stayed within about 1.5 points all day, and the result was inside its 80% band at every hour. This was a test after the fact, not a live forecast.

![Model comparison](charts/model_compare.png)

## Run

```
uv sync
uv run python src/elections/nice/ensemble.py   # or any model_*.py
```

Run from the repo root. Charts are written to `charts/`.
