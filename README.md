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

After the election I tested one more model, `model_ar.py`: a pooled continuous-time AR(1) (Ornstein–Uhlenbeck) on the logit deviation from a typical election day. From the readings up to 11h it forecast around 69% (80% band 65–73%); the final turnout was 68.89%. In the leave-one-out backtest on 11 past elections, its error at 11h was 3.9 points. This was a test after the fact, not a live forecast.

![AR(1) forecast from the readings up to 11h](charts/model_ar1.png)

## Run

```
uv sync
uv run python src/elections/nice/ensemble.py   # or any model_*.py
```

Run from the repo root. Charts are written to `charts/`.
