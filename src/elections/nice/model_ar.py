"""AR(1) on the deviation from a typical day, pooled over past elections.

On the log-odds scale:

    g(t)      = logit turnout(t) − m(t)          deviation from the typical day
    m(t)      = median log-odds curve of past elections
    g(t + Δ)  = μ + φ^Δ · (g(t) − μ) + ε,        ε ~ N(0, σ² · (1 − φ^(2Δ)))

This is a continuous-time AR(1) (Ornstein–Uhlenbeck process), so readings do not
need to be one hour apart. μ, φ and σ are fitted by maximum likelihood on the
hour-to-hour transitions of all past elections together (each election compared
with the median curve of the *other* elections). Only real readings are used.

Forecast: only the latest reading matters (Markov property):
    g(20) = μ + φ^(20 − L) · (g(L) − μ)
so a deviation fades toward μ with half-life ln(0.5) / ln(φ) hours.
"""

import sys
from pathlib import Path

# Let sibling modules (chart_style, forecast_common, ...) be found however this is run
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import forecast_common as fc

GRID = np.arange(fc.OPEN + 1, fc.FINAL + 1)  # 8h..20h


def mean_curve(elections):
    """Typical day: median log-odds curve (straight lines between readings)."""
    curves = np.array([fc.logit(fc.interp_curve(e, GRID)) for e in elections])
    return pd.Series(np.median(curves, axis=0), index=GRID)


def unpack(p):
    mu, logit_phi, log_sigma = p
    return mu, 1 / (1 + np.exp(-logit_phi)), np.exp(log_sigma)


def neg_loglik(p, series):
    """Minus log-likelihood of all transitions g(t) -> g(t + Δ)."""
    mu, phi, sigma = unpack(p)
    total = 0.0
    for h, g in series:
        d = np.diff(h)
        mean = mu + phi**d * (g[:-1] - mu)
        var = sigma**2 * (1 - phi ** (2 * d)) + 1e-6
        total += 0.5 * np.sum(np.log(2 * np.pi * var) + (g[1:] - mean) ** 2 / var)
    return total


def make_model(train):
    series = []
    for e in train:
        m_other = mean_curve([x for x in train if x.name != e.name])
        series.append((e.h, fc.logit(e.v) - m_other[e.h].values))
    fit = minimize(
        neg_loglik,
        x0=[0.0, 2.0, -2.0],
        args=(series,),
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-6},
    )
    mu, phi, sigma = unpack(fit.x)
    m = mean_curve(train)

    def predict(h, v, hours_out):
        last = int(h[-1])
        g_now = float(fc.logit(v[-1]) - m[last])
        hours_out = np.asarray(hours_out)
        d = np.clip(hours_out - last, 0, None)
        g = mu + phi**d * (g_now - mu)
        sd = np.sqrt(np.clip(sigma**2 * (1 - phi ** (2 * d)), 1e-12, None))
        z = m[hours_out].values + g
        return pd.DataFrame(
            {
                "lo": fc.expit(z - fc.Z80 * sd),
                "mid": fc.expit(z),
                "hi": fc.expit(z + fc.Z80 * sd),
            },
            index=hours_out,
        )

    predict.params = dict(mu=mu, phi=phi, sigma=sigma)
    return predict


def report(predict, target):
    p = predict.params
    half_life = np.log(0.5) / np.log(p["phi"])
    print(
        f"\nAR(1): μ = {p['mu']:+.3f}, φ = {p['phi']:.3f} po satu "
        f"(odstupanje se prepolovi za {half_life:.1f}h), σ = {p['sigma']:.3f} (log-odds)"
    )


if __name__ == "__main__":
    fc.main(
        make_model,
        "AR(1)",
        "AR(1) na odstupanju od tipičnog dana (log-odds): odstupanje bledi ka μ "
        "brzinom naučenom iz prošlih izbora.",
        "model_ar1.png",
        report=report,
    )
