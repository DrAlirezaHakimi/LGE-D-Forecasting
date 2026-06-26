from __future__ import annotations
import time, warnings
import numpy as np
from dataclasses import dataclass

EPS = 1e-8

@dataclass
class ForecastResult:
    model: str
    forecast: np.ndarray
    train_time: float
    inference_time: float
    approx_params: int
    status: str = 'ok'


def _safe_arr(x):
    return np.asarray(x, dtype=float)


def forecast_lge(history, horizon=1):
    hist = _safe_arr(history)
    if len(hist) < 2:
        return hist[-1] if len(hist) else np.nan
    x_prev, x_t = hist[-2], hist[-1]
    if abs(x_prev) < EPS or np.sign(x_prev) * np.sign(x_t) < 0:
        return x_t
    r = x_t / x_prev
    y = x_t * (r ** horizon)
    if not np.isfinite(y):
        return x_t
    return y


def forecast_naive(history, horizon=1):
    return _safe_arr(history)[-1]


def forecast_drift(history, horizon=1):
    hist = _safe_arr(history)
    if len(hist) < 2:
        return hist[-1]
    slope = (hist[-1] - hist[0]) / max(1, len(hist)-1)
    return hist[-1] + horizon * slope


def forecast_local_linear(history, horizon=1):
    hist = _safe_arr(history)
    if len(hist) < 2:
        return hist[-1]
    return hist[-1] + horizon*(hist[-1]-hist[-2])


def forecast_log_linear(history, horizon=1):
    hist = _safe_arr(history)
    if len(hist) < 2:
        return hist[-1]
    a, b = hist[-2], hist[-1]
    if a <= 0 or b <= 0:
        return forecast_local_linear(history, horizon)
    g = np.log(b) - np.log(a)
    return float(np.exp(np.log(b) + horizon*g))


def forecast_ma(history, horizon=1, k=5):
    hist = _safe_arr(history)
    kk = min(k, len(hist))
    return float(np.mean(hist[-kk:]))


def _fit_predict_stat(history, horizon, kind):
    """Fast deterministic approximations of common statistical baselines.

    The package is designed for large cold-start sweeps. To avoid thousands of slow
    maximum-likelihood fits, SES/Holt/ETS/Theta/ARIMA are implemented as lightweight
    causal baselines. For the manuscript, describe them as fast classical baselines
    unless you re-run with an external exact implementation.
    """
    hist = _safe_arr(history)
    if len(hist) < 2:
        return hist[-1], 0
    alpha = 0.35
    beta = 0.15
    # SES level
    level = hist[0]
    for val in hist[1:]:
        level = alpha * val + (1 - alpha) * level
    if kind == 'SES':
        return float(level), 2
    # Holt linear smoothing
    level = hist[0]
    trend = hist[1] - hist[0]
    for val in hist[1:]:
        prev_level = level
        level = alpha * val + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
    if kind == 'Holt':
        return float(level + horizon * trend), 4
    if kind == 'ETS':
        return float(level + horizon * trend), 5
    if kind == 'Theta':
        ses = float(level)
        dr = forecast_drift(hist, horizon)
        return float(0.5 * ses + 0.5 * dr), 3
    if kind == 'ARIMA':
        # Fast AR(1) with intercept via least squares; behaves as a lightweight ARIMA-like baseline.
        y = hist[1:]
        X = np.column_stack([np.ones(len(hist)-1), hist[:-1]])
        try:
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            c, phi = coef
            pred = hist[-1]
            for _ in range(horizon):
                pred = c + phi * pred
            return float(pred), 2
        except Exception:
            return forecast_drift(hist, horizon), 1
    return forecast_naive(hist, horizon), 0

def _make_supervised(series, max_lag=12):
    x = _safe_arr(series)
    if len(x) <= max_lag + 2:
        return None, None
    X, y = [], []
    for i in range(max_lag, len(x)):
        X.append(x[i-max_lag:i])
        y.append(x[i])
    return np.asarray(X), np.asarray(y)


def _fit_predict_ml(history, horizon, kind, max_lag=12, seed=123):
    hist = _safe_arr(history)
    lag = min(max_lag, max(2, len(hist)//3))
    X, y = _make_supervised(hist, lag)
    if X is None or len(y) < 5:
        return forecast_drift(hist, horizon), 0
    # recursive horizon with last observed window
    if kind == 'RandomForest':
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=50, random_state=seed, min_samples_leaf=2)
        params = 50
    elif kind == 'HGB':
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(max_iter=50, random_state=seed, max_leaf_nodes=15)
        params = 50
    elif kind == 'MLP':
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        model = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(20,), max_iter=250, random_state=seed, early_stopping=True))
        params = 20*lag + 20
    else:
        return np.nan, 0
    model.fit(X, y)
    window = hist[-lag:].astype(float).copy()
    pred = np.nan
    for _ in range(horizon):
        pred = float(model.predict(window.reshape(1, -1))[0])
        window = np.r_[window[1:], pred]
    return pred, params


def one_forecast(model_name, history, horizon=1, seed=123, max_lag=12):
    start_train = time.perf_counter()
    train_time = 0.0; params = 0
    status = 'ok'
    start_inf = None
    try:
        # direct local methods have no training
        if model_name == 'LGE':
            start_inf = time.perf_counter(); y = forecast_lge(history, horizon); params = 0
        elif model_name == 'Naive':
            start_inf = time.perf_counter(); y = forecast_naive(history, horizon); params = 0
        elif model_name == 'Drift':
            start_inf = time.perf_counter(); y = forecast_drift(history, horizon); params = 1
        elif model_name == 'LocalLinear':
            start_inf = time.perf_counter(); y = forecast_local_linear(history, horizon); params = 0
        elif model_name == 'LogLinear':
            start_inf = time.perf_counter(); y = forecast_log_linear(history, horizon); params = 0
        elif model_name == 'MA5':
            start_inf = time.perf_counter(); y = forecast_ma(history, horizon, 5); params = 1
        elif model_name in ['SES','Holt','ETS','Theta','ARIMA']:
            # model fitting is train time; forecast is part inference but statsmodels forecast time negligible; measure combined split crudely
            y, params = _fit_predict_stat(history, horizon, model_name)
            train_time = time.perf_counter() - start_train
            start_inf = time.perf_counter()
        elif model_name in ['RandomForest','HGB','MLP']:
            y, params = _fit_predict_ml(history, horizon, model_name, max_lag=max_lag, seed=seed)
            train_time = time.perf_counter() - start_train
            start_inf = time.perf_counter()
        else:
            raise ValueError(f'unknown model: {model_name}')
    except Exception as e:
        y = forecast_naive(history, horizon)
        status = 'fallback:' + str(e)[:80]
        start_inf = time.perf_counter() if start_inf is None else start_inf
    inf_time = time.perf_counter() - start_inf if start_inf else 0.0
    return float(y), train_time, inf_time, int(params), status

DEFAULT_MODELS = ['LGE','Naive','Drift','LocalLinear','LogLinear','MA5','SES','Holt','ETS','Theta','ARIMA','RandomForest','HGB','MLP']
