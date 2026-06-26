from __future__ import annotations
import numpy as np
import pandas as pd
from .models import one_forecast, DEFAULT_MODELS
from .lgs import local_geometric_score


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return dict(MAE=np.nan, RMSE=np.nan, R2=np.nan, sMAPE=np.nan)
    yt, yp = y_true[mask], y_pred[mask]
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = np.sum((yt - np.mean(yt))**2)
    r2 = float(1 - np.sum(err**2)/denom) if denom > 0 else np.nan
    smape = float(np.mean(2*np.abs(err)/(np.abs(yt)+np.abs(yp)+1e-8)))
    return dict(MAE=mae, RMSE=rmse, R2=r2, sMAPE=smape)


def evaluate_series(item, train_size, horizon=1, models=None, test_size=200, seed=123, max_lag=12, lgs_window=50, origin_stride=1):
    x = np.asarray(item.values, dtype=float)
    n = len(x)
    if models is None:
        models = DEFAULT_MODELS
    start = int(train_size)
    last_origin = min(n - horizon, train_size + test_size)
    if last_origin <= start + 1:
        return []
    # origins are forecast origins t: history is x[:t], target x[t+h-1]
    origins = range(start, last_origin, max(1, int(origin_stride)))
    rows = []
    lgs_full = local_geometric_score(x[:start], window=min(lgs_window, start))
    for model in models:
        preds, trues = [], []
        train_times, inf_times, params = [], [], []
        statuses = []
        for t in origins:
            history = x[:t]
            yhat, tt, it, par, status = one_forecast(model, history, horizon=horizon, seed=seed, max_lag=max_lag)
            target_idx = t + horizon - 1
            preds.append(yhat); trues.append(x[target_idx])
            train_times.append(tt); inf_times.append(it); params.append(par); statuses.append(status)
        m = metrics(trues, preds)
        rows.append(dict(
            dataset=item.name, group=item.group, source=item.source, is_real=item.is_real,
            train_size=train_size, horizon=horizon, model=model,
            LGS=lgs_full,
            n_test=len(trues),
            train_time_total=float(np.sum(train_times)), inference_time_total=float(np.sum(inf_times)),
            total_time=float(np.sum(train_times)+np.sum(inf_times)),
            train_time_median=float(np.median(train_times)), inference_time_median=float(np.median(inf_times)),
            approx_params_median=float(np.median(params)),
            status_ok_fraction=float(np.mean([s=='ok' for s in statuses])),
            **m
        ))
    return rows


def add_ranks(df):
    if df.empty:
        return df
    df = df.copy()
    df['rank_MAE'] = df.groupby(['dataset','train_size','horizon'])['MAE'].rank(method='average', ascending=True)
    df['rank_RMSE'] = df.groupby(['dataset','train_size','horizon'])['RMSE'].rank(method='average', ascending=True)
    return df
