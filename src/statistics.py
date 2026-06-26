from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def holm_correction(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(n, dtype=float)
    prev = 0
    for i, idx in enumerate(order):
        adj = (n - i) * pvals[idx]
        adj = max(adj, prev)
        adjusted[idx] = min(adj, 1.0)
        prev = adjusted[idx]
    return adjusted


def diagnostic_correlation(df, horizon=1):
    d = df[(df['model']=='LGE') & (df['horizon']==horizon)].copy()
    if d.empty:
        return pd.DataFrame()
    agg = d.groupby(['dataset','group','is_real'], as_index=False).agg(LGS=('LGS','median'), LGE_rank=('rank_MAE','mean'), LGE_MAE=('MAE','median'))
    # lower rank is better; correlate LGS with negative rank
    if len(agg) >= 4:
        rho, p = stats.spearmanr(agg['LGS'], -agg['LGE_rank'], nan_policy='omit')
    else:
        rho, p = np.nan, np.nan
    agg['spearman_rho_LGS_vs_negative_rank'] = rho
    agg['spearman_p'] = p
    return agg


def group_summary(df):
    return df.groupby(['group','model'], as_index=False).agg(
        median_MAE=('MAE','median'), median_RMSE=('RMSE','median'), median_R2=('R2','median'),
        mean_rank=('rank_MAE','mean'), median_rank=('rank_MAE','median'),
        median_total_time=('total_time','median'), median_train_time=('train_time_total','median'),
        median_inference_time=('inference_time_total','median'), median_params=('approx_params_median','median'),
        n_cases=('MAE','count')
    ).sort_values(['group','mean_rank'])


def real_dataset_summary(df):
    d = df[df['is_real']==True].copy()
    if d.empty:
        return pd.DataFrame()
    return d.groupby(['dataset','model'], as_index=False).agg(
        LGS=('LGS','median'), median_MAE=('MAE','median'), median_RMSE=('RMSE','median'),
        median_R2=('R2','median'), mean_rank=('rank_MAE','mean'), median_time=('total_time','median')
    ).sort_values(['dataset','mean_rank'])


def pairwise_lge_tests(df, group_filter=None, horizon=1):
    d = df[df['horizon']==horizon].copy()
    if group_filter is not None:
        d = d[d['group'].isin(group_filter if isinstance(group_filter, list) else [group_filter])]
    keys = ['dataset','train_size','horizon']
    wide = d.pivot_table(index=keys, columns='model', values='MAE', aggfunc='median')
    if 'LGE' not in wide.columns:
        return pd.DataFrame()
    rows = []
    for model in wide.columns:
        if model == 'LGE':
            continue
        sub = wide[['LGE', model]].dropna()
        if len(sub) < 3:
            continue
        diff = sub['LGE'] - sub[model]
        try:
            w_less = stats.wilcoxon(sub['LGE'], sub[model], alternative='less').pvalue
            w_two = stats.wilcoxon(sub['LGE'], sub[model], alternative='two-sided').pvalue
        except Exception:
            w_less = np.nan; w_two = np.nan
        rows.append(dict(
            compared_to=model, n=len(sub), median_LGE=float(sub['LGE'].median()), median_baseline=float(sub[model].median()),
            LGE_win_fraction=float((sub['LGE'] < sub[model]).mean()), median_diff_LGE_minus_baseline=float(diff.median()),
            wilcoxon_p_LGE_less=float(w_less), wilcoxon_p_two_sided=float(w_two)
        ))
    out = pd.DataFrame(rows)
    if not out.empty:
        out['holm_p_LGE_less'] = holm_correction(out['wilcoxon_p_LGE_less'].fillna(1).values)
        out['holm_p_two_sided'] = holm_correction(out['wilcoxon_p_two_sided'].fillna(1).values)
    return out.sort_values('LGE_win_fraction', ascending=False) if not out.empty else out


def friedman_tests(df, horizon=1):
    rows=[]
    for group, dg in df[df['horizon']==horizon].groupby('group'):
        wide = dg.pivot_table(index=['dataset','train_size'], columns='model', values='rank_MAE', aggfunc='median').dropna(axis=1, how='any')
        if wide.shape[0] >= 3 and wide.shape[1] >= 3:
            stat, p = stats.friedmanchisquare(*[wide[c].values for c in wide.columns])
            rows.append(dict(group=group, n_cases=wide.shape[0], n_models=wide.shape[1], friedman_stat=float(stat), p_value=float(p)))
    return pd.DataFrame(rows)


def lgs_threshold_sensitivity(df, thresholds=(0.55,0.60,0.65,0.70,0.75), horizon=1):
    # Uses LGS as a gate: if LGS >= threshold choose LGE, else choose best non-LGE by observed benchmark (oracle upper bound for gate usefulness)
    d = df[df['horizon']==horizon].copy()
    rows=[]
    for tau in thresholds:
        for key, dk in d.groupby(['dataset','train_size','horizon']):
            lge = dk[dk['model']=='LGE']
            if lge.empty:
                continue
            score = float(lge['LGS'].iloc[0])
            if score >= tau:
                chosen = lge.iloc[0]
                chosen_model='LGE'
            else:
                non = dk[dk['model']!='LGE'].sort_values('MAE')
                chosen = non.iloc[0]
                chosen_model=chosen['model']
            best = dk.sort_values('MAE').iloc[0]
            naive = dk[dk['model']=='Naive'].iloc[0] if (dk['model']=='Naive').any() else dk.iloc[0]
            rows.append(dict(threshold=tau, dataset=key[0], train_size=key[1], horizon=key[2], group=chosen['group'],
                             chosen_model=chosen_model, chosen_MAE=chosen['MAE'], best_MAE=best['MAE'], naive_MAE=naive['MAE'],
                             regret_vs_best=chosen['MAE']-best['MAE'], improvement_vs_naive=naive['MAE']-chosen['MAE']))
    out = pd.DataFrame(rows)
    if out.empty: return out
    return out.groupby('threshold', as_index=False).agg(
        median_chosen_MAE=('chosen_MAE','median'), median_regret_vs_best=('regret_vs_best','median'),
        mean_regret_vs_best=('regret_vs_best','mean'), median_improvement_vs_naive=('improvement_vs_naive','median'),
        LGE_selection_fraction=('chosen_model', lambda s: float((s=='LGE').mean())), n_cases=('chosen_MAE','count')
    )


def multilead_summary(df):
    d = df[df['model']=='LGE'].copy()
    if d.empty: return pd.DataFrame()
    return d.groupby(['group','horizon'], as_index=False).agg(
        median_MAE=('MAE','median'), median_RMSE=('RMSE','median'), median_R2=('R2','median'),
        mean_rank=('rank_MAE','mean'), n_cases=('MAE','count')
    ).sort_values(['group','horizon'])


def ablation_local_methods(df):
    methods=['Naive','Drift','LocalLinear','LogLinear','LGE']
    d=df[df['model'].isin(methods)].copy()
    if d.empty: return pd.DataFrame()
    return d.groupby(['horizon','model'], as_index=False).agg(
        median_MAE=('MAE','median'), mean_rank=('rank_MAE','mean'), median_time=('total_time','median'), n=('MAE','count')
    ).sort_values(['horizon','mean_rank'])
