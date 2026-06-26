from __future__ import annotations
import argparse, os, json, time, warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data_loader import generate_controlled_series, load_real_public_series, load_custom_csv_series
from src.models import DEFAULT_MODELS
from src.evaluation import evaluate_series, add_ranks
from src.statistics import (diagnostic_correlation, group_summary, real_dataset_summary,
    pairwise_lge_tests, friedman_tests, lgs_threshold_sensitivity, multilead_summary, ablation_local_methods)
from src.plots import plot_diagnostic_corr, plot_group_ranks, plot_accuracy_cost, plot_threshold, plot_multilead

warnings.filterwarnings('ignore')


def parse_args():
    p = argparse.ArgumentParser(description='ESWA final validation package for LGE-D')
    p.add_argument('--mode', choices=['quick','full'], default='quick')
    p.add_argument('--repeats', type=int, default=None)
    p.add_argument('--train_sizes', nargs='+', type=int, default=None)
    p.add_argument('--horizons', nargs='+', type=int, default=None)
    p.add_argument('--test_size', type=int, default=None)
    p.add_argument('--skip_ml', action='store_true')
    p.add_argument('--include_custom_csv', action='store_true')
    p.add_argument('--custom_csv_folder', default='data/custom_csv')
    p.add_argument('--output_dir', default='results')
    p.add_argument('--fig_dir', default='figures')
    p.add_argument('--max_lag', type=int, default=12)
    p.add_argument('--origin_stride', type=int, default=None, help='Evaluate every k-th forecast origin to speed up sweeps')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    if args.mode == 'quick':
        repeats = args.repeats if args.repeats is not None else 1
        train_sizes = args.train_sizes if args.train_sizes is not None else [3, 10]
        horizons = args.horizons if args.horizons is not None else [1, 3]
        test_size = args.test_size if args.test_size is not None else 80
        origin_stride = args.origin_stride if args.origin_stride is not None else 3
        models = ['LGE','Naive','Drift','LocalLinear','LogLinear','MA5','SES','Theta','ARIMA']
    else:
        repeats = args.repeats if args.repeats is not None else 5
        train_sizes = args.train_sizes if args.train_sizes is not None else [3,5,10,20,50,100]
        horizons = args.horizons if args.horizons is not None else [1,2,3,5,10]
        test_size = args.test_size if args.test_size is not None else 200
        origin_stride = args.origin_stride if args.origin_stride is not None else 5
        models = DEFAULT_MODELS.copy()
    if args.skip_ml:
        models = [m for m in models if m not in ['RandomForest','HGB','MLP']]

    print('=== LGE-D ESWA final validation ===')
    print('mode:', args.mode)
    print('repeats:', repeats)
    print('train_sizes:', train_sizes)
    print('horizons:', horizons)
    print('models:', models)
    print('origin_stride:', origin_stride)

    series = generate_controlled_series(n=900, repeats=repeats, seed=args.seed)
    real_series = load_real_public_series()
    series.extend(real_series)
    if args.include_custom_csv:
        custom = load_custom_csv_series(args.custom_csv_folder)
        series.extend(custom)
        print('custom csv series:', len(custom))
    print('series count:', len(series), 'real public:', len(real_series))

    rows = []
    total_jobs = len(series)*len(train_sizes)*len(horizons)
    t0 = time.perf_counter()
    pbar = tqdm(total=total_jobs, desc='Evaluating')
    for item in series:
        for ts in train_sizes:
            if len(item.values) <= ts + max(horizons) + 5:
                pbar.update(len(horizons)); continue
            for h in horizons:
                try:
                    rr = evaluate_series(item, train_size=ts, horizon=h, models=models, test_size=test_size, seed=args.seed, max_lag=args.max_lag, origin_stride=origin_stride)
                    rows.extend(rr)
                except Exception as e:
                    print('[WARN] evaluation failed:', item.name, ts, h, e)
                pbar.update(1)
    pbar.close()
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError('No results generated. Check datasets and parameters.')
    df = add_ranks(df)
    metrics_path = os.path.join(args.output_dir, 'metrics_all.csv')
    df.to_csv(metrics_path, index=False)

    # Summaries
    diag = diagnostic_correlation(df, horizon=1)
    gsum = group_summary(df[df['horizon']==1])
    rsum = real_dataset_summary(df[df['horizon']==1])
    fried = friedman_tests(df, horizon=1)
    pair_all = pairwise_lge_tests(df, group_filter=None, horizon=1)
    pair_geo = pairwise_lge_tests(df, group_filter='geometric_suitable', horizon=1)
    thresh = lgs_threshold_sensitivity(df, thresholds=[0.55,0.60,0.65,0.70,0.75], horizon=1)
    mlead = multilead_summary(df)
    ablate = ablation_local_methods(df)

    # Save CSVs
    out_map = {
        'diagnostic_correlation.csv': diag,
        'group_summary.csv': gsum,
        'real_dataset_summary.csv': rsum,
        'friedman_tests.csv': fried,
        'pairwise_lge_tests_all.csv': pair_all,
        'pairwise_lge_tests_geometric.csv': pair_geo,
        'lgs_threshold_sensitivity.csv': thresh,
        'multilead_stress_summary.csv': mlead,
        'ablation_local_methods.csv': ablate,
    }
    for fn, table in out_map.items():
        if table is not None:
            table.to_csv(os.path.join(args.output_dir, fn), index=False)

    # Excel workbook
    xlsx_path = os.path.join(args.output_dir, 'ESWA_Final_Tables.xlsx')
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as w:
        df.to_excel(w, sheet_name='metrics_all', index=False)
        for name, table in [('diagnostic_correlation',diag),('group_summary',gsum),('real_dataset_summary',rsum),('friedman_tests',fried),('pairwise_all',pair_all),('pairwise_geometric',pair_geo),('threshold_sensitivity',thresh),('multilead_stress',mlead),('ablation_local',ablate)]:
            if table is not None and not table.empty:
                table.to_excel(w, sheet_name=name[:31], index=False)

    # Figures
    plot_diagnostic_corr(diag, args.fig_dir)
    plot_group_ranks(gsum, args.fig_dir)
    plot_accuracy_cost(gsum, args.fig_dir)
    plot_threshold(thresh, args.fig_dir)
    plot_multilead(mlead, args.fig_dir)

    # Text summary for manuscript update
    summary_lines=[]
    summary_lines.append('LGE-D ESWA final validation summary')
    summary_lines.append(f'Generated at: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    summary_lines.append(f'Mode: {args.mode}; repeats={repeats}; train_sizes={train_sizes}; horizons={horizons}; test_size={test_size}; origin_stride={origin_stride}')
    summary_lines.append(f'Total runtime seconds: {time.perf_counter()-t0:.2f}')
    summary_lines.append(f'Total rows: {len(df)}; datasets: {df["dataset"].nunique()}; models: {df["model"].nunique()}')
    if not diag.empty:
        rho = diag['spearman_rho_LGS_vs_negative_rank'].dropna().iloc[0] if diag['spearman_rho_LGS_vs_negative_rank'].notna().any() else np.nan
        pval = diag['spearman_p'].dropna().iloc[0] if diag['spearman_p'].notna().any() else np.nan
        summary_lines.append(f'Diagnostic correlation: Spearman rho={rho:.4g}, p={pval:.4g}, n={len(diag)} datasets')
    if not gsum.empty and 'LGE' in set(gsum['model']):
        for group in gsum['group'].unique():
            row = gsum[(gsum['group']==group)&(gsum['model']=='LGE')]
            if not row.empty:
                r=row.iloc[0]
                summary_lines.append(f'LGE in {group}: median_MAE={r.median_MAE:.4g}, median_R2={r.median_R2:.4g}, mean_rank={r.mean_rank:.4g}, median_total_time={r.median_total_time:.4g}s')
    if not thresh.empty:
        best_tau = thresh.sort_values('median_regret_vs_best').iloc[0]
        summary_lines.append(f'Best threshold by median regret: tau={best_tau.threshold}, median regret={best_tau.median_regret_vs_best:.4g}, LGE selection fraction={best_tau.LGE_selection_fraction:.3g}')

    with open(os.path.join(args.output_dir, 'submission_numbers_summary.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines))
    manifest = dict(mode=args.mode, repeats=repeats, train_sizes=train_sizes, horizons=horizons, test_size=test_size, origin_stride=origin_stride, models=models,
                    output_dir=args.output_dir, fig_dir=args.fig_dir, total_rows=len(df), datasets=sorted(df['dataset'].unique().tolist()))
    with open(os.path.join(args.output_dir, 'run_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print('\n'.join(summary_lines))
    print('\nDone. Send me the full results/ and figures/ folders, especially:')
    print(' - results/ESWA_Final_Tables.xlsx')
    print(' - results/submission_numbers_summary.txt')
    print(' - results/diagnostic_correlation.csv')
    print(' - results/real_dataset_summary.csv')
    print(' - results/lgs_threshold_sensitivity.csv')
    print(' - figures/*.png')

if __name__ == '__main__':
    main()
