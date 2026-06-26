from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_diagnostic_corr(diag_df, outdir):
    ensure_dir(outdir)
    if diag_df is None or diag_df.empty:
        return
    plt.figure(figsize=(8,5.5))
    for group, dg in diag_df.groupby('group'):
        plt.scatter(dg['LGS'], dg['LGE_rank'], label=group, s=70)
    plt.gca().invert_yaxis()
    plt.xlabel('Local Geometric Score (LGS)')
    plt.ylabel('LGE average rank (lower is better)')
    plt.title('Suitability diagnostic vs LGE performance')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fig_diagnostic_lgs_vs_lge_rank.png'), dpi=300)
    plt.close()


def plot_group_ranks(group_summary, outdir):
    ensure_dir(outdir)
    if group_summary is None or group_summary.empty:
        return
    for group, dg in group_summary.groupby('group'):
        dg = dg.sort_values('mean_rank')
        plt.figure(figsize=(9,4.8))
        plt.bar(dg['model'], dg['mean_rank'])
        plt.xticks(rotation=90)
        plt.ylabel('Average rank; lower is better')
        plt.title(f'Average model ranks: {group}')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'fig_average_ranks_{group}.png'), dpi=300)
        plt.close()


def plot_accuracy_cost(group_summary, outdir):
    ensure_dir(outdir)
    if group_summary is None or group_summary.empty:
        return
    for group, dg in group_summary.groupby('group'):
        plt.figure(figsize=(8,5.5))
        for _, r in dg.iterrows():
            x=max(r['median_total_time'], 1e-8); y=max(r['median_MAE'], 1e-8)
            plt.scatter(x, y, s=60)
            plt.text(x, y, str(r['model']), fontsize=8)
        plt.xscale('log'); plt.yscale('log')
        plt.xlabel('Median total time, seconds (log)')
        plt.ylabel('Median MAE (log)')
        plt.title(f'Accuracy-cost trade-off: {group}')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'fig_accuracy_cost_{group}.png'), dpi=300)
        plt.close()


def plot_threshold(threshold_df, outdir):
    ensure_dir(outdir)
    if threshold_df is None or threshold_df.empty:
        return
    plt.figure(figsize=(7,4.5))
    plt.plot(threshold_df['threshold'], threshold_df['median_regret_vs_best'], marker='o', label='Median regret vs best')
    plt.plot(threshold_df['threshold'], threshold_df['LGE_selection_fraction'], marker='o', label='LGE selection fraction')
    plt.xlabel('LGS threshold')
    plt.title('LGS threshold sensitivity')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fig_lgs_threshold_sensitivity.png'), dpi=300)
    plt.close()


def plot_multilead(multilead_df, outdir):
    ensure_dir(outdir)
    if multilead_df is None or multilead_df.empty:
        return
    plt.figure(figsize=(8,5))
    for group, dg in multilead_df.groupby('group'):
        plt.plot(dg['horizon'], dg['median_MAE'], marker='o', label=group)
    plt.xlabel('Forecast horizon')
    plt.ylabel('LGE median MAE')
    plt.title('Multi-lead stress test for LGE')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fig_multilead_stress_lge.png'), dpi=300)
    plt.close()
