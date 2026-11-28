"""Box plots of LVE, |FDD| and MOD per model (Figure 5.1).

Reads results/metrics_results_canonical.csv (run_canonical_metrics.py). Each box
is the interquartile range of the 1609 clips, with the median as a line and the
mean as a diamond; the whiskers reach 1.5 times the interquartile range. Each
panel is cut a little above its highest whisker, and the number of clips left
out is written above their box. Labels are in Spanish.

    python -m scripts.figures.make_expression_boxplots [--out-dir DIR]
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.protocol_utils import FIGURES_DIR, RESULTS_DIR

mpl.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

MODELS = [('artalk', 'ARTalk'), ('dpt', 'DiffPoseTalk'), ('codetalker', 'CodeTalker'), ('multitalk', 'MultiTalk')]
METRICS = [('lve', 'LVE (mm)'), ('fdd', '$|$FDD$|$ (mm)'), ('mod', 'MOD (mm)')]
C_BOX, C_EDGE, C_MEAN, C_OUT = '#e2e8f0', '#334155', '#7c3aed', '#94a3b8'


def upper_whisker(v):
    q1, q3 = np.percentile(v, [25, 75])
    return min(v.max(), q3 + 1.5 * (q3 - q1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out-dir', type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    df = pd.read_csv(RESULTS_DIR / 'metrics_results_canonical.csv')
    df['fdd'] = df['fdd'].abs()

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), gridspec_kw=dict(wspace=0.45))
    for ax, (col, label) in zip(axes, METRICS):
        data = [df.loc[df.model == m, col].values * 1000 for m, _ in MODELS]  # m to mm
        ax.boxplot(
            data, widths=0.6, patch_artist=True, showmeans=True,
            boxprops=dict(facecolor=C_BOX, edgecolor=C_EDGE, linewidth=0.6),
            medianprops=dict(color=C_EDGE, linewidth=1.0),
            whiskerprops=dict(color=C_EDGE, linewidth=0.6),
            capprops=dict(color=C_EDGE, linewidth=0.6),
            meanprops=dict(marker='D', markersize=3, markerfacecolor=C_MEAN, markeredgecolor=C_MEAN),
            flierprops=dict(marker='o', markersize=1.2, markerfacecolor=C_OUT, markeredgecolor='none', alpha=0.5),
        )
        ax.set_xticks(range(1, len(MODELS) + 1))
        ax.set_xticklabels([name for _, name in MODELS], rotation=35, ha='right')
        ax.set_ylabel(label)

        top = 1.25 * max(upper_whisker(v) for v in data)
        ax.set_ylim(0, top)
        for i, v in enumerate(data, start=1):
            out = int((v > top).sum())
            if out:
                ax.text(i, top, f'+{out}', fontsize=6.5, ha='center', va='bottom', color='#64748b')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / 'fig_expresion_boxplots.pdf'
    fig.savefig(out, bbox_inches='tight')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
