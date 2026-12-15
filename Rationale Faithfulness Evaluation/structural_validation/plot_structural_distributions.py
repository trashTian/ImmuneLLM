#!/usr/bin/env python3
"""Plot the frozen Appendix E per-complex structural scores.
Colors sampled from ImmuneLLM Figure 1 in output(5).pdf.
Requires pandas and matplotlib. Does not recompute any scores.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

# (CSV method, displayed label, fill color)
# Blue: rule-augmented corpus; cream: tokenizer/embeddings;
# green: sequence encoder and Q-Former in the main pipeline.
METHODS = [
    ('Random-5', 'Random-5', '#5DACE1'),
    ('Length-matched random', 'Length-matched\nrandom', '#5DACE1'),
    ('All CDR3', 'All CDR3', '#FCF7DE'),
    ('Central five', 'Central five', '#FCF7DE'),
    ('ImmuneLLM (invalid citations penalized)', 'ImmuneLLM', '#A8D08B'),
]
EDGE = '#424242'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=Path('pdb_structural_evaluation/per_complex_methods.csv'))
    parser.add_argument('--output', type=Path, default=Path('structural_distributions'))
    parser.add_argument('--width', type=float, default=3.55,
                        help='Figure width in inches')
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    needed = {'pdbid', 'method', 'recall', 'precision'}
    if not needed.issubset(df.columns):
        raise ValueError(f'Missing columns: {needed - set(df.columns)}')
    groups = []
    ids = None
    for key, label, color in METHODS:
        g = df.loc[df['method'].eq(key)].sort_values('pdbid')
        if len(g) != 132 or g['pdbid'].duplicated().any():
            raise ValueError(f'{key}: expected 132 unique complexes, got {len(g)}')
        if ids is None:
            ids = g['pdbid'].tolist()
        elif g['pdbid'].tolist() != ids:
            raise ValueError(f'{key}: PDB IDs do not match')
        values = g[['recall', 'precision']].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f'{key}: scores must be finite and in [0, 1]')
        groups.append(values * 100)
        print(f'{label.replace(chr(10), " "):24s} N={len(g)}  '
              f'Recall={values[:,0].mean()*100:.2f}%  Precision={values[:,1].mean()*100:.2f}%')

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 7.5,
        'axes.labelsize': 8,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'axes.linewidth': 0.65,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.facecolor': 'white',
    })
    fig, axes = plt.subplots(1, 2, figsize=(args.width, 2.2), sharey=True)
    positions = np.arange(1, len(METHODS) + 1)
    for j, (ax, xlabel) in enumerate(zip(axes, ['Recall (%)', 'Precision (%)'])):
        bp = ax.boxplot([v[:, j] for v in groups], positions=positions,
                        vert=False, widths=0.54, patch_artist=True,
                        whis=1.5, showfliers=True, showmeans=False,
                        boxprops={'edgecolor': EDGE, 'linewidth': 0.85},
                        medianprops={'color': '#252525', 'linewidth': 1.1},
                        whiskerprops={'color': EDGE, 'linewidth': 0.75},
                        capprops={'color': EDGE, 'linewidth': 0.75},
                        flierprops={'marker': 'o', 'markersize': 2.2,
                                    'markerfacecolor': 'none', 'markeredgecolor': EDGE,
                                    'markeredgewidth': 0.55})
        for patch, (_, _, color) in zip(bp['boxes'], METHODS):
            patch.set_facecolor(color)
        ax.set_xlim(-3, 103)
        ax.set_ylim(0.5, len(METHODS) + 0.5)
        ax.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
        ax.set_xlabel(xlabel, labelpad=3)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E7E6E6', linewidth=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='both', length=2.3, width=0.6, pad=2)
        ax.tick_params(axis='y', length=0, labelleft=(j == 0))
    axes[0].set_yticks(positions, [m[1] for m in METHODS])
    axes[0].invert_yaxis()
    for tick in axes[0].get_yticklabels():
        if tick.get_text() == 'ImmuneLLM':
            tick.set_fontweight('bold')
    fig.subplots_adjust(left=0.30, right=0.975, bottom=0.17, top=0.965, wspace=0.19)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix('.pdf'), bbox_inches='tight', pad_inches=0.04)
    fig.savefig(args.output.with_suffix('.png'), dpi=600, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


if __name__ == '__main__':
    main()
