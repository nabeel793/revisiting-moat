"""Figures 1-3 of the report, made from the run files that MOAT_project.ipynb (or moat_project_pc.py) saves.

Usage:  python report_figures.py [--runs ../4_Results/run_files] [--out ../5_Figures/redrawn]
By default it writes to a new folder, so the figures of the paper in 5_Figures are never overwritten.

Every run file holds, for each method, an 11 x 11 x 2 table: for the model of node i (row) on the test rows of node j (column),
the share of normal rows without an alarm and the share of attack rows found. Attack accuracy is the mean of the two (Eq. 6 of MOAT),
and a pair (i, j), i != j, counts when it is above 70%. The script also writes numbers.txt with the counts quoted in the report.
"""
import argparse
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--runs', default=os.path.join(HERE, '..', '4_Results', 'run_files'),
                    help='folder with the run files (JSON)')
parser.add_argument('--out', default=os.path.join(HERE, '..', '5_Figures', 'redrawn'),
                    help='folder for the figures')
ARGS = parser.parse_args()
os.makedirs(ARGS.out, exist_ok=True)

SEEDS = [1, 2, 3]
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
                     'legend.fontsize': 7, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
BLUES = ['white', '#b6d5f8', '#519ced', '#0f4a96']          # pair in 0, 1, 2 or 3 of the seeds
ORANGE, TEXT, GRID = '#f47230', '#191919', '#e5e5e5'


def run_file(part, data, seed):
    """The same file names as in the notebook (section 8)."""
    return os.path.join(ARGS.runs, re.sub(r'[^A-Za-z0-9]+', '_', f'{part} {data} seed {seed}') + '.json')


# The pairs of the paper (MOAT, Fig. 5), as 'trained on - tested on'
PAPER = {'Plain': '3-2 8-1',
         'Bootstrapping': '1-8 1-9 2-3 2-4 3-2 4-2 4-3 5-6 5-7 5-10 5-11 6-5 6-7 6-10 6-11 7-9 8-1 9-7 10-7 10-9 10-11 11-10',
         'Averaging': '2-8 3-2 4-2 4-3 5-6 6-10 6-11 7-10 7-11 8-1 8-7 8-10 8-11 10-11',
         'Both (MOAT)': '1-8 1-9 2-1 2-3 2-4 3-2 4-2 4-3 5-2 5-3 5-6 6-5 6-7 6-8 6-10 6-11 7-10 7-11 8-7 8-10 8-11 9-1 9-8 10-1 10-7 '
                        '10-8 10-9 10-11 11-7 11-8 11-10'}
PAPER = {data: {tuple(map(int, pair.split('-'))) for pair in text.split()} for data, text in PAPER.items()}

# label in the report: (part of the notebook, data, method)
RUN = {'MOAT': ('cnn', 'Both (MOAT)', 'CNN, federated'),
       'Bootstrapping only': ('cnn', 'Bootstrapping', 'CNN, federated'),
       'Averaging only': ('cnn', 'Averaging', 'CNN, federated'),
       'Federated': ('cnn', 'Plain', 'CNN, federated'),
       'MOAT, 4x training': ('cnn 4x', 'Both (MOAT)', 'CNN, 4x training'),
       'CNN alone': ('cnn alone', 'Both (MOAT)', 'CNN alone'),
       'SVM, federated': ('svm federated', 'Both (MOAT)', 'SVM, federated')}
RUN.update({f'{model} alone': ('classical', 'Both (MOAT)', model) for model in ['DT', 'RF', 'KNN', 'NB', 'SVM', 'Voting']})


def result(label, seed):
    part, data, method = RUN[label]
    with open(run_file(part, data, seed)) as f:
        return np.array(json.load(f)['result'][method])


def pairs(r, mark=70):
    """The unseen pairs with attack accuracy above the mark."""
    accuracy = 100 * r.mean(2)
    return {(int(i) + 1, int(j) + 1) for i, j in np.argwhere(accuracy > mark) if i != j}


FOUND = {label: [pairs(result(label, seed)) for seed in SEEDS] for label in RUN}
PAPER_OF = {label: PAPER[RUN[label][1]] for label in RUN}


def in_most_seeds(label):
    """Pairs found in at least 2 of the 3 seeds."""
    counts = {}
    for found in FOUND[label]:
        for pair in found:
            counts[pair] = counts.get(pair, 0) + 1
    return {pair for pair, n in counts.items() if n >= 2}


def text(found):
    return ' '.join(f'{i}-{j}' for i, j in sorted(found))


# numbers quoted in the report
lines = []
for label, found in FOUND.items():
    paper = PAPER_OF[label]
    n = [len(x) for x in found]
    same = [len(x & paper) for x in found]
    every = set.intersection(*found)
    lines.append(f'{label:20s} pairs {np.mean(n):5.1f} {n}  same as the paper {np.mean(same):5.1f}  '
                 f'in every seed {len(every)} ({len(every & paper)} of the paper)  '
                 f'in any seed {len(set.union(*found))} ({len(set.union(*found) & paper)} of the paper)')
paper_pairs = sum(len(PAPER[data]) for data in PAPER)
every = sum(len(set.intersection(*FOUND[label]) & PAPER_OF[label]) for label in ['MOAT', 'Bootstrapping only', 'Averaging only', 'Federated'])
anyone = sum(len(set.union(*FOUND[label]) & PAPER_OF[label]) for label in ['MOAT', 'Bootstrapping only', 'Averaging only', 'Federated'])
lines += ['', f'Paper pairs of the four setups: {paper_pairs}; found in every seed {every}, in at least one seed {anyone}',
          f"MOAT pairs never found: {text(PAPER['Both (MOAT)'] - set.union(*FOUND['MOAT']))}",
          f"Extra MOAT pairs in every seed: {text(set.intersection(*FOUND['MOAT']) - PAPER['Both (MOAT)'])}", '',
          'Pairs found in at least 2 of the 3 seeds:']
for a, b in [('MOAT', 'SVM, federated'), ('CNN alone', 'SVM alone'), ('CNN alone', 'MOAT'), ('MOAT, 4x training', 'MOAT')]:
    A, B = in_most_seeds(a), in_most_seeds(b)
    lines.append(f'  {a} ({len(A)}) and {b} ({len(B)}): {len(A & B)} in both')
four = in_most_seeds('MOAT, 4x training')
lines += [f"  MOAT, 4x training: {len(four & PAPER['Both (MOAT)'])} of its {len(four)} are pairs of the paper; "
          f"paper pairs missing: {text(PAPER['Both (MOAT)'] - four)}",
          f"  CNN alone: {text(in_most_seeds('CNN alone'))}",
          f"  added by sharing (MOAT minus CNN alone): {text(in_most_seeds('MOAT') - in_most_seeds('CNN alone'))}"]
with open(os.path.join(ARGS.out, 'numbers.txt'), 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('\n'.join(lines))


def heat_maps(labels, file):
    """One 11 x 11 map per label: shade = in how many seeds the pair is above 70%, dot = pair of the paper."""
    fig, axes = plt.subplots(1, len(labels), figsize=(7.16, 2.35), constrained_layout=True)
    for ax, label in zip(axes, labels):
        count = np.zeros((11, 11), int)
        for found in FOUND[label]:
            for i, j in found:
                count[i - 1, j - 1] += 1
        ax.imshow(count, cmap=ListedColormap(BLUES), vmin=0, vmax=3)
        for i, j in PAPER_OF[label]:
            ax.plot(j - 1, i - 1, 'o', markersize=3.2, color=ORANGE, markeredgecolor='white', markeredgewidth=0.5)
        ax.set_xticks(range(11), range(1, 12))
        ax.set_yticks(range(11), range(1, 12))
        ax.set_xticks(np.arange(-0.5, 11), minor=True)
        ax.set_yticks(np.arange(-0.5, 11), minor=True)
        ax.grid(which='minor', color='#dcdcdc', linewidth=0.4)
        ax.tick_params(which='both', length=0, pad=1.5)
        for side in ax.spines.values():
            side.set_linewidth(0.5)
        n = np.mean([len(x) for x in FOUND[label]])
        same = np.mean([len(x & PAPER_OF[label]) for x in FOUND[label]])
        ax.set_title(f'{label}\n{n:.1f} pairs, {same:.1f} in the paper ({len(PAPER_OF[label])})')
        ax.set_xlabel('Tested on attack')
    axes[0].set_ylabel('Trained on attack')
    handles = [Patch(facecolor=BLUES[k], edgecolor='#999999', linewidth=0.4, label=f'pair in {k} of 3 seeds') for k in (1, 2, 3)]
    handles.append(Line2D([], [], marker='o', linestyle='', markersize=4, color=ORANGE, markeredgecolor='white', label='pair of the paper'))
    fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(ARGS.out, f'{file}.{ext}'), dpi=200)
    plt.close(fig)


heat_maps(['MOAT', 'Bootstrapping only', 'Averaging only', 'Federated'], 'reproduction')                 # Fig. 1
heat_maps(['MOAT, 4x training', 'CNN alone', 'SVM, federated', 'SVM alone'], 'comparison')             # Fig. 2

# Fig. 3: pairs on MOAT's data for every model; dark part = pairs that are also pairs of the paper
GROUPS = [('Shared with FedAvg', ['MOAT', 'MOAT, 4x training', 'SVM, federated']),
          ('Every node alone', ['CNN alone', 'DT alone', 'SVM alone', 'KNN alone', 'Voting alone', 'RF alone', 'NB alone'])]
NAME = {'MOAT': 'CNN', 'MOAT, 4x training': 'CNN, 4x training', 'SVM, federated': 'Linear SVM', 'CNN alone': 'CNN',
        'DT alone': 'DT', 'SVM alone': 'Linear SVM', 'KNN alone': 'KNN', 'Voting alone': 'Voting (all five)', 'RF alone': 'RF',
        'NB alone': 'NB'}
rows, heads, y = [], [], 0
for head, labels in GROUPS:
    heads.append((y, head))
    y += 0.9
    for label in labels:
        rows.append((y, label))
        y += 1
    y += 0.4
fig, ax = plt.subplots(figsize=(3.5, 3.3), constrained_layout=True)
for yi, label in rows:
    n = [len(x) for x in FOUND[label]]
    same = [len(x & PAPER_OF[label]) for x in FOUND[label]]
    ax.barh(yi, np.mean(same), height=0.7, color='#0f4a96')
    ax.barh(yi, np.mean(n) - np.mean(same), left=np.mean(same), height=0.7, color='#9cc5f4')
    ax.hlines(yi, min(n), max(n), color=TEXT, linewidth=0.8)
    ax.text(max(np.mean(n), max(n)) + 0.6, yi, f'{np.mean(n):.1f}', va='center', fontsize=6.5, color=TEXT, zorder=4,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
for yi, head in heads:
    ax.text(-0.5, yi, head, va='center', ha='left', fontsize=7, fontweight='bold', color=TEXT)
ax.axvline(31, color=TEXT, linestyle='--', linewidth=0.8, zorder=1)
ax.set_yticks([yi for yi, _ in rows], [NAME[label] for _, label in rows])
ax.set_ylim(y - 0.2, -0.6)
ax.set_xlim(0, 47)
ax.set_xlabel('Unseen pairs above 70% (of 110), mean of 3 seeds')
ax.xaxis.grid(True, color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
ax.tick_params(length=0, colors=TEXT)
for side in ('top', 'right', 'left'):
    ax.spines[side].set_visible(False)
fig.legend(handles=[Patch(color='#0f4a96', label='also a pair of the paper'), Patch(color='#9cc5f4', label='other pairs'),
                    Line2D([], [], color=TEXT, linewidth=0.8, label='lowest to highest seed'),
                    Line2D([], [], color=TEXT, linewidth=0.8, linestyle='--', label='the paper (31)')],
           loc='outside lower center', ncol=2, frameon=False, fontsize=6)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(ARGS.out, f'extension_bars.{ext}'), dpi=200)
plt.close(fig)
print('Figures written to', os.path.abspath(ARGS.out))
