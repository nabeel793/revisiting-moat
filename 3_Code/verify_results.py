"""Check every number of the final paper against the saved run files, and the saved result tables against a recomputation.

Usage:  python verify_results.py [--runs ../4_Results/run_files] [--saved ../4_Results/tables] [--out ../4_Results/number_check]
                                 [--local ../4_Results/PC_result] [--zip moat_results_full.zip]
  --runs   the 63 run files of the main runs (Google Colab)
  --saved  the result tables saved by the main runs
  --local  the re-run of the same 63 runs on a local PC with a GPU (Section V-F of the paper): a results folder with runs/ and the
           saved tables, exactly as the code writes it. Skipped if the folder is missing.
  --zip    optional: the original Colab archive, for the write times
A new full run:  python verify_results.py --runs <out>/moat_results/full/runs --saved <out>/moat_results/full
                                          --zip <out>/moat_results_full.zip --out <a new folder>
(numbers of the paper that the new run does not give show as FAIL).

Needs only numpy. Nothing is trained: every number is recomputed from the saved 11 x 11 x 2 result tables (for the model of node i on the
test rows of node j: the share of normal rows without an alarm, and the share of attack rows found), with the same rules as the notebook.
Writes checks.csv (one line per number of the paper), saved_tables.csv (the saved CSV files against the recomputation), provenance.csv
(when each run file was written on Colab; only with --zip), split.csv (the node split, worked out from the class sizes), false_alarms.csv,
colab_vs_local_gpu.csv and local_gpu_identity.csv (the two machines compared; only with --local), and summary.txt.
"""
import argparse
import csv
import json
import math
import os
import re
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.join(HERE, '..')
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--runs', default=os.path.join(TOP, '4_Results', 'run_files'))
parser.add_argument('--saved', default=os.path.join(TOP, '4_Results', 'tables'))
parser.add_argument('--local', default=os.path.join(TOP, '4_Results', 'PC_result'),
                    help='the re-run on a local GPU: a results folder with runs/ and the saved tables (skipped if missing)')
parser.add_argument('--zip', default=None, help='optional: the Colab archive moat_results_full.zip, to check when each run '
                                                'file was written (it is kept in MOAT_Final_Project, not here)')
parser.add_argument('--out', default=os.path.join(TOP, '4_Results', 'number_check'))
ARGS = parser.parse_args()
os.makedirs(ARGS.out, exist_ok=True)

SEEDS = [1, 2, 3]
DATA = ['Plain', 'Bootstrapping', 'Averaging', 'Both (MOAT)']
EPOCHS = {'Plain': 0.5, 'Bootstrapping': 0.125, 'Averaging': 0.5, 'Both (MOAT)': 0.125}
MODELS = ['DT', 'RF', 'KNN', 'NB', 'SVM']
VARIANTS = ['PCA, 10 parts', 'PCA, 20 parts', 'without port', 'without flags', 'without timing', 'without rates and windows',
            'without sizes and counts']
COUNTS = [2273097, 1966, 128027, 10293, 231073, 5499, 5796, 7938, 158930, 5897, 1507, 652]   # normal rows, attacks 1-11
PAPER = {'Plain': '3-2 8-1',
         'Bootstrapping': '1-8 1-9 2-3 2-4 3-2 4-2 4-3 5-6 5-7 5-10 5-11 6-5 6-7 6-10 6-11 7-9 8-1 9-7 10-7 10-9 10-11 11-10',
         'Averaging': '2-8 3-2 4-2 4-3 5-6 6-10 6-11 7-10 7-11 8-1 8-7 8-10 8-11 10-11',
         'Both (MOAT)': '1-8 1-9 2-1 2-3 2-4 3-2 4-2 4-3 5-2 5-3 5-6 6-5 6-7 6-8 6-10 6-11 7-10 7-11 8-7 8-10 8-11 9-1 9-8 10-1 10-7 '
                        '10-8 10-9 10-11 11-7 11-8 11-10'}
PAPER = {data: {tuple(map(int, pair.split('-'))) for pair in text.split()} for data, text in PAPER.items()}
PAPER_BANDS = {'Plain': (2, 0, 0), 'Bootstrapping': (9, 4, 9), 'Averaging': (3, 8, 3), 'Both (MOAT)': (17, 7, 7)}


def file_of(part, name, seed, runs=None):
    return os.path.join(runs or ARGS.runs, re.sub(r'[^A-Za-z0-9]+', '_', f'{part} {name} seed {seed}') + '.json')


# ------------------------------------------------------------------ load every run file
PARTS = ([('cnn', d) for d in DATA] + [('cnn alone', 'Both (MOAT)'), ('cnn 4x', 'Both (MOAT)')] +
         [(p, d) for p in ('classical', 'svm federated') for d in DATA] + [('features', v) for v in VARIANTS])


def load_runs(runs):
    """(method, data, seed) -> 11 x 11 x 2 array; (part, name, seed) -> the whole file."""
    res, raw = {}, {}
    for part, name in PARTS:
        for seed in SEEDS:
            with open(file_of(part, name, seed, runs)) as f:
                r = json.load(f)
            raw[(part, name, seed)] = r
            for method, result in r['result'].items():
                res[(method, 'Both (MOAT)' if part == 'features' else name, seed)] = np.array(result, dtype=float)
    assert len(raw) == 63, len(raw)
    return res, raw


RES, RAW = load_runs(ARGS.runs)


def acc(r):
    return 100 * r.mean(2)


def pairs(r, mark=70):
    return {(int(i) + 1, int(j) + 1) for i, j in np.argwhere(acc(r) > mark) if i != j}


def bands(r):
    a = acc(r)
    np.fill_diagonal(a, 0)
    return [int(((a > lo) & (a <= hi)).sum()) for lo, hi in ((90, 100), (80, 90), (70, 80))]


def own(r):
    return round(float(acc(r).diagonal().mean()), 1)


def found(method, data, res=None):
    res = RES if res is None else res
    return [pairs(res[(method, data, s)]) for s in SEEDS]


def in_two(method, data, res=None):
    sets = found(method, data, res)
    return {p for p in set.union(*sets) if sum(p in s for s in sets) >= 2}


MEASURE = {'pairs': lambda r, d: len(pairs(r)), 'same': lambda r, d: len(pairs(r) & PAPER[d]), 'own': lambda r, d: own(r)}


def values(method, data, what, res=None):
    res = RES if res is None else res
    return [MEASURE[what](res[(method, data, s)], data) for s in SEEDS]


def mean(method, data, what, res=None):
    return float(np.mean(values(method, data, what, res)))


def spread(v):
    """As in the notebook: mean of the seeds, lowest and highest seed in brackets."""
    v = list(v)
    return f'{np.mean(v):.1f}' + (f' ({min(v):g}-{max(v):g})' if len(v) > 1 else '')


def text(pset):
    return ' '.join(f'({i},{j})' for i, j in sorted(pset))


# ------------------------------------------------------------------ 1. the saved tables against a recomputation
saved_rows = []
METHODS = ['CNN, federated', 'CNN alone', 'CNN, 4x training', 'SVM, federated'] + MODELS + ['Voting']
LABEL = {('CNN, federated', 'Plain'): 'Federated', ('CNN, federated', 'Bootstrapping'): 'Bootstrapping only',
         ('CNN, federated', 'Averaging'): 'Averaging only', ('CNN, federated', 'Both (MOAT)'): 'MOAT',
         ('CNN alone', 'Both (MOAT)'): 'MOAT, every node alone', ('CNN, 4x training', 'Both (MOAT)'): 'MOAT, 4x training per round'}
FEATURES_LEFT = {'all features': 78, 'PCA, 10 parts': 10, 'PCA, 20 parts': 20, 'without port': 77, 'without flags': 66,
                 'without timing': 55, 'without rates and windows': 65, 'without sizes and counts': 49}


def compare_table(name, path, recomputed):
    """recomputed: {(row key, column): string}. Compares every cell of the saved CSV."""
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    n_same = n_all = 0
    for row in body:
        for col, cell in zip(head[1:], row[1:]):
            key = (row[0], col)
            if key in recomputed:
                n_all += 1
                ok = str(recomputed[key]) == cell
                n_same += ok
                if not ok:
                    saved_rows.append(dict(table=name, row=row[0], column=col, saved=cell, recomputed=recomputed[key], status='DIFFERS'))
    saved_rows.append(dict(table=name, row='(all)', column='(all)', saved=f'{n_all} cells', recomputed=f'{n_same} equal',
                           status='PASS' if n_same == n_all and n_all else 'FAIL'))


def check_saved(res, raw, saved, tag=''):
    """Compare the tables that a run saved with a recomputation from its run files. Returns the saved cost.csv as a dict."""
    def saved_file(sub, name):
        """Flat in <saved> (as in 4_Results/tables, and as a new run writes it) or in <saved>/<sub>/ (MOAT_Final_Project)."""
        path = os.path.join(saved, sub, name)
        return path if os.path.exists(path) else os.path.join(saved, name)

    # all_runs.csv: method, data, seed, pairs, same, own
    with open(saved_file('Seed_Results', 'all_runs.csv'), newline='', encoding='utf-8') as f:
        all_runs = list(csv.DictReader(f))
    n_ok = 0
    for row in all_runs:
        r = res[(row['method'], row['data'], int(row['seed']))]
        ok = (int(row['pairs']) == len(pairs(r)) and int(row['same']) == len(pairs(r) & PAPER[row['data']])
              and float(row['own']) == own(r))
        n_ok += ok
        if not ok:
            saved_rows.append(dict(table=tag + 'all_runs.csv', row=f"{row['method']} {row['data']} {row['seed']}", column='pairs/same/own',
                                   saved=f"{row['pairs']}/{row['same']}/{row['own']}", recomputed=f'{len(pairs(r))}/-/{own(r)}',
                                   status='DIFFERS'))
    saved_rows.append(dict(table=tag + 'all_runs.csv', row='(all)', column='(all)', saved=f'{len(all_runs)} rows',
                           recomputed=f'{n_ok} equal', status='PASS' if n_ok == len(all_runs) == 102 else 'FAIL'))  # 18 CNN, 72 classical, 12 SVM

    # extension_{pairs,same,own}.csv: method x data, 'mean (low-high)'
    for what in ('pairs', 'same', 'own'):
        rec = {}
        for m in METHODS:
            for d in DATA:
                if (m, d, 1) in res:
                    rec[(m, d)] = spread(values(m, d, what, res))
        compare_table(f'{tag}extension_{what}.csv', saved_file('Evaluation_Metrics', f'extension_{what}.csv'), rec)

    # reproduction.csv
    rec = {}
    for (m, d), label in LABEL.items():
        rs = [res[(m, d, s)] for s in SEEDS]
        rec[(label, 'paper: pairs (>90, 80-90, 70-80%)')] = f'{len(PAPER[d])} {PAPER_BANDS[d]}'
        rec[(label, 'here: pairs per seed')] = ', '.join(str(len(pairs(r))) for r in rs)
        rec[(label, 'mean (range)')] = spread(len(pairs(r)) for r in rs)
        rec[(label, 'mean (>90, 80-90, 70-80%)')] = ', '.join(f'{v:.1f}' for v in np.mean([bands(r) for r in rs], axis=0))
        rec[(label, 'the same as the paper')] = spread(len(pairs(r) & PAPER[d]) for r in rs)
        rec[(label, 'own attack (%)')] = spread(own(r) for r in rs)
    compare_table(tag + 'reproduction.csv', saved_file('Evaluation_Metrics', 'reproduction.csv'), rec)

    # fewer_features.csv
    rec = {}
    for v, number in FEATURES_LEFT.items():
        m = 'RF' if v == 'all features' else v
        rs = [res[(m, 'Both (MOAT)', s)] for s in SEEDS]
        rec[(v, 'how many')] = str(number)
        rec[(v, 'unseen pairs')] = spread(len(pairs(r)) for r in rs)
        rec[(v, 'the same as the paper')] = spread(len(pairs(r) & PAPER['Both (MOAT)']) for r in rs)
        rec[(v, 'own attack (%)')] = spread(own(r) for r in rs)
    compare_table(tag + 'fewer_features.csv', saved_file('Evaluation_Metrics', 'fewer_features.csv'), rec)

    # cost.csv: the rows of the classical models can be recomputed from the run files (mean over all nodes, setups and seeds)
    cost = {}
    with open(saved_file('Evaluation_Metrics', 'cost.csv'), newline='', encoding='utf-8') as f:
        for row in csv.reader(f):
            cost[row[0]] = row[1:]
    rec = {}
    for m in MODELS:
        c = {k: [] for k in ('train_s', 'predict_ms', 'size_mb')}
        for d in DATA:
            for s in SEEDS:
                for k in c:
                    c[k] += raw[('classical', d, s)]['cost'][m][k]
        rec[(m, 'training (s per node)')] = str(round(np.mean(c['train_s']), 2))
        rec[(m, 'prediction (ms per 1,000 rows)')] = str(round(np.mean(c['predict_ms']), 3))
        rec[(m, 'size (KB per node)')] = str(round(1000 * np.mean(c['size_mb']), 1))
    compare_table(tag + 'cost.csv (classical rows)', saved_file('Evaluation_Metrics', 'cost.csv'), rec)
    return cost


COST = check_saved(RES, RAW, ARGS.saved)

# ------------------------------------------------------------------ 2. the node split, from the class sizes alone
n = COUNTS[0]
split_rows, train_boot = [], []
for k in range(11):
    normal = int((k + 1) / 11 * n) - int(k / 11 * n)
    attack = COUNTS[k + 1]
    copies = math.ceil(normal / attack)
    tiled = attack * copies
    a = int(0.8 * tiled)
    test_part = range(int(0.8 * tiled) + int(0.1 * tiled), int(0.8 * tiled) + 2 * int(0.1 * tiled))
    trained_originals = len({i % attack for i in range(a)}) if a < attack else attack
    copied_share = 100.0 if a >= attack else 100 * sum(i % attack < a for i in test_part) / len(test_part)
    train_boot.append(int(0.8 * normal) + a)
    split_rows.append(dict(node=k + 1, normal_rows=normal, attack_rows=attack, copies=copies,
                           test_attack_rows_without_bootstrapping=int(0.1 * attack),
                           test_attack_rows_with_bootstrapping=min(int(0.1 * tiled), 5000),
                           attack_rows_seen_in_training_with_bootstrapping=trained_originals,
                           test_attack_rows_that_are_training_copies_pct=round(copied_share, 1),
                           training_rows_with_bootstrapping=int(0.8 * normal) + a))
MOAT_NODE_ROWS = 20 * 0.125 * np.mean(train_boot)

# ------------------------------------------------------------------ 3. false alarms and detection rates
def fpr_own(r):
    return 100 * (1 - r[..., 0].diagonal().mean())


def fpr_all(r):
    return 100 * (1 - r[..., 0].mean())


def tpr_unseen(r):
    off = ~np.eye(11, dtype=bool)
    return 100 * r[..., 1][off].mean()


def tpr_own(r):
    return 100 * r[..., 1].diagonal().mean()


alarm_rows = []
for m in METHODS:
    for d in DATA:
        if (m, d, 1) in RES:
            rs = [RES[(m, d, s)] for s in SEEDS]
            alarm_rows.append(dict(method=m, data=d,
                                   false_alarms_own_test_rows_pct=' / '.join(f'{fpr_own(r):.2f}' for r in rs),
                                   false_alarms_own_mean=round(np.mean([fpr_own(r) for r in rs]), 2),
                                   false_alarms_all_test_rows_mean=round(np.mean([fpr_all(r) for r in rs]), 2),
                                   own_attack_rows_found_mean=round(np.mean([tpr_own(r) for r in rs]), 1),
                                   unseen_attack_rows_found_mean=round(np.mean([tpr_unseen(r) for r in rs]), 1)))
ALARM = {(r['method'], r['data']): r for r in alarm_rows}

# ------------------------------------------------------------------ 4. provenance: when each run file was written on Colab
prov_rows = []
if ARGS.zip:
    with zipfile.ZipFile(ARGS.zip) as z:
        infos = sorted((i for i in z.infolist() if i.filename.endswith('.json')), key=lambda i: i.date_time)
        previous = None
        for i in infos:
            name = os.path.basename(i.filename)
            t = np.datetime64('%04d-%02d-%02dT%02d:%02d:%02d' % i.date_time)
            minutes = json.loads(z.read(i)).get('minutes')
            same_file = open(os.path.join(ARGS.runs, name), 'rb').read() == z.read(i)
            gap = None if previous is None else (t - previous) / np.timedelta64(1, 'm')
            prov_rows.append(dict(file=name, written=str(t).replace('T', ' '), minutes_recorded=round(minutes, 2),
                                  minutes_since_previous_file=None if gap is None else round(gap, 1),
                                  identical_to_copy_in_runs=same_file))
            previous = t

# ------------------------------------------------------------------ 5. every number of the paper
checks = []


def decimals(printed):
    return len(printed.split('.')[1]) if '.' in printed else 0


def check(where, claim, printed, value, kind='round'):
    """kind round: the value rounds to the printed number; about: within 2%; exact: equal as text; set: equal as sets."""
    if kind == 'round':
        p = float(printed.replace(',', ''))
        ok = abs(round(float(value), decimals(printed)) - p) < 1e-9
        shown = f'{float(value):,.{decimals(printed) + 2}f}'
    elif kind == 'about':
        p = float(printed.replace(',', ''))
        ok = abs(float(value) - p) <= 0.02 * abs(p)
        shown = f'{float(value):,.2f}'
    elif kind == 'set':
        ok, shown = value == printed, text(value)
        printed = text(printed)
    else:
        ok, shown = str(value) == printed, str(value)
    checks.append(dict(where=where, claim=claim, paper=printed, recomputed=shown, status='PASS' if ok else 'FAIL'))


def check_pilot(where, claim, printed, source):
    checks.append(dict(where=where, claim=claim, paper=printed, recomputed=source, status='NOT IN RUN FILES'))


F_, A_ = 'CNN, federated', 'CNN alone'
B = 'Both (MOAT)'
paper_union = sum(len(set.union(*found(F_, d)) & PAPER[d]) for d in DATA)
paper_every = sum(len(set.intersection(*found(F_, d)) & PAPER[d]) for d in DATA)
never = set().union(*[{(d, p) for p in PAPER[d] - set.union(*found(F_, d))} for d in DATA])

# abstract and introduction
check('Abstract', 'MOAT: unseen pairs, mean of 3 seeds', '39.3', mean(F_, B, 'pairs'))
check('Abstract', "MOAT: pairs that are also the paper's", '27.7', mean(F_, B, 'same'))
check('Abstract', "paper's 69 pairs found in at least one seed", '68', paper_union)
check('Abstract', 'MOAT with 4x local training: pairs', '30.3', mean('CNN, 4x training', B, 'pairs'))
check('Abstract', "MOAT with 4x local training: the paper's", '28.0', mean('CNN, 4x training', B, 'same'))
check('Abstract', 'every node alone (CNN): pairs', '27.3', mean(A_, B, 'pairs'))
check('Abstract', 'sharing adds about 12 pairs', '12', mean(F_, B, 'pairs') - mean(A_, B, 'pairs'), 'about')
check('Abstract', 'linear SVM with FedAvg: pairs', '40.7', mean('SVM, federated', B, 'pairs'))
check('Abstract', "SVM trains about 3,300 times faster on Colab's CPU (CNN 1,784 s / SVM 0.54 s)", '3,300',
      float(COST['CNN'][1]) / float(COST['SVM, federated'][1]), 'about')
check('Abstract', 'five classical classifiers alone: fewest pairs (NB)', '10', min(mean(m, B, 'pairs') for m in MODELS))
check('Abstract', 'five classical classifiers alone: most pairs (DT)', '35', max(mean(m, B, 'pairs') for m in MODELS))
check('Abstract', 'voting is the most accurate on known attacks (highest own accuracy of all models, MOAT data)', 'Voting',
      max(METHODS, key=lambda m: mean(m, B, 'own')), 'exact')
# Section III
check_pilot('III-A', 'flows in the eight files', '2,830,743',
            'label counts of the eight files, streamed from the Hugging Face copy on 21 Dec 2026 (03_Datasets/label_counts_2026-12-21.log)')
check('III-A', 'normal flows (the row-count check of the code passed on Colab)', '2,273,097', COUNTS[0])
for k, row in enumerate(split_rows):
    check('Table I', f'node {k + 1}: copies by bootstrapping', str([106, 2, 21, 1, 38, 36, 27, 2, 36, 138, 317][k]), row['copies'])
check('III-B', 'test rows: at most 5,000 per class and node', '5000', max(r['test_attack_rows_with_bootstrapping'] for r in split_rows))
check('III-C', 'XSS flows repeated (copies)', '317', split_rows[10]['copies'])
check('III-D', 'MOAT run on the T4: minutes (mean of the 3 federated MOAT runs)', '4.0',
      np.mean([RAW[('cnn', B, s)]['minutes'] for s in SEEDS]))
check('III-D', 'MOAT run on the T4: minutes (mean of federated and alone runs, as printed by the notebook)', '4.0',
      np.mean([RAW[(p, B, s)]['minutes'] for p in ('cnn', 'cnn alone') for s in SEEDS]))
check_pilot('III-D', 'without weight decay: MOAT pairs / of them the paper\'s (one seed)', '23 / 16',
            'pilot of MOAT_CICIDS2017_v3 (seed 42), Colab output of 22 Dec 2026; no run file')
# Table III
for (m, d), label in LABEL.items():
    rs = [RES[(m, d, s)] for s in SEEDS]
    p = [len(pairs(r)) for r in rs]
    check('Table III', f'{label}: pairs per seed', {'Federated': '4, 6, 5', 'Bootstrapping only': '31, 33, 24',
                                                     'Averaging only': '15, 16, 18', 'MOAT': '35, 40, 43',
                                                     'MOAT, 4x training per round': '29, 31, 31',
                                                     'MOAT, every node alone': '25, 30, 27'}[label], ', '.join(map(str, p)), 'exact')
    want = {'Federated': ('5.0', '1.3/0.7/3.0', '2.0', '71.3'), 'Bootstrapping only': ('29.3', '11.3/4.0/14.0', '19.7', '97.3'),
            'Averaging only': ('16.3', '4.7/8.3/3.3', '13.0', '77.6'), 'MOAT': ('39.3', '21.3/7.3/10.7', '27.7', '97.5'),
            'MOAT, 4x training per round': ('30.3', '18.0/5.7/6.7', '28.0', '97.0'),
            'MOAT, every node alone': ('27.3', '16.7/4.3/6.3', '21.0', '97.8')}[label]
    check('Table III', f'{label}: mean pairs', want[0], np.mean(p))
    check('Table III', f'{label}: bands >90 / 80-90 / 70-80', want[1],
          '/'.join(f'{v:.1f}' for v in np.mean([bands(r) for r in rs], axis=0)), 'exact')
    check('Table III', f"{label}: the paper's pairs (mean)", want[2], mean(m, d, 'same'))
    check('Table III', f'{label}: own-attack accuracy (mean)', want[3], mean(m, d, 'own'))
    lo, hi = min(values(m, d, 'own')), max(values(m, d, 'own'))
    check('Table III', f'{label}: own-attack accuracy range', {'Federated': '67.6-75.1', 'Bootstrapping only': '96.5-97.8',
                                                               'Averaging only': '76.8-78.1', 'MOAT': '95.9-98.5',
                                                               'MOAT, 4x training per round': '96.4-97.5',
                                                               'MOAT, every node alone': '97.2-98.6'}[label], f'{lo:g}-{hi:g}', 'exact')
    s = values(m, d, 'same')
    check('Table III', f"{label}: range of the paper's pairs", {'Federated': '2-2', 'Bootstrapping only': '18-22',
                                                                'Averaging only': '11-14', 'MOAT': '27-29',
                                                                'MOAT, 4x training per round': '27-29',
                                                                'MOAT, every node alone': '20-22'}[label], f'{min(s)}-{max(s)}', 'exact')
# Section V-A
order = all(len(pairs(RES[(F_, B, s)])) > len(pairs(RES[(F_, 'Bootstrapping', s)])) > len(pairs(RES[(F_, 'Averaging', s)]))
            > len(pairs(RES[(F_, 'Plain', s)])) for s in SEEDS)
check('V-A', "the four setups come in the paper's order in every seed", 'True', order, 'exact')
check('V-A', "paper's pairs found in every seed", '53', paper_every)
check('V-A', 'the only paper pair never found', {(2, 1)}, {p for d, p in never}, 'set')
check('V-A', 'MOAT pairs found in every seed but not in the paper', {(5, 7), (5, 8), (5, 10), (5, 11), (7, 6)},
      set.intersection(*found(F_, B)) - PAPER[B], 'set')
four = in_two('CNN, 4x training', B)
check('V-A', '4x training: pairs in >= 2 seeds that are not the paper\'s', '0', len(four - PAPER[B]))
check('V-A', "4x training: the paper's pairs among them", '29', len(four & PAPER[B]))
check('V-A', '4x training: paper pairs missing', {(2, 1), (11, 8)}, PAPER[B] - four, 'set')
# Section V-B
alone2, moat2 = in_two(A_, B), in_two(F_, B)
check('V-B', 'pairs of the lone CNN nodes in >= 2 seeds', '28', len(alone2))
check('V-B', 'of them also found with sharing (MOAT, >= 2 seeds)', '26', len(alone2 & moat2))
listed = {(2, 3), (2, 4), (3, 2), (4, 2), (4, 3), (5, 6), (6, 5), (5, 10), (5, 11), (6, 10), (6, 11), (10, 11), (11, 10), (1, 8), (1, 9)}
check('V-B', 'the pairs named in the text are pairs of the lone nodes (>= 2 seeds)', listed, listed & alone2, 'set')
check('V-B', 'pairs highlighted by MOAT that sharing adds', {(5, 3), (10, 8), (11, 8)}, {(5, 3), (10, 8), (11, 8)} & (moat2 - alone2), 'set')
# Table IV
TABLE4 = {('CNN, federated', 'Plain'): ('5.0', '2.0', '71.3'), ('CNN, federated', 'Bootstrapping'): ('29.3', '19.7', '97.3'),
          ('CNN, federated', 'Averaging'): ('16.3', '13.0', '77.6'), ('CNN, federated', B): ('39.3', '27.7', '97.5'),
          ('SVM, federated', 'Plain'): ('7.0', '2.0', '73.4'), ('SVM, federated', 'Bootstrapping'): ('32.7', '20.3', '96.0'),
          ('SVM, federated', 'Averaging'): ('18.0', '8.0', '82.5'), ('SVM, federated', B): ('40.7', '27.3', '98.8'),
          ('CNN alone', B): ('27.3', '21.0', '97.8'),
          ('DT', 'Plain'): ('13.7', '1.3', '96.8'), ('DT', 'Bootstrapping'): ('18.7', '11.3', '99.7'),
          ('DT', 'Averaging'): ('18.3', '7.0', '95.4'), ('DT', B): ('34.7', '16.3', '99.6'),
          ('RF', 'Plain'): ('6.3', '0.0', '94.6'), ('RF', 'Bootstrapping'): ('9.7', '7.7', '99.2'),
          ('RF', 'Averaging'): ('10.0', '7.0', '91.0'), ('RF', B): ('13.3', '10.7', '99.7'),
          ('KNN', 'Plain'): ('10.0', '1.7', '93.3'), ('KNN', 'Bootstrapping'): ('20.0', '13.7', '99.4'),
          ('KNN', 'Averaging'): ('12.3', '6.0', '95.7'), ('KNN', B): ('24.0', '16.7', '99.6'),
          ('NB', 'Plain'): ('11.3', '2.0', '95.2'), ('NB', 'Bootstrapping'): ('14.7', '11.3', '97.5'),
          ('NB', 'Averaging'): ('8.7', '4.0', '93.6'), ('NB', B): ('10.0', '10.0', '99.4'),
          ('SVM', 'Plain'): ('8.7', '2.0', '79.7'), ('SVM', 'Bootstrapping'): ('24.0', '17.0', '97.9'),
          ('SVM', 'Averaging'): ('16.7', '8.0', '95.0'), ('SVM', B): ('28.0', '22.0', '99.7'),
          ('Voting', 'Plain'): ('8.0', '1.7', '95.3'), ('Voting', 'Bootstrapping'): ('12.3', '10.3', '99.8'),
          ('Voting', 'Averaging'): ('9.3', '6.0', '95.3'), ('Voting', B): ('18.7', '15.3', '99.8')}
for (m, d), (p, s, o) in TABLE4.items():
    check('Table IV', f'{m}, {d}: pairs', p, mean(m, d, 'pairs'))
    check('Table IV', f"{m}, {d}: the paper's", s, mean(m, d, 'same'))
    check('Table IV', f'{m}, {d}: own (%)', o, mean(m, d, 'own'))
# Section V-C
v = values('SVM, federated', B, 'pairs')
check('V-C', 'federated SVM, MOAT data: range', '40-41', f'{min(v)}-{max(v)}', 'exact')
check('V-C', 'pairs in >= 2 seeds: CNN (MOAT)', '41', len(moat2))
check('V-C', 'pairs in >= 2 seeds: federated SVM', '41', len(in_two('SVM, federated', B)))
check('V-C', 'of them shared', '34', len(moat2 & in_two('SVM, federated', B)))
check('V-C', 'pairs in >= 2 seeds: SVM alone', '29', len(in_two('SVM', B)))
check('V-C', 'shared by CNN alone and SVM alone', '24', len(alone2 & in_two('SVM', B)))
v = values('DT', B, 'pairs')
check('V-C', 'DT, MOAT data: range', '31-40', f'{min(v)}-{max(v)}', 'exact')
check('V-C', 'federated CNN without data steps: own attack rows found (%)', '44', ALARM[(F_, 'Plain')]['own_attack_rows_found_mean'])
plain_alone = [mean(m, 'Plain', 'own') for m in MODELS + ['Voting']]
check('V-C', 'classical models alone, plain data: lowest own accuracy', '79.7', min(plain_alone))
check('V-C', 'classical models alone, plain data: highest own accuracy', '96.8', max(plain_alone))
moat_all = [mean(m, B, 'own') for m in METHODS]
check('V-C', 'every model on MOAT data: lowest own accuracy', '97.0', min(moat_all))
check('V-C', 'every model on MOAT data: highest own accuracy', '99.8', max(moat_all))
check('V-C', 'unseen attack rows found on MOAT data: RF (%)', '12', ALARM[('RF', B)]['unseen_attack_rows_found_mean'])
check('V-C', 'unseen attack rows found on MOAT data: NB (%)', '9', ALARM[('NB', B)]['unseen_attack_rows_found_mean'])
check('V-C', 'unseen attack rows found on MOAT data: DT (%)', '30', ALARM[('DT', B)]['unseen_attack_rows_found_mean'])
# Table V and Section V-D
TABLE5 = {'RF': ('13.3', '11-15', '10.7', '99.7'), 'PCA, 10 parts': ('19.0', '19-19', '15.3', '99.6'),
          'PCA, 20 parts': ('14.0', '12-16', '11.3', '99.7'), 'without port': ('11.7', '11-13', '10.0', '99.5'),
          'without flags': ('15.7', '15-16', '11.7', '99.6'), 'without timing': ('22.0', '19-26', '11.7', '99.8'),
          'without rates and windows': ('15.7', '14-17', '12.3', '99.6'), 'without sizes and counts': ('11.7', '11-12', '5.0', '99.5')}
for m, (p, rng, s, o) in TABLE5.items():
    v = values(m, B, 'pairs')
    check('Table V', f'{m}: pairs', p, np.mean(v))
    check('Table V', f'{m}: range', rng, f'{min(v)}-{max(v)}', 'exact')
    check('Table V', f"{m}: the paper's", s, mean(m, B, 'same'))
    check('Table V', f'{m}: own (%)', o, mean(m, B, 'own'))
check('V-D', "without sizes and counts: the paper's pairs in every seed", '5, 5, 5',
      ', '.join(map(str, values('without sizes and counts', B, 'same'))), 'exact')
# Table VI and Section V-E
for m, want in {'DT': ('0.37', '0.079', '3.5'), 'RF': ('2.50', '3.51', '450'), 'KNN': ('0.00', '187', '6,401'),
                'NB': ('0.01', '1.75', '3.1'), 'SVM': ('0.49', '1.65', '3.5'), 'SVM, federated': ('0.54', '0.171', '0.6'),
                'CNN': ('1,784', '831', '3,883')}.items():
    for printed, saved, label in zip(want, COST[m][1:4], ('training (s)', 'prediction (ms per 1,000 rows)', 'size (KB)')):
        check('Table VI', f'{m}: {label} (paper rounds cost.csv)', printed, float(saved))
check('Table VI', 'mean rows a MOAT node trains on over 20 rounds', '865,729', MOAT_NODE_ROWS)
check('Table VI', 'mean training rows of a MOAT node', '346,292', np.mean(train_boot))
check('V-E', 'SVM predicts about 4,900 times faster', '4,900', float(COST['CNN'][2]) / float(COST['SVM, federated'][2]), 'about')
check('V-E', 'CNN weights uploaded by 11 nodes over 20 rounds (MB)', '854', float(COST['CNN'][3]) * 11 * 20 / 1000)
check('V-E', 'SVM weights uploaded by 11 nodes over 20 rounds (MB)', '0.14', 79 * 8 * 11 * 20 / 1e6)
check('V-E', "one MOAT run with the CNN on Colab's CPU (hours)", '5.5', 11 * float(COST['CNN'][1]) / 3600)
check('V-E', 'KNN is the slowest classical model to predict', 'KNN', max(MODELS, key=lambda m: float(COST[m][2])), 'exact')
check('V-E', 'KNN is the largest classical model', 'KNN', max(MODELS, key=lambda m: float(COST[m][3])), 'exact')
# Section VI
check('VI-A', 'lone nodes find 27 to 28 pairs: CNN', '27.3', mean(A_, B, 'pairs'))
check('VI-A', 'lone nodes find 27 to 28 pairs: linear SVM', '28.0', mean('SVM', B, 'pairs'))
check('VI-A', 'data steps take the federated SVM from 7.0 to 40.7', '7.0', mean('SVM, federated', 'Plain', 'pairs'))
check('VI-A', 'pairs added by sharing: CNN (FedAvg minus alone)', '12.0', mean(F_, B, 'pairs') - mean(A_, B, 'pairs'))
check('VI-A', 'pairs added by sharing: linear SVM (FedAvg minus alone)', '12.7', mean('SVM, federated', B, 'pairs') - mean('SVM', B, 'pairs'))
check('VI-A', 'voting finds about half as many unseen pairs as DT', '0.54', mean('Voting', B, 'pairs') / mean('DT', B, 'pairs'))
check_pilot('VI-B', 'centralized pilot: pairs', '0', 'pilot of MOAT_CICIDS2017_v2 (seed 42), Colab output of 21 Dec 2026; no run file')
check_pilot('VI-B', "MOAT's stated layers: pairs / the paper's (one seed)", '37 / 29',
            'pilot of MOAT_CICIDS2017_v2 (seed 42), Colab output of 21 Dec 2026; same pilot with our layers: 33 / 27')
fa = ALARM[(F_, B)]
check('VI-B', 'MOAT CNN: false alarms on the own test rows (mean of 3 seeds, %)', '2.5', fa['false_alarms_own_mean'])
lo, hi = (min(float(x) for x in fa['false_alarms_own_test_rows_pct'].split(' / ')),
          max(float(x) for x in fa['false_alarms_own_test_rows_pct'].split(' / ')))
check('VI-B', 'MOAT CNN: false alarms, range over the seeds (%)', '1.8-3.3', f'{lo:.1f}-{hi:.1f}', 'exact')
check('VI-B', "averaging bands closer to MOAT's Fig. 5 (3/8/3) than to its Table I (3/3/8)", 'True',
      (lambda b: sum(abs(x - y) for x, y in zip(b, (3, 8, 3))) < sum(abs(x - y) for x, y in zip(b, (3, 3, 8))))(
          np.mean([bands(RES[(F_, 'Averaging', s)]) for s in SEEDS], axis=0)), 'exact')
check('VI-C', 'test rows that are copies of training rows: attacks affected (all but DoS Hulk)', '10',
      sum(r['test_attack_rows_that_are_training_copies_pct'] == 100.0 for r in split_rows))
for node, want in ((11, '65'), (10, '150'), (1, '196')):
    check('VI-C', f'node {node}: test attack rows without bootstrapping', want, split_rows[node - 1]['test_attack_rows_without_bootstrapping'])
spans = [max(values(m, d, 'pairs')) - min(values(m, d, 'pairs')) for m in METHODS for d in DATA if (m, d, 1) in RES]
check('VI-C', 'the ranges over the seeds reach 9 pairs', '9', max(spans))
check_pilot('VI-C', "label-free averaging in time order: MOAT pairs / the paper's (one seed)", '21 / 14',
            'pilot of MOAT_CICIDS2017_v2 (seed 42), Colab output of 21 Dec 2026; same pilot with labels: 33 / 27')
check_pilot('VI-C', "averaging rows with the same destination port: pairs / the paper's (one seed)", '22 / 18',
            'pilot of MOAT_CICIDS2017_v3 (seed 42), Colab output of 22 Dec 2026; no run file')
check_pilot('VI-C', 'N-BaIoT pilot: no gain from the data steps (five seeds)', 'MOAT - plain FedAvg = -0.2 pairs',
            'MOAT_Reproduction.ipynb (N-BaIoT), Colab output of 21 Dec 2026; no run file')

# ------------------------------------------------------------------ 6. the re-run on a local GPU (Section V-F, Table VII)
# The same code, data, settings and seeds as the Colab runs, run again on a local PC whose CNN parts ran on a CUDA GPU (the code runs
# them only when PyTorch finds one). The run files record each run's time, not the GPU model or the library versions.
LOCAL = ARGS.local if ARGS.local and os.path.isdir(os.path.join(ARGS.local, 'runs')) else None
identity_rows, comparison_rows, local_lines = [], [], []
if LOCAL:
    RES_L, RAW_L = load_runs(os.path.join(LOCAL, 'runs'))
    COST_L = check_saved(RES_L, RAW_L, LOCAL, 'local GPU: ')

    # 6a. table by table: identical, or how far apart
    GROUP = {'cnn': 'CNN (all six setups)', 'cnn alone': 'CNN (all six setups)', 'cnn 4x': 'CNN (all six setups)',
             'svm federated': 'Linear SVM, FedAvg (E2)', 'features': 'RF with fewer features (E3)'}
    ident = {}
    for (part, name, seed), raw in RAW.items():
        for method in raw['result']:
            key = (method, B if part == 'features' else name, seed)
            a, b = RES[key], RES_L[key]
            g = GROUP.get(part, f'{method} (E1)')
            d = ident.setdefault(g, dict(tables=0, identical=0, same_pairs=0, changes=0, largest=0.0))
            d['tables'] += 1
            d['identical'] += bool(np.array_equal(a, b))
            flips = len(pairs(a) ^ pairs(b))
            d['same_pairs'] += flips == 0
            d['changes'] += flips
            d['largest'] = max(d['largest'], float(np.abs(acc(a) - acc(b)).max()))
    for g, d in ident.items():
        identity_rows.append(dict(model=g, tables=d['tables'], identical_tables=d['identical'], tables_with_the_same_pairs=d['same_pairs'],
                                  pairs_that_change_in_total=d['changes'],
                                  largest_change_of_attack_accuracy_points=round(d['largest'], 2)))
    IDENT = {r['model']: r for r in identity_rows}

    # 6b. the two machines side by side (the comparison table of the README)
    ENV = {'colab': 'Google Colab: CNN on a free T4 GPU, other models on the CPU (main results)',
           'local': 'Local PC: CNN on a CUDA GPU (model not recorded), other models on the CPU'}
    EXPERIMENT = {'CNN, federated': 'Reproduction', 'CNN alone': 'Ablation: every node alone', 'CNN, 4x training': 'Ablation: 4x local training',
                  'SVM, federated': 'E2: linear SVM with FedAvg', 'Voting': 'E1: voting of the five, each node alone'}
    SETUP = {'Plain': 'plain data, 50% of the rows per round', 'Bootstrapping': 'bootstrapping, 12.5% of the rows per round',
             'Averaging': 'averaging, 50% of the rows per round', B: "MOAT's data (both steps), 12.5% of the rows per round"}
    MODEL = {'CNN, federated': 'CNN with FedAvg', 'CNN alone': 'CNN, no sharing', 'CNN, 4x training': 'CNN with FedAvg',
             'SVM, federated': 'linear SVM (SGD, hinge loss) with FedAvg', 'DT': 'decision tree', 'RF': 'random forest',
             'KNN': 'k-nearest neighbours', 'NB': 'naive Bayes', 'SVM': 'linear SVM, no sharing', 'Voting': 'soft voting of the five'}

    def add_row(experiment, env, model, dataset, configuration, result, observation):
        """One row of colab_vs_local_gpu.csv, with the columns of the comparison table of the README."""
        comparison_rows.append({'Experiment': experiment, 'Environment': ENV[env], 'Model/Method': model, 'Dataset': dataset,
                                'Configuration': configuration, 'Actual Result': result,
                                'Observation': 'main result' if env == 'colab' else observation})

    for m in METHODS + VARIANTS:
        for d in DATA:
            if (m, d, 1) not in RES:
                continue
            experiment = EXPERIMENT.get(m, f'E1: {m}, each node alone' if m in MODELS else f'E3: RF {m}')
            config = SETUP[d] if m in ('CNN, federated', 'CNN alone', 'CNN, 4x training', 'SVM, federated') else (
                f"{SETUP[d].split(',')[0]}, 20,000 rows per node")
            if m == 'CNN, 4x training':
                config = "MOAT's data (both steps), 50% of the rows per round"
            config += ', 20 rounds, seeds 1-3' if m in ('CNN, federated', 'CNN, 4x training', 'SVM, federated', 'CNN alone') else ', seeds 1-3'
            cells = {}
            for env, res in (('colab', RES), ('local', RES_L)):
                cells[env] = (f"{spread(values(m, d, 'pairs', res))} unseen pairs, {mean(m, d, 'same', res):.1f} of the paper's, "
                              f"own attack {mean(m, d, 'own', res):.1f}%")
            same_tables = all(np.array_equal(RES[(m, d, s)], RES_L[(m, d, s)]) for s in SEEDS)
            same_pairs = all(pairs(RES[(m, d, s)]) == pairs(RES_L[(m, d, s)]) for s in SEEDS)
            change = mean(m, d, 'pairs', RES_L) - mean(m, d, 'pairs')
            obs = ('identical results in all three seeds' if same_tables else
                   'the same pairs in all three seeds' if same_pairs else
                   'other pairs, the same mean count' if abs(change) < 0.05 else f'mean changes by {change:+.1f} pairs')
            for env in ('colab', 'local'):
                add_row(experiment, env, MODEL.get(m, 'random forest'), 'CIC-IDS2017 (MachineLearningCVE), 11 nodes', config, cells[env], obs)
    for model, key in (('CNN with FedAvg', 'CNN'), ('linear SVM with FedAvg', 'SVM, federated')):
        for env, cost in (('colab', COST), ('local', COST_L)):
            add_row('E4: cost per node', env, model, 'CIC-IDS2017, an average MOAT node',
                    'timed on the CPU of the machine, scaled to 865,729 rows',
                    f'training {cost[key][1]} s, prediction {cost[key][2]} ms per 1,000 rows, size {cost[key][3]} KB', 'depends on the CPU')
    minutes = {env: sum(r['minutes'] for r in raw.values()) for env, raw in (('colab', RAW), ('local', RAW_L))}
    for env in ('colab', 'local'):
        add_row('Run time', env, 'all 63 runs', 'CIC-IDS2017', 'sum of the run times recorded in the run files',
                f'{minutes[env] / 60:.1f} h', 'depends on the machine')

    # 6c. the numbers of the paper
    FL = lambda m, d, w: mean(m, d, w, RES_L)
    order_l = all(len(pairs(RES_L[(F_, B, s)])) > len(pairs(RES_L[(F_, 'Bootstrapping', s)])) > len(pairs(RES_L[(F_, 'Averaging', s)]))
                  > len(pairs(RES_L[(F_, 'Plain', s)])) for s in SEEDS)
    cnn_setups = [(F_, d) for d in DATA] + [(A_, B), ('CNN, 4x training', B)]
    largest_cnn = max(abs(FL(m, d, 'pairs') - mean(m, d, 'pairs')) for m, d in cnn_setups)
    union_both = sum(len((set.union(*found(F_, d)) | set.union(*found(F_, d, RES_L))) & PAPER[d]) for d in DATA)
    every_both = sum(len(set.intersection(*(found(F_, d) + found(F_, d, RES_L))) & PAPER[d]) for d in DATA)
    union_l = sum(len(set.union(*found(F_, d, RES_L)) & PAPER[d]) for d in DATA)
    every_l = sum(len(set.intersection(*found(F_, d, RES_L)) & PAPER[d]) for d in DATA)
    fpr_l = [fpr_own(RES_L[(F_, B, s)]) for s in SEEDS]
    ratio_l = float(COST_L['CNN'][1]) / float(COST_L['SVM, federated'][1])
    moat_minutes = lambda raw: np.mean([raw[(p, B, s)]['minutes'] for p in ('cnn', 'cnn alone') for s in SEEDS])
    dt_change = {d: FL('DT', d, 'pairs') - mean('DT', d, 'pairs') for d in DATA}

    check('Abstract', 'local GPU: largest change of a CNN mean between the machines (several pairs)', '4.7', largest_cnn)
    check('V-F', 'local GPU: run files read', '63', len(RAW_L))
    for g in ('KNN (E1)', 'NB (E1)', 'Linear SVM, FedAvg (E2)'):
        check('V-F', f'{g}: identical tables on both machines', '12 of 12', f"{IDENT[g]['identical_tables']} of {IDENT[g]['tables']}", 'exact')
    for g in ('DT (E1)', 'RF (E1)', 'Voting (E1)'):
        check('V-F', f'{g}: tables that differ between the machines', '12 of 12',
              f"{IDENT[g]['tables'] - IDENT[g]['identical_tables']} of {IDENT[g]['tables']}", 'exact')
    check('V-F', 'CNN: tables that differ between the machines (every run)', '18 of 18',
          f"{IDENT['CNN (all six setups)']['tables'] - IDENT['CNN (all six setups)']['identical_tables']} of 18", 'exact')
    check('V-F', 'DT: largest change of a mean between the machines (pairs)', '5.7', max(abs(x) for x in dt_change.values()))
    check('V-F', 'DT: the largest change is on averaging only', 'Averaging', max(dt_change, key=lambda d: abs(dt_change[d])), 'exact')
    check('V-F', "local GPU: the four setups come in the paper's order in every seed", 'True', order_l, 'exact')
    check('V-F', 'averaging only on Colab: mean (range)', '16.3 (15-18)', spread(values(F_, 'Averaging', 'pairs')), 'exact')
    check('V-F', 'averaging only on the local GPU: mean (range)', '11.7 (11-13)', spread(values(F_, 'Averaging', 'pairs', RES_L)), 'exact')
    check('V-F', "averaging only on the local GPU is below the paper's 14", 'True', FL(F_, 'Averaging', 'pairs') < 14, 'exact')
    check('V-F', "both machines: paper's 69 pairs found in at least one of the six runs", '68', union_both)
    check('V-F', 'local PC: the CNN trains about 860 times slower than the federated SVM', '860', ratio_l, 'about')
    for (m, d), label, c, l in (((F_, 'Plain'), 'CNN, plain FedAvg', '5.0 (2.0)', '5.0 (2.0)'),
                                ((F_, 'Bootstrapping'), 'CNN, bootstrapping only', '29.3 (19.7)', '29.7 (19.3)'),
                                ((F_, 'Averaging'), 'CNN, averaging only', '16.3 (13.0)', '11.7 (9.3)'),
                                ((F_, B), 'CNN, MOAT', '39.3 (27.7)', '35.7 (27.0)'),
                                (('CNN, 4x training', B), 'CNN, 4x local training', '30.3 (28.0)', '31.7 (28.3)'),
                                ((A_, B), 'CNN, every node alone', '27.3 (21.0)', '28.0 (21.3)'),
                                (('SVM, federated', B), 'Linear SVM, FedAvg', '40.7 (27.3)', '40.7 (27.3)')):
        for env, res, printed in (('Colab', RES, c), ('local GPU', RES_L, l)):
            check('Table VII', f'{label}: {env}, pairs (paper\'s)', printed,
                  f"{mean(m, d, 'pairs', res):.1f} ({mean(m, d, 'same', res):.1f})", 'exact')
    check('Table VII', 'DT, RF, voting alone, MOAT data: Colab', '34.7, 13.3, 18.7',
          ', '.join(f"{mean(m, B, 'pairs'):.1f}" for m in ('DT', 'RF', 'Voting')), 'exact')
    check('Table VII', 'DT, RF, voting alone, MOAT data: local GPU', '33.0, 13.0, 19.7',
          ', '.join(f"{FL(m, B, 'pairs'):.1f}" for m in ('DT', 'RF', 'Voting')), 'exact')
    check('Table VII', "paper's 69 pairs: in all seeds, in any: Colab", '53, 68', f'{paper_every}, {paper_union}', 'exact')
    check('Table VII', "paper's 69 pairs: in all seeds, in any: local GPU", '51, 61', f'{every_l}, {union_l}', 'exact')
    check('Table VII', 'false alarms, MOAT CNN (%): Colab', '2.5', fa['false_alarms_own_mean'])
    check('Table VII', 'false alarms, MOAT CNN (%): local GPU', '1.6', np.mean(fpr_l))
    check('Table VII', 'training time, CNN / federated SVM, on the CPU: Colab', '3,300',
          float(COST['CNN'][1]) / float(COST['SVM, federated'][1]), 'about')
    check('Table VII', 'training time, CNN / federated SVM, on the CPU: local PC', '860', ratio_l, 'about')
    check('Table VII', 'one MOAT run (minutes): Colab', '4.0', moat_minutes(RAW))
    check('Table VII', 'one MOAT run (minutes): local GPU', '1.5', moat_minutes(RAW_L))
    check('Table VII', 'all 63 runs (hours): Colab', '3.4', minutes['colab'] / 60)
    check('Table VII', 'all 63 runs (hours): local GPU', '1.0', minutes['local'] / 60)
    check('VI-A', 'pairs added by sharing on the local GPU: CNN (FedAvg minus alone)', '7.7', FL(F_, B, 'pairs') - FL(A_, B, 'pairs'))
    check('VI-A', 'the federated SVM finds at least as many pairs as the federated CNN on both machines', 'True',
          mean('SVM, federated', B, 'pairs') >= mean(F_, B, 'pairs') and FL('SVM, federated', B, 'pairs') >= FL(F_, B, 'pairs'), 'exact')
    check('VI-B', 'MOAT CNN on the local GPU: false alarms on the own test rows (mean of 3 seeds, %)', '1.6', np.mean(fpr_l))
    check('VI-C', 'on the local GPU some CNN means moved by up to 4.7 pairs', '4.7', largest_cnn)

    local_lines = [f"Local GPU re-run ({os.path.basename(os.path.normpath(LOCAL))}): {len(RAW_L)} run files; identical tables: "
                   f"{sum(r['identical_tables'] for r in identity_rows)} of {sum(r['tables'] for r in identity_rows)} "
                   '(' + ', '.join(f"{r['model']} {r['identical_tables']}/{r['tables']}" for r in identity_rows) + ')',
                   f"  run time of all 63 runs: Colab {minutes['colab'] / 60:.1f} h, local GPU {minutes['local'] / 60:.1f} h; "
                   f"paper's 69 pairs found in every run of both machines: {every_both}, in at least one: {union_both}",
                   f"  false alarms of the MOAT CNN on its own test rows on the local GPU (%), seeds 1-3: "
                   + ' / '.join(f'{x:.2f}' for x in fpr_l)]

checks = [c for c in checks if c]

# ------------------------------------------------------------------ write everything
def write(name, rows):
    if rows:
        with open(os.path.join(ARGS.out, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


write('checks.csv', checks)
write('saved_tables.csv', saved_rows)
write('provenance.csv', prov_rows)
write('split.csv', split_rows)
write('false_alarms.csv', alarm_rows)
write('local_gpu_identity.csv', identity_rows)
write('colab_vs_local_gpu.csv', comparison_rows)

status = {s: sum(c['status'] == s for c in checks) for s in ('PASS', 'FAIL', 'NOT IN RUN FILES')}
lines = [f'Run files read: {len(RAW)}' + (f' (Colab) + {len(RAW_L)} (local GPU)' if LOCAL else ''),
         f'Paper numbers checked: {len(checks)}: ' + ', '.join(f'{k} {v}' for k, v in status.items()),
         'Saved tables: ' + ', '.join(f"{r['table']} {r['status']}" for r in saved_rows if r['row'] == '(all)')]
if prov_rows:
    gaps = [(r['minutes_since_previous_file'], r['minutes_recorded']) for r in prov_rows[1:]]
    worst = max(abs(g - m) for g, m in gaps)
    lines += [f"Provenance: {len(prov_rows)} run files in the Colab archive, written from {prov_rows[0]['written']} to "
              f"{prov_rows[-1]['written']} (UTC on the Colab machine); recorded run time {sum(r['minutes_recorded'] for r in prov_rows):.1f} min; "
              f"the gap between two files differs from the recorded time of the later run by at most {worst:.1f} min; "
              f"all identical to the copies in runs/: {all(r['identical_to_copy_in_runs'] for r in prov_rows)}"]
lines += ['', 'FAILED checks:'] + [f"  {c['where']}: {c['claim']}: paper {c['paper']}, recomputed {c['recomputed']}" for c in checks
                                   if c['status'] == 'FAIL'] + ['  none' if not status['FAIL'] else '']
lines += ['', 'False alarms of the MOAT CNN on its own test rows (%), seeds 1-3: ' + fa['false_alarms_own_test_rows_pct'] +
          ' (MOAT reports an FPR of 0.7%)'] + local_lines
with open(os.path.join(ARGS.out, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print('\n'.join(lines))
