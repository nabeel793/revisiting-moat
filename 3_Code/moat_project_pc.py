"""Revisiting MOAT: A Linear SVM Matches Its Federated CNN on Unseen IoT Attacks
CSE553 Data Mining, GIK Institute. Team: Nabeel Ahmad (CS2573), Ebadullah (CS2531), Kashan Ali (CS2575)

We rebuild MOAT (Y. Zhang, W. Liu, T. Zhu, IEEE Internet of Things Journal 13(2), 2026, doi 10.1109/JIOT.2025.3631450) on
CIC-IDS2017 and extend it. MOAT's code is not public: settings that MOAT does not give follow the public code of its reference [24]
(Ghosh et al., TabFIDS, https://github.com/ghosh64/transferability).

The same code as MOAT_project.ipynb, as one script for a PC with an NVIDIA GPU.

Setup (once)
  1. Python 3.10 or newer.
  2. PyTorch with CUDA: run the install command that https://pytorch.org/get-started/locally/ gives for your system
     (Stable, your OS, Pip, Python, CUDA). Check it with:
         python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
     It must print True and the name of your GPU.
  3. pip install numpy pandas scikit-learn matplotlib
  Needs about 8 GB of RAM and 4 GB of GPU memory.

Run
  python moat_project_pc.py --data C:/data/cic-ids2017
      --data     folder with the eight CIC-IDS2017 CSV files (MachineLearningCVE). Missing files are downloaded into it (about 1 GB).
      --out      folder for the results (default: this folder). Everything goes into moat_results/ and moat_results_full.zip.
      --mode     full (default, the results of the report) or quick (a small run of every part, for the live demo).
  Finished parts are saved one by one. If the run stops, start the same command again: finished parts are skipped.
  To go on with a run started on Colab, download moat_results from Google Drive and give its parent folder as --out.
  To rebuild the tables and figures from our results without training, copy our 63 run files (4_Results/run_files) into <out>/moat_results/full/runs/.
  Figures are saved as PNG files in the results folder.
"""

# ## 1. Settings


import argparse, json, math, os, pickle, re, shutil, time, urllib.request, warnings
import matplotlib
matplotlib.use('Agg')                   # no windows: every figure is saved as a PNG file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

parser = argparse.ArgumentParser(description='Revisiting MOAT: our rebuild of MOAT on CIC-IDS2017, and our extension (CSE553).')
parser.add_argument('--data', default='cic-ids2017', help='folder with the eight CIC-IDS2017 CSV files')
parser.add_argument('--out', default='.', help='folder for the results')
parser.add_argument('--mode', choices=['full', 'quick'], default='full', help='quick: a small run of every part (live demo)')
ARGS = parser.parse_args()

MODE = ARGS.mode                        # 'full': the results of the report; 'quick': a small run of every part (live demo)
FULL = MODE == 'full'
SEEDS = [1, 2, 3] if FULL else [1]      # every seed gives other random numbers; results are the mean of the seeds
ROUNDS = 20 if FULL else 3              # federated rounds
TEST_ROWS = 5000 if FULL else 300       # test rows per class and node
TRAIN_ROWS = 20000 if FULL else 1000    # training rows per node for DT, RF, KNN, NB and SVM (quick mode: for every model)
BATCH, LEARNING_RATE, WEIGHT_DECAY = 256, 0.001, 0.01    # CNN training with Adam

# The four kinds of data of the paper (Fig. 5). boot: bootstrapping. avg: averaging. epochs: the share of its training rows that a
# node trains on in each federated round. paper: the name of the setup in the paper.
DATA = {'Plain':         dict(boot=False, avg=False, epochs=0.5,   paper='Federated'),
        'Bootstrapping': dict(boot=True,  avg=False, epochs=0.125, paper='Bootstrapping only'),
        'Averaging':     dict(boot=False, avg=True,  epochs=0.5,   paper='Averaging only'),
        'Both (MOAT)':   dict(boot=True,  avg=True,  epochs=0.125, paper='MOAT')}
MODELS = ['DT', 'RF', 'KNN', 'NB', 'SVM']
warnings.filterwarnings('ignore', category=ConvergenceWarning)

GPU = torch.cuda.is_available()
DEVICE = 'cuda' if GPU else 'cpu'
torch.backends.cudnn.deterministic = True
HOME = os.path.join(ARGS.out, '')       # finished parts are kept here, so a stopped run can go on
os.makedirs(ARGS.data, exist_ok=True)
OUT = HOME + f'moat_results/{MODE}/'
os.makedirs(OUT + 'runs', exist_ok=True)
print('GPU:', torch.cuda.get_device_name(0) if GPU else 'none', '| results:', OUT)


# ## 2. Data
#
# CIC-IDS2017 (the eight CSV files of the MachineLearningCVE version), from a public copy on Hugging Face. Infinite and missing values
# become 0, and every feature is scaled to the range 0-1. Normal traffic is labelled 0 and every attack 1. The files are read in the order of
# the TabFIDS code, because the normal rows are given to the nodes in this order.


URL = 'https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/'
FILES = ['Tuesday-WorkingHours', 'Monday-WorkingHours', 'Friday-WorkingHours-Afternoon-PortScan', 'Friday-WorkingHours-Afternoon-DDos',
         'Thursday-WorkingHours-Afternoon-Infilteration', 'Thursday-WorkingHours-Morning-WebAttacks', 'Wednesday-workingHours',
         'Friday-WorkingHours-Morning']
ATTACKS = ['Bot', 'DDoS', 'DoS GoldenEye', 'DoS Hulk', 'DoS Slowhttptest', 'DoS slowloris', 'FTP-Patator', 'PortScan', 'SSH-Patator',
           'Brute Force', 'XSS']                        # attacks 1 to 11; node k has attack k

tables, labels = [], []
for name in FILES:
    file = os.path.join(ARGS.data, name + '.pcap_ISCX.csv')
    if not os.path.exists(file):
        print('downloading', name)
        urllib.request.urlretrieve(URL + name + '.pcap_ISCX.csv', file + '.part')
        os.replace(file + '.part', file)
    df = pd.read_csv(file, encoding='latin-1', low_memory=False)
    table = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    table[~np.isfinite(table)] = 0
    tables.append(table)
    labels.append(df.iloc[:, -1].str.strip())
FEATURES = [name.strip() for name in df.columns[:-1]]
X, labels = np.concatenate(tables), pd.concat(labels)
del tables, table, df
low, high = X.min(0), X.max(0)
X -= low
X /= np.where(high > low, high - low, 1)               # min-max scaling, in place to save memory
Y = (labels != 'BENIGN').to_numpy().astype(np.int64)   # 0 = normal, 1 = attack
ROWS = [np.flatnonzero(labels == 'BENIGN')] + [np.flatnonzero(labels.str.endswith(attack)) for attack in ATTACKS]
print(len(FEATURES), 'features; rows of normal traffic and of attacks 1-11:', [len(rows) for rows in ROWS])
assert [len(rows) for rows in ROWS] == [2273097, 1966, 128027, 10293, 231073, 5499, 5796, 7938, 158930, 5897, 1507, 652], 'unexpected data'
XT, YT = torch.from_numpy(X).to(DEVICE), torch.from_numpy(Y).to(DEVICE)     # the same data for the CNN, in GPU memory


# ## 3. Nodes, MOAT's data steps, and the pair test
#
# Node *k* gets part *k* of the normal rows (in file order, without shuffling) and all rows of attack *k*. Each class is split in time
# order: the first 80% for training and the last 10% for testing (at most `TEST_ROWS` random test rows per class). With bootstrapping,
# the attack rows are copied before this split, as in the TabFIDS code. Averaging works on groups of 1,024 rows and uses the labels, also
# at test time, as in the TabFIDS code.


def make_nodes(boot, seed):
    """The training rows and the test rows of the 11 nodes."""
    train_rows, test_rows = [], []
    for k in range(11):
        n = len(ROWS[0])
        normal, attack = ROWS[0][int(k / 11 * n):int((k + 1) / 11 * n)], ROWS[k + 1]
        if boot:                                        # bootstrapping: copy the attack rows until both classes are equal
            attack = np.tile(attack, math.ceil(len(normal) / len(attack)))
        train, test = [], []
        for rows in (normal, attack):
            a, b = int(0.8 * len(rows)), int(0.1 * len(rows))
            train.append(rows[:a])
            test.append(np.random.default_rng(seed).permutation(rows[a + b:a + 2 * b])[:TEST_ROWS])
        train_rows.append(np.concatenate(train))
        test_rows.append(np.concatenate(test))
    return train_rows, test_rows


def average(x, y):
    """Averaging (numpy, for scikit-learn): every row becomes the mean of itself and the next 2 rows of its own class."""
    result = x.copy()
    for c in (0, 1):
        rows = np.flatnonzero(y == c)
        n = min(3, len(rows))
        if n > 1:
            result[rows] = sum(x[np.roll(rows, -i)] for i in range(n)) / n
    return result


def average_torch(x, y):
    """The same averaging for the CNN (torch tensors on the GPU)."""
    result = x.clone()
    for c in (0, 1):
        rows = torch.nonzero(y == c)[:, 0]
        n = min(3, len(rows))
        if n > 1:
            result[rows] = sum(x[rows.roll(-i)] for i in range(n)) / n
    return result


def get(rows, avg):
    """Features and labels of these rows; with averaging, in groups of 1,024 rows."""
    x, y = X[rows], Y[rows]
    if avg:
        x = np.concatenate([average(x[i:i + 1024], y[i:i + 1024]) for i in range(0, len(x), 1024)])
    return x, y


def sample(rows, rng):
    """TRAIN_ROWS random rows of one node, with the node's mix of normal and attack rows and at least 30 of each class."""
    chosen = []
    for c in (0, 1):
        part = rows[Y[rows] == c]
        chosen.append(rng.permutation(part)[:max(round(TRAIN_ROWS / len(rows) * len(part)), 30)])
    return rng.permutation(np.concatenate(chosen))


def test_set(test_rows, avg, rng):
    """The test rows of the 11 nodes in one table: features, labels, and the node of every row."""
    parts = [get(rng.permutation(rows), avg) for rows in test_rows]
    node = np.concatenate([np.full(len(y), j) for j, (_, y) in enumerate(parts)])
    return np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts]), node


def scores(alarm, y, node):
    """For each node's test rows: the share of normal rows without an alarm, and the share of attack rows found."""
    return [[float(1 - alarm[(node == j) & (y == 0)].mean()), float(alarm[(node == j) & (y == 1)].mean())] for j in range(11)]


def accuracy_table(result):
    """11 x 11 attack accuracy in %: row = the attack the model trained on, column = the attack it is tested on."""
    return 100 * np.array(result).mean(2)


def pairs(result, mark=70):
    """The unseen pairs (trained on, tested on) with attack accuracy above the mark."""
    return {(i + 1, j + 1) for i, j in np.argwhere(accuracy_table(result) > mark) if i != j}


def bands(result):
    """How many unseen pairs are above 90%, from 80 to 90%, and from 70 to 80%."""
    accuracy = accuracy_table(result)
    np.fill_diagonal(accuracy, 0)
    return [int(((accuracy > a) & (accuracy <= b)).sum()) for a, b in ((90, 100), (80, 90), (70, 80))]


def own_accuracy(result):
    """Mean attack accuracy of the 11 models on the attack that each one trained on, in %."""
    return round(float(accuracy_table(result).diagonal().mean()), 1)


# The pairs of the paper (Fig. 5 and Table I), as 'trained on - tested on', and how many are above 90%, 80-90% and 70-80%
PAPER = {'Plain': '3-2 8-1',
         'Bootstrapping': '1-8 1-9 2-3 2-4 3-2 4-2 4-3 5-6 5-7 5-10 5-11 6-5 6-7 6-10 6-11 7-9 8-1 9-7 10-7 10-9 10-11 11-10',
         'Averaging': '2-8 3-2 4-2 4-3 5-6 6-10 6-11 7-10 7-11 8-1 8-7 8-10 8-11 10-11',
         'Both (MOAT)': '1-8 1-9 2-1 2-3 2-4 3-2 4-2 4-3 5-2 5-3 5-6 6-5 6-7 6-8 6-10 6-11 7-10 7-11 8-7 8-10 8-11 9-1 9-8 10-1 10-7 '
                        '10-8 10-9 10-11 11-7 11-8 11-10'}
PAPER = {data: {tuple(map(int, pair.split('-'))) for pair in text.split()} for data, text in PAPER.items()}
PAPER_BANDS = {'Plain': (2, 0, 0), 'Bootstrapping': (9, 4, 9), 'Averaging': (3, 8, 3), 'Both (MOAT)': (17, 7, 7)}


# ## 4. Reproduction: the CNN with federated averaging
#
# The CNN of the TabFIDS code: the 78 features become a 2 x 39 image, four convolution layers and two dense layers. In every round each
# node starts from the shared model, trains on a random share (`epochs`) of its own training rows, and the server averages the 11 models,
# weighted by their number of rows (FedAvg). In the last round, every node's own model is tested on the test rows of all 11 nodes,
# before the averaging.
#
# Two more runs on MOAT's data: **CNN alone** (every node keeps training its own model and nothing is shared; the fair comparison for
# section 5) and **4x training** (0.5 instead of 0.125 of the rows per round).


def new_cnn(device=DEVICE):
    return nn.Sequential(nn.Unflatten(1, (1, 2, 39)),
                         nn.Conv2d(1, 256, (1, 3)), nn.ReLU(),
                         nn.Conv2d(256, 256, (2, 3)), nn.LeakyReLU(0.3),
                         nn.Conv2d(256, 256, (1, 3)), nn.Dropout(0.2),
                         nn.Conv2d(256, 80, (1, 3)), nn.ReLU(), nn.Flatten(),
                         nn.Linear(2480, 128), nn.ReLU(), nn.Linear(128, 2)).to(device)


def cnn_train(model, rows, epochs, avg):
    """One node trains on a random share `epochs` of its rows, in batches of BATCH rows."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=GPU)
    model.train()
    rows = rows[torch.randperm(len(rows), device=DEVICE)][:max(1, round(epochs * len(rows) / BATCH)) * BATCH]
    for group in rows.split(1024):                      # averaging works on groups of 1,024 rows
        x, y = XT[group], YT[group]
        if avg:
            x = average_torch(x, y)
        for xb, yb in zip(x.split(BATCH), y.split(BATCH)):
            with torch.autocast('cuda', enabled=GPU):
                loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


@torch.no_grad()
def cnn_test(model, test_rows, avg):
    """For the test rows of each node: the share of normal rows without an alarm, and the share of attack rows found."""
    model.eval()
    result = []
    for rows in test_rows:
        rows, right = rows[torch.randperm(len(rows), device=DEVICE)], []
        for group in rows.split(1024):
            x, y = XT[group], YT[group]
            with torch.autocast('cuda', enabled=GPU):
                right.append(model(average_torch(x, y) if avg else x).argmax(1) == y)
        right, y = torch.cat(right).float(), YT[rows]
        result.append([right[y == 0].mean().item(), right[y == 1].mean().item()])
    return result


def cnn(data, seed, alone=False, more=1):
    """FedAvg with the CNN. alone=True: every node keeps its own model and nothing is shared. more: times more training per round."""
    s, start = DATA[data], time.time()
    torch.manual_seed(seed)
    train_rows, test_rows = make_nodes(s['boot'], seed)
    epochs = s['epochs'] * more
    if not FULL:                                        # quick mode: a sample of every node, one pass per round
        rng = np.random.default_rng(seed)
        train_rows, epochs = [sample(rows, rng) for rows in train_rows], 1.0
    train_rows = [torch.from_numpy(rows).to(DEVICE) for rows in train_rows]
    test_rows = [torch.from_numpy(rows).to(DEVICE) for rows in test_rows]
    share = [len(rows) / sum(map(len, train_rows)) for rows in train_rows]    # FedAvg weights
    model = new_cnn()
    shared = {key: w.clone() for key, w in model.state_dict().items()}
    own = [shared] * 11                                 # the models of the nodes, when nothing is shared
    for rnd in range(1, ROUNDS + 1):
        mean, result = {key: torch.zeros_like(w) for key, w in shared.items()}, []
        for k in range(11):
            model.load_state_dict(own[k] if alone else shared)
            cnn_train(model, train_rows[k], epochs, s['avg'])
            if alone:
                own[k] = {key: w.clone() for key, w in model.state_dict().items()}
            for key, w in model.state_dict().items():
                mean[key] += share[k] * w
            if rnd == ROUNDS:                           # every node's own model is tested before the last averaging
                result.append(cnn_test(model, test_rows, s['avg']))
        shared = mean                                   # the server averages the 11 models
        print(f'\r  round {rnd} of {ROUNDS}, {(time.time() - start) / 60:.1f} min   ', end='')
    print()
    method = 'CNN alone' if alone else 'CNN, federated' if more == 1 else f'CNN, {more}x training'
    return dict(result={method: result})


# ## 5. Extension 1: classical models on every node, and probability voting
#
# The CNN is replaced by the classification methods of the course, with scikit-learn's default settings: decision tree (DT), random forest
# (RF), k-nearest neighbours (KNN), Gaussian naive Bayes (NB) and a linear SVM (calibrated, so that it gives probabilities). DT, RF, KNN
# and NB have no weights that FedAvg could average, so every node trains its own models on its own data and shares nothing. Each node
# trains on `TRAIN_ROWS` random rows of its training data, with the same steps of the chosen kind of data. **Voting** is the mean of the
# five probabilities, with an alarm above 0.5. The test rows are the same as for the CNN.


def make_models(seed):
    return {'DT': DecisionTreeClassifier(random_state=seed),
            'RF': RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
            'KNN': KNeighborsClassifier(n_neighbors=5, algorithm='brute', n_jobs=-1),
            'NB': GaussianNB(),
            'SVM': CalibratedClassifierCV(LinearSVC(dual=False), cv=3)}


def classical(data, seed):
    """Every node trains the five models on its own rows; every model is tested on the test rows of all 11 nodes."""
    s, rng = DATA[data], np.random.default_rng(seed)
    train_rows, test_rows = make_nodes(s['boot'], seed)
    xt, yt, node = test_set(test_rows, s['avg'], rng)
    result = {name: [] for name in MODELS + ['Voting']}
    cost = {name: dict(train_s=[], predict_ms=[], size_mb=[]) for name in MODELS}
    for k in range(11):
        x, y = get(sample(train_rows[k], rng), s['avg'])
        chance = {}
        for name, model in make_models(seed).items():
            start = time.perf_counter()
            model.fit(x, y)
            middle = time.perf_counter()
            chance[name] = model.predict_proba(xt)[:, 1]
            cost[name]['train_s'].append(middle - start)
            cost[name]['predict_ms'].append((time.perf_counter() - middle) / len(xt) * 1e6)    # ms per 1,000 rows
            cost[name]['size_mb'].append(len(pickle.dumps(model)) / 1e6)
        chance['Voting'] = np.mean([chance[name] for name in MODELS], axis=0)                 # probability voting
        for name, p in chance.items():
            result[name].append(scores(p > 0.5, yt, node))
        print(f'\r  node {k + 1} of 11   ', end='')
    print()
    return dict(result=result, cost=cost)


# ## 6. Extension 2: a linear SVM with federated averaging
#
# A linear SVM (`SGDClassifier` with hinge loss) has weights, so it can be trained exactly like the CNN: the same nodes and rows, the same
# `epochs` per round, the same number of rounds, FedAvg weighted by rows, and every node's own model tested in the last round.


def federated_svm(data, seed):
    s, rng = DATA[data], np.random.default_rng(seed)
    train_rows, test_rows = make_nodes(s['boot'], seed)
    xt, yt, node = test_set(test_rows, s['avg'], rng)
    if not FULL:                                         # quick mode: a sample of every node
        train_rows = [sample(rows, rng) for rows in train_rows]
    share = np.array([len(rows) for rows in train_rows]) / sum(len(rows) for rows in train_rows)
    svms = [SGDClassifier(loss='hinge', random_state=seed) for _ in range(11)]
    w, b = np.zeros((1, X.shape[1])), np.zeros(1)        # the shared model: 78 weights and 1 bias
    for rnd in range(1, ROUNDS + 1):
        new_w, new_b, result = 0, 0, []
        for k, svm in enumerate(svms):
            x, y = get(rng.permutation(train_rows[k])[:round(s['epochs'] * len(train_rows[k]))], s['avg'])
            svm.coef_, svm.intercept_ = w.copy(), b.copy()      # start from the shared model
            svm.partial_fit(x.astype(np.float64), y, classes=[0, 1])
            new_w, new_b = new_w + share[k] * svm.coef_, new_b + share[k] * svm.intercept_
            if rnd == ROUNDS:                                   # every node's own model is tested before the last averaging
                result.append(scores(svm.decision_function(xt) > 0, yt, node))
        w, b = new_w, new_b                                     # the server averages the 11 models
        print(f'\r  round {rnd} of {ROUNDS}   ', end='')
    print()
    return dict(result={'SVM, federated': result})


# ## 7. Extension 3: fewer features
#
# RF on MOAT's data (bootstrapping and averaging), with the same rows as in section 5, but with fewer features: PCA with 10 and with 20
# components (every node fits its own PCA on its own training rows), or without one group of features at a time.


GROUPS = {'port': r'^Destination Port$', 'flags': r'Flag', 'timing': r'Duration|IAT|Active|Idle',
          'rates and windows': r'/s$|Bulk|Down/Up|Init_Win'}            # all other features: 'sizes and counts'


def group_of(feature):
    return next((group for group, pattern in GROUPS.items() if re.search(pattern, feature)), 'sizes and counts')


GROUP = [group_of(feature) for feature in FEATURES]
VARIANTS = {'PCA, 10 parts': ('pca', 10), 'PCA, 20 parts': ('pca', 20)}
VARIANTS.update({f'without {group}': ('drop', group) for group in [*GROUPS, 'sizes and counts']})
print(pd.Series(GROUP).value_counts().rename('features in each group').to_string())


def fewer_features(variant, seed):
    kind, value = VARIANTS[variant]
    s, rng = DATA['Both (MOAT)'], np.random.default_rng(seed)
    train_rows, test_rows = make_nodes(s['boot'], seed)
    xt, yt, node = test_set(test_rows, s['avg'], rng)
    result, train_s = [], []
    for k in range(11):
        x, y = get(sample(train_rows[k], rng), s['avg'])
        if kind == 'pca':
            pca = PCA(value, random_state=seed).fit(x)
            x, xk = pca.transform(x), pca.transform(xt)
        else:
            keep = [i for i, group in enumerate(GROUP) if group != value]
            x, xk = x[:, keep], xt[:, keep]
        model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
        start = time.perf_counter()
        model.fit(x, y)
        train_s.append(time.perf_counter() - start)
        result.append(scores(model.predict(xk) == 1, yt, node))
        print(f'\r  node {k + 1} of 11   ', end='')
    print()
    return dict(result={variant: result}, train_s=train_s)


# ## 8. Run every part
#
# Every finished part is saved as one JSON file in `runs/` and skipped the next time. The CNN parts come first because they need the GPU.


def file_of(part, name, seed):
    return OUT + 'runs/' + re.sub(r'[^A-Za-z0-9]+', '_', f'{part} {name} seed {seed}') + '.json'


def save(path, out):
    with open(path + '.part', 'w') as f:
        json.dump(out, f)
    os.replace(path + '.part', path)                     # a half-written file never looks finished


def load(part, name, seed):
    path = file_of(part, name, seed)
    return json.load(open(path))['result'] if os.path.exists(path) else None


PARTS = {'cnn': cnn,
         'cnn alone': lambda data, seed: cnn(data, seed, alone=True),
         'cnn 4x': lambda data, seed: cnn(data, seed, more=4),
         'classical': classical,
         'svm federated': federated_svm,
         'features': fewer_features}
PLAN = ([('cnn', data, seed) for seed in SEEDS for data in DATA] +
        [(part, 'Both (MOAT)', seed) for seed in SEEDS for part in ('cnn alone', 'cnn 4x')] +
        [(part, data, seed) for seed in SEEDS for part in ('classical', 'svm federated') for data in DATA] +
        [('features', variant, seed) for seed in SEEDS for variant in VARIANTS])

session, no_gpu = time.time(), 0
for part, name, seed in PLAN:
    path = file_of(part, name, seed)
    if os.path.exists(path):
        continue
    if part.startswith('cnn') and not GPU:
        no_gpu += 1
        continue
    print(f'{part} | {name} | seed {seed}')
    start = time.time()
    out = PARTS[part](name, seed)
    out['minutes'] = (time.time() - start) / 60
    save(path, out)
    found = ', '.join(f'{method} {len(pairs(result))}' for method, result in out['result'].items())
    print(f'  {out["minutes"]:.1f} min | unseen pairs above 70%: {found}')
finished = sum(os.path.exists(file_of(*job)) for job in PLAN)
print(f'\n{finished} of {len(PLAN)} parts finished; this session took {(time.time() - session) / 60:.0f} min.')
if no_gpu:
    print(f'{no_gpu} CNN parts need a GPU: install PyTorch with CUDA (see the top of this file) and run the script again.')


# ## 9. Results: reproduction
#
# The paper's four setups with the CNN, over the seeds, against the paper's Fig. 5 and Table I. "The same" counts the pairs that are also
# pairs of the paper. The two extra runs are compared with the pairs of MOAT.


METHODS = ['CNN, federated', 'CNN alone', 'CNN, 4x training', 'SVM, federated'] + MODELS + ['Voting']
rows = []
for part, name, seed in PLAN:
    if part != 'features' and os.path.exists(file_of(part, name, seed)):
        for method, result in load(part, name, seed).items():
            found = pairs(result)
            rows.append(dict(method=method, data=name, seed=seed, pairs=len(found), same=len(found & PAPER[name]),
                             own=own_accuracy(result), bands=bands(result)))
RUNS = pd.DataFrame(rows, columns=['method', 'data', 'seed', 'pairs', 'same', 'own', 'bands'])
RUNS.drop(columns='bands').to_csv(OUT + 'all_runs.csv', index=False)


def spread(values):
    """Mean of the seeds, with the lowest and the highest seed in brackets."""
    values = list(values)
    return f'{np.mean(values):.1f}' + (f' ({min(values):g}-{max(values):g})' if len(values) > 1 else '')


def names(found):
    return ' '.join(f'{i}-{j}' for i, j in sorted(found)) or 'none'


CNN_RUNS = [('CNN, federated', data) for data in ['Both (MOAT)', 'Bootstrapping', 'Averaging', 'Plain']] + \
           [('CNN alone', 'Both (MOAT)'), ('CNN, 4x training', 'Both (MOAT)')]
LABEL = {'CNN alone': 'MOAT, every node alone', 'CNN, 4x training': 'MOAT, 4x training per round'}
table = []
for method, data in CNN_RUNS:
    r = RUNS[(RUNS.method == method) & (RUNS.data == data)]
    if len(r):
        table.append({'setup': LABEL.get(method, DATA[data]['paper']),
                      'paper: pairs (>90, 80-90, 70-80%)': f'{len(PAPER[data])} {PAPER_BANDS[data]}',
                      'here: pairs per seed': ', '.join(map(str, r.pairs)),
                      'mean (range)': spread(r.pairs),
                      'mean (>90, 80-90, 70-80%)': ', '.join(f'{v:.1f}' for v in np.mean(list(r.bands), axis=0)),
                      'the same as the paper': spread(r.same),
                      'own attack (%)': spread(r.own)})
REPRODUCTION = pd.DataFrame(table)
REPRODUCTION.to_csv(OUT + 'reproduction.csv', index=False)
print(REPRODUCTION.to_string(index=False) if table else 'No CNN results yet.')

print("\nThe paper's pairs over the seeds (what did and did not reproduce):")
for data in ['Both (MOAT)', 'Bootstrapping', 'Averaging', 'Plain']:
    found = [pairs(load('cnn', data, seed)['CNN, federated']) for seed in SEEDS if load('cnn', data, seed)]
    if found:
        every, some = set.intersection(*found), set.union(*found)
        print(f"- {DATA[data]['paper']} ({len(PAPER[data])} pairs in the paper): in every seed {len(every & PAPER[data])}, "
              f"in some seeds {len((some - every) & PAPER[data])}, never: {names(PAPER[data] - some)}. "
              f"In every seed but not in the paper: {names(every - PAPER[data])}.")


BLUE, ORANGE, TEXT, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e5e5e5'


def heatmap(ax, result, paper, title):
    """Attack accuracy of the unseen pairs: blue above 70%, 80% and 90%. Orange dot: a pair of the paper."""
    accuracy = accuracy_table(result)
    np.fill_diagonal(accuracy, 0)
    level = (accuracy > 70).astype(int) + (accuracy > 80) + (accuracy > 90)
    ax.imshow(level, cmap=ListedColormap(['white', '#b6d5f8', '#519ced', '#0f4a96']), vmin=0, vmax=3)
    for i, j in paper:
        ax.plot(j - 1, i - 1, 'o', markersize=6, color=ORANGE, markeredgecolor='white')
    ax.set_xticks(range(11), range(1, 12))
    ax.set_yticks(range(11), range(1, 12))
    ax.set_xticks(np.arange(-0.5, 11), minor=True)
    ax.set_yticks(np.arange(-0.5, 11), minor=True)
    ax.grid(which='minor', color='#dcdcdc')
    ax.tick_params(which='both', length=0)
    ax.set(xlabel='Tested on attack', ylabel='Trained on attack')
    found = pairs(result)
    ax.set_title(f'{title}: {len(found)} pairs, {len(found & paper)} the same', loc='left', fontsize=10)


def heatmaps(panels, title, file, cols=3):
    """panels: (title, result, pairs of the paper). Saved as a PNG file for the report."""
    if not panels:
        return
    cols = min(cols, len(panels))
    fig, axes = plt.subplots(math.ceil(len(panels) / cols), cols, figsize=(5.2 * cols, 5.4 * math.ceil(len(panels) / cols)),
                             squeeze=False, constrained_layout=True)
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    for ax, (name, result, paper) in zip(axes.flat, panels):
        heatmap(ax, result, paper, name)
    fig.suptitle(title + ' Blue: attack accuracy 70-80%, 80-90%, above 90% (dark). Orange dot: a pair of the paper.')
    fig.savefig(OUT + file, dpi=150, bbox_inches='tight')
    plt.close(fig)


seed, panels = SEEDS[0], []
for method, data in CNN_RUNS:
    part = {'CNN, federated': 'cnn', 'CNN alone': 'cnn alone', 'CNN, 4x training': 'cnn 4x'}[method]
    result = load(part, data, seed)
    if result:
        panels.append((LABEL.get(method, DATA[data]['paper']), result[method], PAPER[data]))
heatmaps(panels, f'The CNN, seed {seed}.', 'reproduction_heatmaps.png')
print('Attacks:', ', '.join(f'{i} {attack}' for i, attack in enumerate(ATTACKS, 1)))


# ## 10. Results: extensions
#
# Every method on the four kinds of data, as the mean of the seeds (lowest and highest seed in brackets).


def by_method(column):
    t = RUNS.groupby(['method', 'data'])[column].agg(spread).unstack()
    return t.reindex(index=[m for m in METHODS if m in t.index], columns=[d for d in DATA if d in t.columns]).fillna('-')


print('Unseen pairs above 70% (of 110). The paper:', ', '.join(f'{data} {len(found)}' for data, found in PAPER.items()))
print(by_method('pairs').to_string())
print('\nHow many of them are pairs of the paper')
print(by_method('same').to_string())
print('\nAccuracy on the attack the model trained on (%)')
print(by_method('own').to_string())
for column in ('pairs', 'same', 'own'):
    by_method(column).to_csv(OUT + f'extension_{column}.csv')


fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True, constrained_layout=True)
for ax, data in zip(axes.flat, DATA):
    groups = RUNS[RUNS.data == data].groupby('method')['pairs']
    methods = [m for m in METHODS if m in groups.groups]
    mean, low, high = groups.mean()[methods], groups.min()[methods], groups.max()[methods]
    y = np.arange(len(methods))
    ax.barh(y, mean, height=0.62, color=[ORANGE if m.startswith('CNN') else BLUE for m in methods])
    ax.hlines(y, low, high, color=TEXT, linewidth=1.2)
    for yi, value, top in zip(y, mean, high):
        ax.text(max(value, top) + 0.8, yi, f'{value:.0f}', va='center', fontsize=8, color=TEXT,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
    ax.axvline(len(PAPER[data]), color=TEXT, linestyle='--', linewidth=1)
    ax.set_xlim(0, RUNS.pairs.max() * 1.12 + 2)
    ax.set_yticks(y, methods)
    ax.invert_yaxis()
    ax.set_title(f'{data} (paper: {len(PAPER[data])} pairs)', loc='left', fontsize=11, color=TEXT)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel('Unseen pairs above 70% (of 110), mean of the seeds', color=MUTED)
fig.legend(handles=[Patch(color=ORANGE, label="The paper's CNN"), Patch(color=BLUE, label='Classical models (extension)'),
                    Line2D([], [], color=TEXT, linewidth=1.2, label='Lowest to highest seed'),
                    Line2D([], [], color=TEXT, linewidth=1, linestyle='--', label='The paper')],
           loc='outside upper center', ncol=4, frameon=False)
fig.savefig(OUT + 'extension_pairs.png', dpi=150, bbox_inches='tight')
plt.close(fig)

data, seed, panels = 'Both (MOAT)', SEEDS[0], []
if load('cnn alone', data, seed):
    panels.append(('CNN alone', load('cnn alone', data, seed)['CNN alone'], PAPER[data]))
if load('classical', data, seed):
    result = load('classical', data, seed)
    best = max(MODELS, key=lambda m: len(pairs(result[m])))
    panels += [(f'{best} (most pairs of the five)', result[best], PAPER[data]), ('Voting', result['Voting'], PAPER[data])]
if load('svm federated', data, seed):
    panels.append(('SVM, federated', load('svm federated', data, seed)['SVM, federated'], PAPER[data]))
heatmaps(panels, f"MOAT's data (Both), seed {seed}.", 'extension_heatmaps.png', cols=4)


# ## 11. Results: fewer features
#
# RF on MOAT's data, as the mean of the seeds.


rows = []
for seed in SEEDS:
    if load('classical', 'Both (MOAT)', seed):
        rows.append(('all features', len(FEATURES), seed, load('classical', 'Both (MOAT)', seed)['RF']))
    for variant, (kind, value) in VARIANTS.items():
        if load('features', variant, seed):
            number = value if kind == 'pca' else len(FEATURES) - GROUP.count(value)
            rows.append((variant, number, seed, load('features', variant, seed)[variant]))
fewer = pd.DataFrame([dict(features=variant, number=number, pairs=len(pairs(result)), same=len(pairs(result) & PAPER['Both (MOAT)']),
                           own=own_accuracy(result)) for variant, number, seed, result in rows],
                     columns=['features', 'number', 'pairs', 'same', 'own'])
FEWER = fewer.groupby(['features', 'number'], sort=False).agg(spread).reset_index()
FEWER.columns = ['features', 'how many', 'unseen pairs', 'the same as the paper', 'own attack (%)']
FEWER.to_csv(OUT + 'fewer_features.csv', index=False)
print(FEWER.to_string(index=False))


# ## 12. Cost, and the files for the report
#
# The classical models are timed while they run (on `TRAIN_ROWS` rows per node). The CNN and the federated SVM are timed here on this
# computer's CPU (the CNN on five training batches of 256 rows and 1,024 predicted rows, the SVM on one pass over 50,000 rows of node 1),
# and their training time is worked out for the mean number of rows that a node of MOAT trains on (all rounds). The
# time of the CNN runs on the GPU comes from section 8.


def cnn_cost():
    """The CNN on the CPU: seconds per training row, ms per 1,000 predicted rows, and the number of weights."""
    torch.manual_seed(0)
    model = new_cnn('cpu')
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    x, y = torch.rand(BATCH, X.shape[1]), torch.randint(0, 2, (BATCH,))
    for step in range(6):                                # the first step only warms up
        if step == 1:
            start = time.perf_counter()
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    train_s = (time.perf_counter() - start) / (5 * BATCH)
    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        model(torch.rand(1024, X.shape[1]))
        predict_ms = (time.perf_counter() - start) / 1024 * 1e6
    return train_s, predict_ms, sum(p.numel() for p in model.parameters())


def svm_cost(rows):
    """The federated SVM on the CPU: seconds per training row and ms per 1,000 predicted rows."""
    x, y = get(np.random.default_rng(0).permutation(rows)[:50000], True)
    svm = SGDClassifier(loss='hinge', random_state=0)
    start = time.perf_counter()
    svm.partial_fit(x.astype(np.float64), y, classes=[0, 1])
    train_s = (time.perf_counter() - start) / len(x)
    start = time.perf_counter()
    svm.decision_function(x)
    return train_s, (time.perf_counter() - start) / len(x) * 1e6


costs = {}
for data in DATA:
    for seed in SEEDS:
        path = file_of('classical', data, seed)
        if os.path.exists(path):
            for name, values in json.load(open(path))['cost'].items():
                for key, v in values.items():
                    costs.setdefault(name, {}).setdefault(key, []).extend(v)
COST = pd.DataFrame([[f'{TRAIN_ROWS:,}', round(np.mean(c['train_s']), 2), round(np.mean(c['predict_ms']), 3),
                      round(1000 * np.mean(c['size_mb']), 1)] for c in costs.values()], index=list(costs),
                    columns=['trains on (rows per node)', 'training (s per node)', 'prediction (ms per 1,000 rows)', 'size (KB per node)'])
node_rows = make_nodes(True, SEEDS[0])[0]
trained = ROUNDS * DATA['Both (MOAT)']['epochs'] * np.mean([len(rows) for rows in node_rows])   # mean rows a MOAT node trains on
train_s, predict_ms = svm_cost(node_rows[0])
COST.loc['SVM, federated'] = {'trains on (rows per node)': f'{trained:,.0f}', 'training (s per node)': round(trained * train_s, 2),
                              'prediction (ms per 1,000 rows)': round(predict_ms, 3), 'size (KB per node)': round((X.shape[1] + 1) * 8 / 1000, 1)}
train_s, predict_ms, weights = cnn_cost()
COST.loc['CNN'] = {'trains on (rows per node)': f'{trained:,.0f}', 'training (s per node)': round(trained * train_s),
                   'prediction (ms per 1,000 rows)': round(predict_ms, 3), 'size (KB per node)': round(weights * 4 / 1000, 1)}
COST.to_csv(OUT + 'cost.csv')
print('On the CPU of this computer:')
print(COST.to_string())
hours = 11 * trained * train_s / 3600
print(f'\nThe CNN has {weights:,} weights, the federated SVM {X.shape[1] + 1}. On this CPU the CNN would need about '
      + (f'{hours:.1f} hours' if hours >= 1 else f'{hours * 60:.0f} minutes') + ' to train the 11 nodes of MOAT once.')
gpu = [json.load(open(file_of(part, 'Both (MOAT)', seed))).get('minutes') for part in ('cnn', 'cnn alone') for seed in SEEDS
       if os.path.exists(file_of(part, 'Both (MOAT)', seed))]
gpu = [round(m, 1) for m in gpu if m]
if gpu:
    print(f'On the GPU, one run of MOAT (11 nodes, {ROUNDS} rounds, with loading and testing) took {spread(gpu)} minutes.')


archive = shutil.make_archive(HOME + f'moat_results_{MODE}', 'zip', OUT)    # tables (CSV), figures (PNG) and every run (JSON)
print('All results in one file:', archive)
