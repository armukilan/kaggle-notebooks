# %% [code] {"jupyter":{"outputs_hidden":false}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [code] {"execution":{"iopub.status.busy":"2026-12-01T03:18:28.219789Z","iopub.execute_input":"2026-12-01T03:18:28.220129Z","iopub.status.idle":"2026-12-01T03:18:29.859801Z","shell.execute_reply.started":"2026-12-01T03:18:28.220092Z","shell.execute_reply":"2026-12-01T03:18:29.857830Z"}}
# Cell 1: Imports and settings
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
from scipy.sparse import coo_matrix, diags

COMP_DIR = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_PATH = f'{COMP_DIR}/train.parquet'
TEST_PATH = f'{COMP_DIR}/test.parquet'
SAMPLE_SUB_PATH = f'{COMP_DIR}/sample_submission.csv'
SUBMISSION_PATH = '/kaggle/working/submission.csv'

BIN = 0.1          # m/z bin width (Da)
N_BINS = 13000     # covers m/z up to 1300
TOP_PEAKS = 50     # keep the 50 most intense peaks per spectrum
TOP_K = 50         # nearest training spectra to look at per query
N_GUESSES = 25     # max guesses per molecule (competition limit)

# %% [code] {"execution":{"iopub.status.busy":"2026-12-01T03:19:01.108499Z","iopub.execute_input":"2026-12-01T03:19:01.109409Z","iopub.status.idle":"2026-12-01T03:19:17.154768Z","shell.execute_reply.started":"2026-12-01T03:19:01.109372Z","shell.execute_reply":"2026-12-01T03:19:17.153813Z"}}
# Cell 2: Load the training data
cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'ms2_mzs', 'ms2_normalized_intensities']

# enveda-180 is drug-like synthetic chemistry (a different region from natural products).
# Dropping it halves the data and keeps memory/time small.
train = pd.read_parquet(TRAIN_PATH, columns=cols,
                        filters=[('ingest_lib', '!=', 'enveda-180')]).reset_index(drop=True)

# Give every structure an integer code, and remember its SMILES
codes, uniques = pd.factorize(train.inchikey14)
train['code'] = codes
code_to_smiles = train.drop_duplicates('code').set_index('code').normalized_smiles.to_dict()

print(len(train), 'spectra,', len(uniques), 'structures')

# %% [code] {"execution":{"iopub.status.busy":"2026-12-01T03:19:19.415386Z","iopub.execute_input":"2026-12-01T03:19:19.416086Z","iopub.status.idle":"2026-12-01T03:19:49.021562Z","shell.execute_reply.started":"2026-12-01T03:19:19.416028Z","shell.execute_reply":"2026-12-01T03:19:49.020406Z"}}
# Cell 3: Turn spectra into vectors
def spectra_to_matrix(mzs_col, ints_col):
    """Each spectrum -> sparse vector: bin the m/z, sqrt the intensity, scale to length 1."""
    rows, cols_, vals = [], [], []
    for i, (mz, it) in enumerate(zip(mzs_col, ints_col)):
        if len(it) > TOP_PEAKS:
            keep = np.argpartition(it, -TOP_PEAKS)[-TOP_PEAKS:]
            mz, it = mz[keep], it[keep]
        b = (mz / BIN).astype(np.int32)
        ok = b < N_BINS
        cols_.append(b[ok])
        vals.append(np.sqrt(it[ok]).astype(np.float32))
        rows.append(np.full(ok.sum(), i, dtype=np.int32))
    X = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols_))),
                   shape=(len(mzs_col), N_BINS), dtype=np.float32).tocsr()
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
    norms[norms == 0] = 1
    return diags(1 / norms).astype(np.float32) @ X

X_train = spectra_to_matrix(train.ms2_mzs.values, train.ms2_normalized_intensities.values)
print(X_train.shape, X_train.nnz, 'non-zero values')

# %% [code] {"execution":{"iopub.status.busy":"2026-12-01T03:20:01.838265Z","iopub.execute_input":"2026-12-01T03:20:01.839214Z","iopub.status.idle":"2026-12-01T03:20:01.848346Z","shell.execute_reply.started":"2026-12-01T03:20:01.839184Z","shell.execute_reply":"2026-12-01T03:20:01.847313Z"}}
# Cell 4: Search and ranking functions
def search(X_db, X_query, k=TOP_K, chunk=64):
    """For each query spectrum, return the k most similar database spectra (cosine similarity)."""
    all_idx, all_sc = [], []
    for s in tqdm(range(0, X_query.shape[0], chunk)):
        Q = X_query[s:s + chunk].T.toarray()            # (bins, chunk)
        S = np.ascontiguousarray((X_db @ Q).T)          # (chunk, n_db) similarities
        idx = np.argpartition(S, -k, axis=1)[:, -k:]    # top-k per query
        all_idx.append(idx)
        all_sc.append(np.take_along_axis(S, idx, axis=1))
    return np.vstack(all_idx), np.vstack(all_sc)

def rank_structures(idx, scores, db_codes, groups):
    """Combine all spectra of one molecule into one ranked list of structure codes."""
    per_mol = defaultdict(lambda: defaultdict(float))
    for i, g in enumerate(groups):
        best = {}                                       # best score per structure for this spectrum
        for j, s in zip(idx[i], scores[i]):
            c = db_codes[j]
            if s > best.get(c, 0):
                best[c] = s
        for c, s in best.items():
            per_mol[g][c] += s                          # each spectrum votes
    return {g: [c for c, _ in sorted(d.items(), key=lambda x: -x[1])[:N_GUESSES]]
            for g, d in per_mol.items()}

# %% [code] {"execution":{"iopub.status.busy":"2026-12-01T03:20:18.502862Z","iopub.execute_input":"2026-12-01T03:20:18.503246Z","iopub.status.idle":"2026-12-01T03:20:52.485815Z","shell.execute_reply.started":"2026-12-01T03:20:18.503223Z","shell.execute_reply":"2026-12-01T03:20:52.484730Z"}}
# Cell 5: Validate (to get a real score)
rng = np.random.RandomState(0)

# structures that have at least 2 spectra
counts = train.groupby('code').size()
val_codes = rng.choice(counts[counts >= 2].index.values, size=500, replace=False)

# hide ONE spectrum per chosen structure
val_rows = train[train.code.isin(val_codes)].groupby('code').head(1).index.values
keep = np.setdiff1d(np.arange(len(train)), val_rows)

X_db = X_train[keep]
db_codes = train.code.values[keep]
true_codes = train.code.values[val_rows]

idx, sc = search(X_db, X_train[val_rows])
ranked = rank_structures(idx, sc, db_codes, groups=np.arange(len(val_rows)))

mrr = 0.0
for i, true in enumerate(true_codes):
    r = ranked.get(i, [])
    if true in r:
        mrr += 1 / (r.index(true) + 1)
print('Validation MRR@25:', mrr / len(true_codes))

# %% [code] {"execution":{"iopub.status.busy":"2026-12-01T03:21:04.971631Z","iopub.execute_input":"2026-12-01T03:21:04.972288Z","iopub.status.idle":"2026-12-01T03:22:08.968403Z","shell.execute_reply.started":"2026-12-01T03:21:04.972256Z","shell.execute_reply":"2026-12-01T03:22:08.967314Z"}}
# Cell 6: Predict on the test set and write submission.csv
test = pd.read_parquet(TEST_PATH, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities'])
X_test = spectra_to_matrix(test.ms2_mzs.values, test.ms2_normalized_intensities.values)

# search the FULL training set this time
idx, sc = search(X_train, X_test)
ranked = rank_structures(idx, sc, train.code.values, groups=test.molecule_id.values)

sub = pd.read_csv(SAMPLE_SUB_PATH)
def make_guesses(mol_id):
    codes_ = ranked.get(mol_id, [])
    return ';'.join(code_to_smiles[c] for c in codes_) if codes_ else 'CCO'

sub['smiles'] = sub.molecule_id.apply(make_guesses)
sub.to_csv(SUBMISSION_PATH, index=False)

print(sub.shape, 'max guesses:', sub.smiles.str.split(';').map(len).max())
sub.head()