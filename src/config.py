"""Fixed settings. All of these are decided without looking at DS2 or INCART labels."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MIT_DIR = os.path.join(DATA_DIR, "mitdb")
INCART_DIR = os.path.join(DATA_DIR, "incartdb")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
CACHE_VERSION = "v3"          # bump when data.py changes, so old caches are not reused

# ---- signal ----
FS = 360                      # common sampling rate (INCART is resampled from 257 Hz)
PRE, POST = 108, 144          # 0.3 s before and 0.4 s after the R peak
WIN = PRE + POST
BAND = (0.5, 40.0)
LOCAL_RR_BEATS = 10           # local mean RR uses the last 10 intervals (up to the current beat)
CONTEXT_BEATS = 10            # the beat template for context uses the previous 10 beats

# ---- labels (AAMI EC57). F and Q beats are left out of training and scoring ----
CLASSES = ["N", "S", "V"]
AAMI = {**{s: 0 for s in "NLRBejn"}, **{s: 1 for s in "AaJS"}, **{s: 2 for s in "VE"}}
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")   # every beat mark; all of them count for RR intervals

# ---- de Chazal inter-patient split (paced records 102, 104, 107, 217 excluded) ----
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214,
       219, 221, 222, 228, 231, 232, 233, 234]
INCART = list(range(1, 76))
SAME_SUBJECT = {202: 201}     # records 201 and 202 come from the same person

# ---- decision costs, fixed in advance ----
MISS_COST = 5.0               # SVEB or VEB called normal; every other error costs 1
SENSITIVITY_COSTS = [2.0, 5.0, 10.0]

# ---- models ----
SHRINKAGES = [0.0, 0.05, 0.2, 0.5]
MLP_HIDDEN = (64,)
MLP_ALPHA = 1e-3
MLP_MAX_ITER = 150
MLP_ENSEMBLE_SEEDS = [0, 1, 2]        # headline MLP: average of these posteriors
MLP_REPORT_SEEDS = [0, 1, 2, 3, 4]    # for the mean and SD over seeds

# ---- EM prior estimation ----
EM_MAX_ITER = 1000
EM_TOL = 1e-6

# ---- uncertainty ----
N_BOOT = 2000
BOOT_SEED = 0
PCA_SEED = 0

# ---- feature candidates, written down before the selection was run ----
CANDIDATES = dict(n_pca=[5, 8, 10, 30], log_rr=[False, True], ratios=[False, True],
                  shape=[False, True], ctx=[False, True])

# Frozen after tune_features.py (DS1 patient-grouped CV only). None until then.
FEATURES = dict(n_pca=8, log_rr=True, ratios=True, shape=True, ctx=True)
