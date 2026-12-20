"""All fixed constants of the study. The method is fixed: change nothing here
without re-running the full pipeline and re-checking every number in the report."""

from pathlib import Path

import numpy as np

# --- paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "data" / "creditcard.csv"
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions.npz"
RESULTS_EXP = RESULTS / "experiments"
FIGURES = RESULTS / "figures"
REPORT_DIR = ROOT / "report"

# --- data --------------------------------------------------------------------
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492
PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *PCA_COLS, "Amount", "Class"]
FEATURE_NAMES = [*PCA_COLS, "log_amount", "hour"]

# --- rolling out-of-time folds (fractions of the time-ordered data) -------------
FOLDS = [(0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
VAL_FRACTION = 0.1
# (train rows, train frauds, val rows, val frauds, test rows, test frauds)
EXPECTED_FOLDS = [
    (142_403, 269, 28_481, 91, 28_480, 24),
    (170_884, 360, 28_480, 24, 28_481, 33),
    (199_364, 384, 28_481, 33, 28_481, 53),
    (227_845, 417, 28_481, 53, 28_481, 22),
]
EXPECTED_TEST_ROWS = 113_923

# --- models ------------------------------------------------------------------
MODELS = ["lr", "rf", "gb"]
MODEL_LABELS = {"lr": "Logistic regression", "rf": "Random forest", "gb": "Gradient boosting"}
LR_PARAMS = dict(max_iter=3000, C=0.1)
RF_PARAMS = dict(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42)
GB_PARAMS = dict(learning_rate=0.05, max_iter=400, l2_regularization=1.0,
                 early_stopping=False, random_state=42)

# --- cost model (base case) --------------------------------------------------
C_REVIEW = 2.50     # EUR per alert (true or false)
C_FRICTION = 10.0   # EUR extra per false alarm
SHARE = 1.0         # share of a missed fraud's amount that is lost
EFFECT = 1.0        # share of a flagged fraud's loss that is prevented (base case: 1)

# --- calibration -------------------------------------------------------------
PLATT_PARAMS = dict(C=1e6, max_iter=1000)
PLATT_CLIP = 1e-6

# --- policies ----------------------------------------------------------------
POLICIES = ["default", "f1", "cost", "bayes_raw", "bayes_cal", "theory_cal"]
POLICY_LABELS = {
    "default": "Default (0.5)",
    "f1": "F1-optimal",
    "cost": "Cost-optimal",
    "bayes_raw": "Amount-dependent, raw p",
    "bayes_cal": "Amount-dependent, calibrated p",
    "theory_cal": "Elkan t*, calibrated p",
}
DEFAULT_THRESHOLD = 0.5
# 50 + 95 values; 0.05 is in both ranges, so np.unique leaves 144. Ties in a grid search are broken by the first (lowest) threshold.
THRESHOLD_GRID = np.unique(np.concatenate([np.linspace(0.001, 0.05, 50),
                                           np.linspace(0.05, 0.99, 95)]))

# --- bootstrap ---------------------------------------------------------------
BOOT_REPS = 2000
BOOT_SEED = 7          # a fresh default_rng(BOOT_SEED) for every (comparison, model)
COMPARISONS = [("cost", "default"), ("cost", "f1"), ("bayes_cal", "cost"),
               ("bayes_cal", "bayes_raw"), ("theory_cal", "default")]

# --- sensitivity / alert budget ------------------------------------------------
SENS_FRICTION = [0, 2.5, 5, 10, 20, 50]
SENS_SHARE = [0.5, 1, 2, 3]
SENS_REVIEW = [1, 2.5, 5, 10]
BUDGET_FRACTIONS = [0.25, 0.5, 1.0]

# --- figures -----------------------------------------------------------------
ACCENT = "#2a78d6"
GREY = "#808080"
DARK = "#404040"
LIGHT = "#bdbdbd"
DPI = 220
FIG1_XLIM = (0.005, 0.99)

# --- further experiments (calibration, stability, robustness, capacity, amount bands) ---
CAL_BINS = [0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
STAB_REPS = 200
STAB_SEED = 11
PLATEAU_TOL = 0.05
EFFECTS = [1.0, 0.75, 0.5]
AMOUNT_BANDS = [0, 10, 50, 200, 1000, float("inf")]
CAPACITY_BASES = ["cost", "theory_cal"]
RANKINGS = ["probability", "expected_loss", "net_benefit"]

# --- exploratory sensitivity analyses (added after the main study; see Appendix B) ---
PERM_REPS = 20000      # sign-flip permutation test of each paired comparison
PERM_SEED = 13
HOLM_ALPHA = 0.05
BLOCK_MINUTES = [10, 30]  # circular moving-block bootstrap within test windows
BLOCK_SEED = 17
