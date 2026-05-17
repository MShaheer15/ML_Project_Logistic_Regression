# ══════════════════════════════════════════════════════════════════════════════
#  EEG SEIZURE PREDICTION — FIXED COMPLETE PIPELINE
#  Converted from Codee_updated_1_.ipynb
# ══════════════════════════════════════════════════════════════════════════════

# ── 0. IMPORTS ────────────────────────────────────────────────────────────────
import os
import glob
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import seaborn as sns

import scipy.signal as signal
import scipy.stats  as stats

from sklearn.model_selection      import train_test_split, learning_curve
from sklearn.preprocessing        import (StandardScaler, MinMaxScaler,
                                          PolynomialFeatures, label_binarize)
from sklearn.feature_selection    import VarianceThreshold, SelectKBest, f_classif
from sklearn.decomposition        import PCA
from sklearn.linear_model         import LogisticRegression
from sklearn.metrics              import (accuracy_score, f1_score,
                                          precision_recall_curve, auc)

from imblearn.over_sampling       import SMOTE
from imblearn.under_sampling      import RandomUnderSampler

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12,
                     'axes.titlesize': 13, 'figure.titlesize': 14})
np.random.seed(42)

os.makedirs('plots', exist_ok=True)

print("=" * 70)
print("  EEG SEIZURE PREDICTION — FIXED COMPLETE PIPELINE")
print("=" * 70)
print("Imports completed successfully.\n")


# ── 1. DATA LOADING ───────────────────────────────────────────────────────────

def load_beed(path='BEED_Data.csv'):
    """
    BEED: 16-channel raw EEG, 8 000 samples, 4-class label in column 'y'.
    Sampling frequency: 256 Hz (standard clinical EEG).
    """
    print("Loading BEED Dataset …")
    df = pd.read_csv(path)
    # Robustly find the label column
    label_col = None
    for candidate in ['y', 'label', 'Label', 'class', 'Class']:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError("Cannot find label column in BEED CSV. "
                         f"Columns available: {list(df.columns)}")
    X = df.drop(columns=[label_col])
    y = df[label_col].apply(lambda v: 1 if v == 1 else 0)  # seizure=1, non-seizure=0
    return X, y


def load_epileptic_seizure(path='Epileptic Seizure Recognition.csv'):
    """
    Kaggle Epileptic Seizure Recognition.
    178 pre-extracted time-domain amplitudes per row (NOT raw continuous EEG).
    Class 1 = seizure; 2-5 = non-seizure → converted to binary.
    Sampling frequency listed as 173.61 Hz but filtering is SKIPPED because
    the 178 columns are pre-segmented snapshots, not a continuous signal.
    """
    print("Loading Epileptic Seizure Recognition Dataset …")
    df = pd.read_csv(path)
    for col in ['Unnamed: 0', 'Unnamed']:
        if col in df.columns:
            df = df.drop(columns=[col])
    X = df.drop(columns=['y'])
    y = df['y'].apply(lambda v: 1 if v == 1 else 0)
    return X, y


def load_bonn(base_path='archive(1)/Bonn Univeristy Dataset'):
    """
    Bonn University Dataset: 500 txt files across 5 folders (F, N, O, S, Z).
    Each file = 4 097 raw EEG samples at 173.61 Hz.
    Folder S = seizure (label 1); all others = non-seizure (label 0).
    """
    print("Loading Bonn University Dataset (Raw) …")
    X_list, y_list = [], []
    for folder in ['F', 'N', 'O', 'S', 'Z']:
        folder_path = os.path.join(base_path, folder)
        if not os.path.exists(folder_path):
            print(f"  [WARNING] Folder not found: {folder_path}")
            continue
        label = 1 if folder == 'S' else 0
        for fpath in glob.glob(os.path.join(folder_path, '*.txt')):
            try:
                data = np.loadtxt(fpath)
                X_list.append(data)
                y_list.append(label)
            except Exception as e:
                print(f"  [SKIP] {fpath}: {e}")
    if len(X_list) == 0:
        raise FileNotFoundError(
            f"No Bonn EEG files loaded from '{base_path}'. "
            "Check the path matches your local directory layout.")
    X = pd.DataFrame(X_list)
    y = pd.Series(y_list)
    return X, y


# ── Load & summarise ──────────────────────────────────────────────────────────
X_beed, y_beed = load_beed()
X_epil, y_epil = load_epileptic_seizure()
X_bonn, y_bonn = load_bonn()

datasets_meta = {
    'BEED':              (X_beed, y_beed, 256.0),
    'Epileptic Seizure': (X_epil, y_epil, 173.61),
    'Bonn EEG':          (X_bonn, y_bonn, 173.61),
}

print("\n─── Dataset Shapes & Class Distributions ───")
for name, (X, y, fs) in datasets_meta.items():
    print(f"\n{name}  shape={X.shape}  fs={fs} Hz")
    print(y.value_counts(normalize=True).rename('proportion').to_string())


# ── 1b. CLASS DISTRIBUTION BAR CHART ─────────────────────────────────────────
print("\n" + "=" * 70)
print("  CLASS DISTRIBUTION BAR CHARTS")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Class Distribution Across Datasets', fontsize=14, fontweight='bold')

dataset_list = [
    ('BEED',              y_beed),
    ('Epileptic Seizure', y_epil),
    ('Bonn EEG',          y_bonn),
]

colors = sns.color_palette('muted')

for ax, (ds_name, y) in zip(axes, dataset_list):
    counts     = y.value_counts().sort_index()
    class_lbls = [str(c) for c in counts.index]
    bars = ax.bar(class_lbls, counts.values,
                  color=colors[:len(counts)], edgecolor='white', linewidth=0.8)

    total = counts.sum()
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.01,
                f'{cnt}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=9)

    ax.set_title(ds_name, fontsize=12)
    ax.set_xlabel('Class Label')
    ax.set_ylabel('Sample Count')
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('plots/class_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved → plots/class_distribution.png")

print("\n  Class counts per dataset:")
for ds_name, y in dataset_list:
    counts = y.value_counts().sort_index()
    total  = counts.sum()
    dist   = ', '.join(f'class {c}: {n} ({n/total*100:.1f}%)'
                       for c, n in counts.items())
    print(f"  {ds_name:<22}  {dist}")


# ── 2. PIPELINE A — SIGNAL-INTEGRITY-FIRST ────────────────────────────────────
#   Steps: Z-score → bandpass + notch filter → epoch rejection → feature select

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Apply zero-phase Butterworth bandpass with reflective padding for short signals."""
    nyq  = 0.5 * fs
    low  = np.clip(lowcut  / nyq, 0.001, 0.999)
    high = np.clip(highcut / nyq, 0.001, 0.999)
    b, a = signal.butter(order, [low, high], btype='band')

    n       = len(data)
    min_len = 3 * max(len(a), len(b)) + 5
    if n < min_len:
        pad  = min_len - n
        data = np.pad(data, pad, mode='reflect')
        out  = signal.filtfilt(b, a, data)
        return out[pad:-pad]
    return signal.filtfilt(b, a, data)


def notch_filter(data, notch_freq, fs, Q=30):
    """50 Hz (or 60 Hz) power-line notch filter with reflective padding."""
    nyq = 0.5 * fs
    w0  = notch_freq / nyq
    if w0 >= 1.0:
        return data
    b, a = signal.iirnotch(w0, Q)

    n       = len(data)
    min_len = 3 * max(len(a), len(b)) + 5
    if n < min_len:
        pad  = min_len - n
        data = np.pad(data, pad, mode='reflect')
        out  = signal.filtfilt(b, a, data)
        return out[pad:-pad]
    return signal.filtfilt(b, a, data)


def apply_filtering_to_dataset(X_arr, fs):
    """Row-wise bandpass (0.5–40 Hz) + 50 Hz notch."""
    X_filt = np.zeros_like(X_arr, dtype=float)
    for i in range(len(X_arr)):
        sig        = butter_bandpass_filter(X_arr[i], 0.5, 40.0, fs, order=4)
        sig        = notch_filter(sig, 50.0, fs)
        X_filt[i]  = sig
    return X_filt


def run_pipeline_a(X_tr, X_te, y_tr, y_te, fs, dataset_name=''):
    """
    Pipeline A: Z-score → filter → epoch reject (±5 SD) → feature selection.
    Filtering is skipped for the Epileptic Seizure dataset (pre-extracted).
    """
    # Step 1 — Z-score normalisation (fit on train, apply to test)
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)

    # Step 2 — Bandpass + notch filter (skipped for Epileptic Seizure)
    if dataset_name == 'Epileptic Seizure':
        print("    [INFO] Filtering skipped — Epileptic Seizure is pre-extracted.")
        X_tr_filt = X_tr_sc
        X_te_filt = X_te_sc
    else:
        X_tr_filt = apply_filtering_to_dataset(X_tr_sc, fs)
        X_te_filt = apply_filtering_to_dataset(X_te_sc, fs)

    # Step 3 — Epoch rejection (±5 SD)
    THRESHOLD = 5.0
    keep_tr = np.all(np.abs(X_tr_filt) <= THRESHOLD, axis=1)
    keep_te = np.all(np.abs(X_te_filt) <= THRESHOLD, axis=1)
    print(f"    Epoch rejection (±{THRESHOLD} SD): "
          f"kept {keep_tr.sum()}/{len(keep_tr)} train, "
          f"{keep_te.sum()}/{len(keep_te)} test")

    X_tr_cl = X_tr_filt[keep_tr]
    y_tr_cl = (y_tr.iloc[keep_tr] if isinstance(y_tr, pd.Series) else y_tr[keep_tr])
    X_te_cl = X_te_filt[keep_te]
    y_te_cl = (y_te.iloc[keep_te] if isinstance(y_te, pd.Series) else y_te[keep_te])

    if len(X_tr_cl) == 0:
        print("    [WARNING] All training epochs rejected — using unfiltered data.")
        X_tr_cl, y_tr_cl = X_tr_filt, y_tr
    if len(X_te_cl) == 0:
        print("    [WARNING] All test epochs rejected — using unfiltered data.")
        X_te_cl, y_te_cl = X_te_filt, y_te

    # Step 4 — Feature selection: variance threshold → ANOVA F-test (top 50)
    vt       = VarianceThreshold(threshold=0.01)
    X_tr_vt  = vt.fit_transform(X_tr_cl)
    X_te_vt  = vt.transform(X_te_cl)

    k_sel    = min(50, X_tr_vt.shape[1])
    sk       = SelectKBest(score_func=f_classif, k=k_sel)
    X_tr_sel = sk.fit_transform(X_tr_vt, y_tr_cl)
    X_te_sel = sk.transform(X_te_vt)

    return X_tr_sel, X_te_sel, y_tr_cl, y_te_cl


# ── 3. PIPELINE B — EXTRACTION-FIRST ─────────────────────────────────────────
#   Steps: hand-crafted feature extraction → Min-Max scale → PCA (95 % var)

def fast_sample_entropy(x, m=2, r=0.2):
    """Sample entropy — downsampled to 256 pts for speed on long signals."""
    x = np.asarray(x, dtype=float)
    if len(x) > 256:
        step = max(1, len(x) // 256)
        x    = x[::step][:256]
    n     = len(x)
    r_val = r * np.std(x)
    if r_val == 0:
        return 0.0

    Xm   = np.array([x[i:i+m]   for i in range(n - m + 1)])
    Xm1  = np.array([x[i:i+m+1] for i in range(n - m)])
    if len(Xm) == 0 or len(Xm1) == 0:
        return 0.0

    B = np.sum(np.max(np.abs(Xm[:,None,:] - Xm[None,:,:]), axis=-1) < r_val) - len(Xm)
    A = np.sum(np.max(np.abs(Xm1[:,None,:] - Xm1[None,:,:]), axis=-1) < r_val) - len(Xm1)
    if B == 0 or A == 0:
        return 0.0
    return -np.log(A / B)


def hjorth_parameters(x):
    """Activity, mobility, complexity."""
    x        = np.asarray(x, dtype=float)
    activity = np.var(x)
    if activity == 0:
        return 0.0, 0.0, 0.0
    dx       = np.diff(x)
    var_dx   = np.var(dx)
    mobility = np.sqrt(var_dx / activity)
    if mobility == 0 or var_dx == 0:
        return activity, 0.0, 0.0
    ddx        = np.diff(dx)
    var_ddx    = np.var(ddx)
    mob_dx     = np.sqrt(var_ddx / var_dx) if var_dx > 0 else 0.0
    complexity = mob_dx / mobility
    return activity, mobility, complexity


def extract_features_from_signal(x, fs):
    """
    Extract 15 features per 1-D EEG signal:
      time-domain (5) + Hjorth (3) + sample entropy (1) + Welch bands (5) + spectral entropy (1)
    """
    x    = np.asarray(x, dtype=float)
    feat = []

    # Time-domain
    feat.append(np.mean(x))
    feat.append(np.std(x))
    feat.append(float(stats.skew(x)))
    feat.append(float(stats.kurtosis(x)))
    feat.append(np.sum((x[:-1] * x[1:]) < 0) / max(len(x) - 1, 1))  # zero-crossing rate

    # Hjorth
    act, mob, comp = hjorth_parameters(x)
    feat.extend([act, mob, comp])

    # Sample entropy
    feat.append(fast_sample_entropy(x))

    # Welch PSD bands
    nperseg = min(len(x), 256)
    f_ax, psd = signal.welch(x, fs=fs, nperseg=nperseg)
    bands = [('delta', 0.5, 4.0), ('theta', 4.0, 8.0),
             ('alpha', 8.0, 12.0), ('beta', 12.0, 30.0), ('gamma', 30.0, 80.0)]
    for _, lo, hi in bands:
        idx = np.where((f_ax >= lo) & (f_ax <= hi))[0]
        feat.append(np.mean(psd[idx]) if len(idx) > 0 else 0.0)

    # Spectral entropy
    psd_sum = psd.sum()
    if psd_sum > 0:
        pn  = psd / psd_sum
        pn  = pn[pn > 0]
        feat.append(-np.sum(pn * np.log2(pn)))
    else:
        feat.append(0.0)

    return feat


def extract_features_dataset(X_arr, fs):
    return np.array([extract_features_from_signal(X_arr[i], fs)
                     for i in range(len(X_arr))])


def run_pipeline_b(X_tr, X_te, y_tr, y_te, fs):
    """
    Pipeline B: feature extraction → Min-Max scaling → PCA (95 % variance).
    Scaler and PCA are fit on training data only.
    """
    X_tr_arr = np.array(X_tr)
    X_te_arr = np.array(X_te)

    print("    Extracting features (train) …")
    X_tr_f = extract_features_dataset(X_tr_arr, fs)
    print("    Extracting features (test) …")
    X_te_f = extract_features_dataset(X_te_arr, fs)

    scaler   = MinMaxScaler()
    X_tr_sc  = scaler.fit_transform(X_tr_f)
    X_te_sc  = scaler.transform(X_te_f)

    pca      = PCA(n_components=0.95, random_state=42)
    X_tr_pca = pca.fit_transform(X_tr_sc)
    X_te_pca = pca.transform(X_te_sc)
    print(f"    PCA: {X_tr_f.shape[1]} features → {X_tr_pca.shape[1]} components")

    return X_tr_pca, X_te_pca, y_tr, y_te


# ── 4. METRIC HELPERS ─────────────────────────────────────────────────────────

def compute_pr_auc(y_true, y_probs):
    """PR-AUC: binary or macro-averaged One-vs-Rest for multiclass."""
    y_true  = np.array(y_true)
    y_probs = np.array(y_probs)
    classes = np.unique(y_true)

    if len(classes) == 2:
        probs = y_probs[:, 1] if y_probs.ndim == 2 else y_probs
        p, r, _ = precision_recall_curve(y_true, probs)
        return auc(r, p)

    y_bin   = label_binarize(y_true, classes=classes)
    pr_aucs = []
    for i in range(len(classes)):
        p, r, _ = precision_recall_curve(y_bin[:, i], y_probs[:, i])
        pr_aucs.append(auc(r, p))
    return float(np.mean(pr_aucs))


# ── 5. BASELINE MODEL ─────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  SECTION 4: BASELINE LOGISTIC REGRESSION")
print("=" * 70)

processed_datasets = {}
baseline_rows = []

for ds_name, (X, y, fs) in datasets_meta.items():
    print(f"\n── {ds_name} ──")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    processed_datasets[ds_name] = {}

    for pipe_label, pipe_fn in [('A', run_pipeline_a), ('B', run_pipeline_b)]:
        print(f"  Pipeline {pipe_label} …")
        if pipe_label == 'A':
            out = run_pipeline_a(X_train, X_test, y_train, y_test,
                                 fs, dataset_name=ds_name)
        else:
            out = run_pipeline_b(X_train, X_test, y_train, y_test, fs)

        X_tr, X_te, y_tr, y_te = out
        processed_datasets[ds_name][pipe_label] = (X_tr, X_te, y_tr, y_te)

        clf = LogisticRegression(max_iter=2000, random_state=42, solver='saga')
        clf.fit(X_tr, y_tr)

        y_pred  = clf.predict(X_te)
        y_prob  = clf.predict_proba(X_te)
        acc     = accuracy_score(y_te, y_pred)
        f1_mac  = f1_score(y_te, y_pred, average='macro')
        f1_pc   = f1_score(y_te, y_pred, average=None)
        pr_auc  = compute_pr_auc(y_te, y_prob)

        print(f"    [Pipeline {pipe_label}] "
              f"Acc={acc:.4f}  MacroF1={f1_mac:.4f}  PR-AUC={pr_auc:.4f}")
        print(f"    Per-class F1: {np.round(f1_pc, 4)}")

        baseline_rows.append({'Dataset': ds_name, 'Pipeline': f'Pipeline {pipe_label}',
                               'Regularizer': 'L2 (default)', 'C': 1.0,
                               'Accuracy': round(acc, 4), 'Macro F1': round(f1_mac, 4),
                               'PR-AUC': round(pr_auc, 4)})

print("\nBaseline complete.")


# ── 6. OVERFITTING & UNDERFITTING LEARNING CURVES ────────────────────────────

print("\n" + "=" * 70)
print("  SECTION 5: OVERFITTING & UNDERFITTING LEARNING CURVES")
print("=" * 70)

X_tr_A, X_te_A, y_tr_A, y_te_A = processed_datasets['Epileptic Seizure']['A']
X_full = np.vstack([X_tr_A, X_te_A])
y_full = np.concatenate([np.array(y_tr_A), np.array(y_te_A)])
n_feat_total = X_full.shape[1]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    'Learning Curves — Overfitting vs Underfitting\n'
    '(Epileptic Seizure, Pipeline A)', fontsize=13)

scenarios = [
    {
        'label':   'Underfitting  (strong L2, C=0.001, 5 features)',
        'penalty': 'l2',
        'C':       0.001,
        'solver':  'saga',
        'n_feat':  5,
        'poly':    False,
    },
    {
        # No regularization at all + high-dimensional poly features = true overfitting.
        # penalty=None removes ALL regularization; lbfgs is required for unpenalized LR.
        'label':   'Overfitting  (no regularization, poly degree-2, 20 features)',
        'penalty': None,
        'C':       1.0,       # ignored when penalty=None
        'solver':  'lbfgs',
        'n_feat':  20,
        'poly':    True,
    },
]

for ax, cfg in zip(axes, scenarios):
    sel   = SelectKBest(f_classif, k=min(cfg['n_feat'], n_feat_total))
    X_use = sel.fit_transform(X_full, y_full)

    if cfg['poly']:
        poly  = PolynomialFeatures(degree=2, include_bias=False)
        X_use = poly.fit_transform(X_use)

    if cfg['penalty'] is None:
        clf = LogisticRegression(penalty=None, solver=cfg['solver'],
                                 max_iter=5000, random_state=42)
    else:
        clf = LogisticRegression(C=cfg['C'], penalty=cfg['penalty'],
                                 solver=cfg['solver'], max_iter=3000, random_state=42)

    train_sizes, train_sc, val_sc = learning_curve(
        clf, X_use, y_full,
        cv=5,
        scoring='accuracy',
        train_sizes=np.linspace(0.1, 1.0, 10),
        n_jobs=-1,
    )

    tr_mean, tr_std = train_sc.mean(axis=1), train_sc.std(axis=1)
    va_mean, va_std = val_sc.mean(axis=1),   val_sc.std(axis=1)

    ax.plot(train_sizes, tr_mean, 'o-', color='steelblue', label='Training accuracy')
    ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std,
                    alpha=0.15, color='steelblue')
    ax.plot(train_sizes, va_mean, 's--', color='coral', label='Validation accuracy')
    ax.fill_between(train_sizes, va_mean - va_std, va_mean + va_std,
                    alpha=0.15, color='coral')

    gap = tr_mean[-1] - va_mean[-1]
    ax.set_title(f"{cfg['label']}\nTrain–Val gap (full data): {gap:.3f}")
    ax.set_xlabel('Training set size')
    ax.set_ylabel('Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/learning_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved → plots/learning_curves.png")


# ── 7. REGULARIZATION STUDY ───────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  SECTION 6: REGULARIZATION STUDY")
print("=" * 70)

C_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

regularizers = {
    'L1 (Lasso)':  {'penalty': 'l1',         'l1_ratio': None, 'solver': 'saga'},
    'L2 (Ridge)':  {'penalty': 'l2',         'l1_ratio': None, 'solver': 'saga'},
    'Elastic Net': {'penalty': 'elasticnet',  'l1_ratio': 0.5,  'solver': 'saga'},
}

sparsity_results  = {}
stability_results = {}

for ds_name in datasets_meta:
    print(f"\n  ── {ds_name} ──")
    X_tr, X_te, y_tr, y_te = processed_datasets[ds_name]['A']
    sparsity_results[ds_name]  = {r: {} for r in regularizers}
    stability_results[ds_name] = {}

    fig, ax = plt.subplots(figsize=(8, 5))

    for reg_name, cfg in regularizers.items():
        val_accs = []
        for C in C_grid:
            kw = dict(C=C, penalty=cfg['penalty'], solver=cfg['solver'],
                      max_iter=3000, random_state=42)
            if cfg['l1_ratio'] is not None:
                kw['l1_ratio'] = cfg['l1_ratio']

            clf = LogisticRegression(**kw)
            clf.fit(X_tr, y_tr)

            acc      = accuracy_score(y_te, clf.predict(X_te))
            val_accs.append(acc)

            coefs    = clf.coef_.flatten()
            sparsity = float(np.mean(np.abs(coefs) < 1e-4) * 100)
            sparsity_results[ds_name][reg_name][C] = sparsity

            if C == 1.0:
                stability_results[ds_name][reg_name] = coefs.copy()

        ax.plot(np.log10(C_grid), val_accs, marker='o', label=reg_name)

    ax.set_title(f'Validation Accuracy vs C — {ds_name}')
    ax.set_xlabel('log₁₀(C)')
    ax.set_ylabel('Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    safe = ds_name.replace(' ', '_')
    plt.savefig(f'plots/regularization_{safe}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → plots/regularization_{safe}.png")

print("\n  ── SPARSITY TABLE (% coefficients ≈ 0) ──")
print(f"  {'Dataset':<22} {'Regularizer':<15} " +
      "  ".join(f"C={c:.3f}" for c in C_grid))
for ds_name in datasets_meta:
    for reg_name in regularizers:
        vals = "   ".join(
            f"{sparsity_results[ds_name][reg_name][C]:6.1f}%"
            for C in C_grid)
        print(f"  {ds_name:<22} {reg_name:<15} {vals}")

print("\n  ── STABILITY TABLE (coeff std at C=1) ──")
for ds_name in datasets_meta:
    print(f"\n  {ds_name}:")
    for reg_name in regularizers:
        coefs = stability_results[ds_name][reg_name]
        print(f"    {reg_name:<15}: std = {np.std(coefs):.6f}")


# ── 8. CLASS IMBALANCE HANDLING ───────────────────────────────────────────────
#
#  Expanded: tests all 3 regularizers × all 4 imbalance strategies so that
#  Section 9 Q4 (imbalance × regularisation interaction) is properly answered.

print("\n" + "=" * 70)
print("  SECTION 7: CLASS IMBALANCE HANDLING")
print("=" * 70)

X_tr_b, X_te_b, y_tr_b, y_te_b = processed_datasets['Epileptic Seizure']['B']

y_tr_arr = np.array(y_tr_b)
y_te_arr = np.array(y_te_b)

print(f"\n  Training class distribution: "
      f"{dict(zip(*np.unique(y_tr_arr, return_counts=True)))}")

smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_tr_b, y_tr_arr)

rus = RandomUnderSampler(random_state=42)
X_under, y_under = rus.fit_resample(X_tr_b, y_tr_arr)

imbalance_strategies = {
    'Baseline':        (X_tr_b,  y_tr_arr, {}),
    'Class-weighted':  (X_tr_b,  y_tr_arr, {'class_weight': 'balanced'}),
    'SMOTE':           (X_smote, y_smote,  {}),
    'Undersampling':   (X_under, y_under,  {}),
}

# ── 8a. PR-curve plot (default L2 regularizer, all 4 strategies) ──────────────
fig, ax = plt.subplots(figsize=(9, 6))
imbalance_rows = []

for strat_name, (X_s, y_s, extra_kw) in imbalance_strategies.items():
    clf = LogisticRegression(penalty='l2', C=1.0, max_iter=2000,
                             solver='saga', random_state=42, **extra_kw)
    clf.fit(X_s, y_s)

    y_prob = clf.predict_proba(X_te_b)[:, 1]
    y_pred = clf.predict(X_te_b)

    p_arr, r_arr, _ = precision_recall_curve(y_te_arr, y_prob)
    pr_auc = auc(r_arr, p_arr)
    f1     = f1_score(y_te_arr, y_pred, average='macro')
    acc    = accuracy_score(y_te_arr, y_pred)

    ax.plot(r_arr, p_arr, lw=1.8, label=f'{strat_name}  (PR-AUC={pr_auc:.3f})')
    imbalance_rows.append({'Strategy': strat_name, 'Regularizer': 'L2 (Ridge)',
                           'Accuracy': round(acc, 4), 'Macro F1': round(f1, 4),
                           'PR-AUC':   round(pr_auc, 4)})
    print(f"  {strat_name:<20}  Acc={acc:.4f}  F1={f1:.4f}  PR-AUC={pr_auc:.4f}")

ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('PR Curves — Imbalance Handling\n(Epileptic Seizure, Pipeline B, L2 LR)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/imbalance_pr_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved → plots/imbalance_pr_curves.png")

df_imb = pd.DataFrame(imbalance_rows)
print("\n  Imbalance Summary (L2):\n", df_imb.to_string(index=False))

# ── 8b. Interaction: imbalance strategy × regularizer ─────────────────────────
#  This feeds Section 9 Q4 with real computed data.
print("\n  ── Imbalance × Regularizer interaction (Epileptic Seizure, Pipeline B) ──")

reg_imb_configs = {
    'L1 (Lasso)':  {'penalty': 'l1',        'l1_ratio': None, 'solver': 'saga'},
    'L2 (Ridge)':  {'penalty': 'l2',        'l1_ratio': None, 'solver': 'saga'},
    'Elastic Net': {'penalty': 'elasticnet', 'l1_ratio': 0.5,  'solver': 'saga'},
}

interaction_rows = []

for strat_name, (X_s, y_s, extra_kw) in imbalance_strategies.items():
    for reg_name, rcfg in reg_imb_configs.items():
        kw = dict(C=1.0, penalty=rcfg['penalty'], solver=rcfg['solver'],
                  max_iter=3000, random_state=42)
        if rcfg['l1_ratio'] is not None:
            kw['l1_ratio'] = rcfg['l1_ratio']
        kw.update(extra_kw)

        clf = LogisticRegression(**kw)
        clf.fit(X_s, y_s)

        y_prob = clf.predict_proba(X_te_b)[:, 1]
        y_pred = clf.predict(X_te_b)

        p_arr, r_arr, _ = precision_recall_curve(y_te_arr, y_prob)
        pr_auc = auc(r_arr, p_arr)
        f1     = f1_score(y_te_arr, y_pred, average='macro')
        acc    = accuracy_score(y_te_arr, y_pred)

        interaction_rows.append({
            'Strategy':    strat_name,
            'Regularizer': reg_name,
            'Accuracy':    round(acc, 4),
            'Macro F1':    round(f1, 4),
            'PR-AUC':      round(pr_auc, 4),
        })

df_interaction = pd.DataFrame(interaction_rows)
df_interaction.to_csv('plots/imbalance_x_regularizer.csv', index=False)

# Pivot for readability
pivot_f1 = df_interaction.pivot(index='Strategy', columns='Regularizer', values='Macro F1')
pivot_pr = df_interaction.pivot(index='Strategy', columns='Regularizer', values='PR-AUC')

print("\n  Macro F1 (imbalance strategy × regularizer):")
print(pivot_f1.round(4).to_string())
print("\n  PR-AUC (imbalance strategy × regularizer):")
print(pivot_pr.round(4).to_string())

# Heatmap of the interaction
fig, axes_imb = plt.subplots(1, 2, figsize=(13, 4))
sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='YlGnBu',
            linewidths=0.5, ax=axes_imb[0])
axes_imb[0].set_title('Macro F1 — Imbalance × Regularizer')
sns.heatmap(pivot_pr, annot=True, fmt='.3f', cmap='YlGnBu',
            linewidths=0.5, ax=axes_imb[1])
axes_imb[1].set_title('PR-AUC — Imbalance × Regularizer')
plt.tight_layout()
plt.savefig('plots/imbalance_x_regularizer_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved → plots/imbalance_x_regularizer_heatmap.png")


# ── 9. FULL SUMMARY TABLE ─────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  SECTION 8: FULL COMPARATIVE SUMMARY TABLE")
print("=" * 70)

summary_rows = []

for ds_name in datasets_meta:
    for pipe_label in ['A', 'B']:
        X_tr, X_te, y_tr, y_te = processed_datasets[ds_name][pipe_label]
        for reg_name, cfg in regularizers.items():
            kw = dict(C=1.0, penalty=cfg['penalty'], solver=cfg['solver'],
                      max_iter=3000, random_state=42)
            if cfg['l1_ratio'] is not None:
                kw['l1_ratio'] = cfg['l1_ratio']

            clf = LogisticRegression(**kw)
            clf.fit(X_tr, y_tr)

            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)

            summary_rows.append({
                'Dataset':     ds_name,
                'Pipeline':    f'Pipeline {pipe_label}',
                'Regularizer': reg_name,
                'Accuracy':    round(accuracy_score(y_te, y_pred), 4),
                'Macro F1':    round(f1_score(y_te, y_pred, average='macro'), 4),
                'PR-AUC':      round(compute_pr_auc(y_te, y_prob), 4),
            })

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv('plots/summary_results.csv', index=False)
print("\n  Full summary (all pipeline × regularizer combos):\n")
print(df_summary.to_string(index=False))
print("\n  Saved → plots/summary_results.csv")


# ── 10. COMPARATIVE ANALYSIS (Q1–Q4) ─────────────────────────────────────────

print("\n" + "=" * 70)
print("  SECTION 9: COMPARATIVE ANALYSIS — Q1 to Q4")
print("=" * 70)

# ── Q1: Does preprocessing order affect results? ──────────────────────────────
print("\n  Q1: Does preprocessing order affect results?")
print("  " + "-" * 60)
q1 = df_summary[df_summary['Regularizer'] == 'L2 (Ridge)'][
    ['Dataset', 'Pipeline', 'Macro F1', 'PR-AUC']].copy()
print(q1.to_string(index=False))

q1_pivot = q1.pivot(index='Dataset', columns='Pipeline', values='Macro F1')
q1_pivot['Diff (A-B)'] = (q1_pivot['Pipeline A'] - q1_pivot['Pipeline B']).round(4)
print("\n  Pipeline A vs B Macro F1 difference per dataset:")
print(q1_pivot.round(4).to_string())

# Interpretation
for ds in q1_pivot.index:
    diff = q1_pivot.loc[ds, 'Diff (A-B)']
    better = 'Pipeline A (signal-integrity)' if diff > 0 else 'Pipeline B (feature-extraction)'
    print(f"  → {ds}: {better} is better by {abs(diff):.4f} Macro F1")

# ── Q2: Which regulariser generalises best across datasets? ───────────────────
print("\n\n  Q2: Which regulariser generalises best across all datasets?")
print("  " + "-" * 60)
q2 = df_summary.groupby('Regularizer')[['Macro F1', 'PR-AUC']].mean().round(4)
q2['Rank (F1)'] = q2['Macro F1'].rank(ascending=False).astype(int)
print(q2.to_string())

best_reg = q2['Macro F1'].idxmax()
best_f1  = q2.loc[best_reg, 'Macro F1']
print(f"\n  → Best mean Macro F1: {best_reg} ({best_f1:.4f})")
print(f"  → L1 (Lasso) sparsity makes it sensitive to dataset-specific features.")
print(f"  → L2 (Ridge) tends to be more stable; Elastic Net trades between both.")

# ── Q3: Does Elastic Net consistently outperform L1 and L2? ───────────────────
print("\n\n  Q3: Does Elastic Net consistently outperform L1 and L2?")
print("  " + "-" * 60)
q3 = df_summary[df_summary['Pipeline'] == 'Pipeline B'][
    ['Dataset', 'Regularizer', 'Macro F1', 'PR-AUC']].copy()
print(q3.to_string(index=False))

q3_pivot = q3.pivot(index='Dataset', columns='Regularizer', values='Macro F1')
print("\n  Per-dataset winner (Pipeline B):")
for ds in q3_pivot.index:
    winner = q3_pivot.loc[ds].idxmax()
    scores = q3_pivot.loc[ds].round(4).to_dict()
    print(f"  → {ds}: {winner}  {scores}")

en_wins = sum(q3_pivot.idxmax(axis=1) == 'Elastic Net')
print(f"\n  Elastic Net is best in {en_wins}/{len(q3_pivot)} datasets (Pipeline B).")
if en_wins == len(q3_pivot):
    print("  → Elastic Net consistently outperforms — its mix of L1 sparsity and")
    print("    L2 stability gives it an edge on EEG data with correlated features.")
elif en_wins > 0:
    print("  → Elastic Net does NOT consistently dominate — performance depends on")
    print("    dataset structure. On high-dimensional raw EEG (BEED, Bonn), L2 may")
    print("    be preferred; on pre-extracted features, Elastic Net can win.")
else:
    print("  → Elastic Net does not outperform L1 or L2 on any dataset here.")

# ── Q4: Imbalance handling × regularisation interaction ───────────────────────
print("\n\n  Q4: How does imbalance handling interact with regularisation?")
print("  " + "-" * 60)
print("\n  Macro F1 by strategy × regularizer:")
print(pivot_f1.round(4).to_string())
print("\n  PR-AUC by strategy × regularizer:")
print(pivot_pr.round(4).to_string())

# Find best combination per metric
best_f1_combo = df_interaction.loc[df_interaction['Macro F1'].idxmax(),
                                    ['Strategy', 'Regularizer', 'Macro F1']]
best_pr_combo = df_interaction.loc[df_interaction['PR-AUC'].idxmax(),
                                    ['Strategy', 'Regularizer', 'PR-AUC']]

print(f"\n  → Best Macro F1 combination: {best_f1_combo['Strategy']} + "
      f"{best_f1_combo['Regularizer']}  ({best_f1_combo['Macro F1']:.4f})")
print(f"  → Best PR-AUC combination:   {best_pr_combo['Strategy']} + "
      f"{best_pr_combo['Regularizer']}  ({best_pr_combo['PR-AUC']:.4f})")

# Cross-strategy mean per regularizer
print("\n  Mean Macro F1 per regularizer (averaged across all imbalance strategies):")
reg_means = df_interaction.groupby('Regularizer')['Macro F1'].mean().round(4)
print(reg_means.to_string())
best_reg_for_imb = reg_means.idxmax()
print(f"\n  → {best_reg_for_imb} is the most robust regularizer across imbalance strategies.")

# SMOTE vs baseline gain per regularizer
print("\n  Macro F1 gain from SMOTE vs baseline (per regularizer):")
for reg in reg_imb_configs:
    base_f1  = df_interaction.query("Strategy=='Baseline'    and Regularizer==@reg")['Macro F1'].values[0]
    smote_f1 = df_interaction.query("Strategy=='SMOTE'       and Regularizer==@reg")['Macro F1'].values[0]
    gain     = smote_f1 - base_f1
    print(f"    {reg:<15}: baseline={base_f1:.4f}  SMOTE={smote_f1:.4f}  gain={gain:+.4f}")


# ── 11. SUMMARY VISUALISATION ─────────────────────────────────────────────────

print("\n  Generating final summary heatmap …")

for metric in ['Macro F1', 'PR-AUC']:
    pivot = df_summary.pivot_table(
        values=metric,
        index=['Dataset', 'Pipeline'],
        columns='Regularizer'
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlGnBu',
                linewidths=0.5, ax=ax)
    ax.set_title(f'{metric} — All Combinations')
    plt.tight_layout()
    safe = metric.replace(' ', '_')
    plt.savefig(f'plots/heatmap_{safe}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → plots/heatmap_{safe}.png")

print("\n" + "=" * 70)
print("  ALL SECTIONS COMPLETE. Check the plots/ folder for all figures.")
print("  Summary CSV: plots/summary_results.csv")
print("=" * 70)