"""
VMD + ENTROPY FAULT STUDY (MaFaulDa)
====================================
Two FYP titles in one study:
  PART A - "Fault feature extraction using entropy measures"
           Seven entropies on the raw vibration; which entropy separates the bearing conditions best?
  PART B - "Fault feature extraction using VMD"
           VMD first, then each entropy on every VMD mode; which VMD setting + entropy combination
           identifies the fault type (normal / cage / outer race / ball) most accurately?

FLOW
  STEP 1   load 4 classes x 3 speeds, UH radial accelerometer, 50 kHz -> 10 kHz, cut into 0.2 s segments
  STEP 2A  7 entropies of every raw segment
  STEP 3A  rank the entropies: Fisher score, accuracy alone (k-NN + SVM), accuracy across speeds, time
  STEP 4A  box plots, ranking table, confusion matrix of the best entropy
  STEP 2B  centre-frequency check of K (K = 2..10), then VMD of every segment for each K and alpha
  STEP 3B  feature vector of a combination = one entropy of every VMD mode (K values)
  STEP 4B  accuracy of every "VMD(K, alpha) + entropy" combination -> the most accurate one wins
  STEP 5B  confusion matrix of the winner (is a ball fault called "ball fault"?)
  STEP 6B  envelope spectrum of the winner's most useful mode with FTF, BSF, BPFO and BPFI marked
  STEP 5   comparison: entropy alone (Part A) vs VMD + entropy (Part B)

HOW ACCURACY IS TESTED (both parts)
  time split          : first 3 s of every file train, last 2 s test (same speeds, unseen data)
  leave-one-speed-out : train on 2 speeds, test on the 3rd, repeated 3 times (unseen speed, hardest)
  classifiers         : k-nearest neighbour (k = 5) and SVM (RBF kernel), features standardised

REFERENCES (check each in Google Scholar before citing)
  VMD ............ Dragomiretskiy & Zosso (2014) IEEE Trans. Signal Process. 62(3) 531-544
  VMD K choice ... Wang, Markert, Xiang & Zheng (2015) Mech. Syst. Signal Process. 60-61 243-251
  VMD + entropy .. Li, Li, Chen & Yu (2017) Entropy 19(7) 342
  entropy/machine  Yan, Liu & Gao (2012) Mech. Syst. Signal Process. 29 474-484
  ApEn Pincus (1991) PNAS 88(6) 2297-2301 | SampEn Richman & Moorman (2000) Am J Physiol 278 H2039-H2049
  FuzzyEn Chen, Wang, Xie & Yu (2007) IEEE TNSRE 15(2) 266-272 | PermEn Bandt & Pompe (2002) PRL 88 174102
  DispEn Rostaghi & Azami (2016) IEEE SPL 23(5) 610-614 | ShanEn Shannon (1948) Bell Syst Tech J 27 379-423
  SpecEn Inouye et al. (1991) Electroencephalogr Clin Neurophysiol 79(3) 204-210
  Fisher score, k-NN  Duda, Hart & Stork (2001) Pattern Classification, 2nd ed., Wiley
  SVM  Cortes & Vapnik (1995) Machine Learning 20 273-297
  Envelope analysis  Randall & Antoni (2011) Mech. Syst. Signal Process. 25 485-520
  Data  MaFaulDa, SMT/UFRJ  https://www02.smt.ufrj.br/~offshore/mfs/page_01.html

USAGE (from the FYP2 folder; needs numpy, scipy, pandas, matplotlib, scikit-learn)
  python vmd_entropy_fault_study.py --root test                  (both parts)
  python vmd_entropy_fault_study.py --root test --part entropy   (Part A only, a few minutes)
  python vmd_entropy_fault_study.py --root test --part vmd       (Part B only, longer; results are cached)
Options: --weight 0g|6g|20g|35g  --sensor UH_radial  --speeds 13 25 51  --k 4 6 8  --alpha 1000 2000 5000
Outputs go to the folder study_results/.
"""
import argparse
import math
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import decimate, find_peaks, hilbert
from scipy.signal.windows import hann
from scipy.spatial import cKDTree
from scipy.stats import kurtosis, norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")

# ============================== settings ==============================
FS_RAW = 50000                     # MaFaulDa sampling rate
FS = 10000                         # after decimation (keeps 0-5 kHz; accelerometers rated to 10 kHz)
SEG_S = 0.2                        # segment length -> 2000 samples, 25 segments per 5 s file
TRAIN_S = 3.0                      # time split: first 3 s train, last 2 s test
SENSORS = {"UH_axial": 2, "UH_radial": 3, "UH_tangential": 4, "OH_axial": 5, "OH_radial": 6, "OH_tangential": 7}
CLASSES = ["normal", "cage_fault", "outer_race", "ball_fault"]
LABEL = {"normal": "Normal", "cage_fault": "Cage", "outer_race": "Outer race", "ball_fault": "Ball"}
COLOR = {"normal": "tab:green", "cage_fault": "tab:red", "outer_race": "tab:orange", "ball_fault": "tab:purple"}
FACTORS = {"FTF": 0.3750, "BSF": 1.8710, "BPFO": 2.9980, "BPFI": 5.0020}   # x shaft speed, MaFaulDa bearing
LINE_COL = {"FTF": "#2e7d32", "BSF": "#8e44ad", "BPFO": "#1f6fb5", "BPFI": "#d62728"}

ENT_KEYS = ["SampEn", "ApEn", "FuzzyEn", "PermEn", "DispEn", "SpecEn", "ShanEn"]
EN_M, EN_R, FUZZY_N, FUZZY_ROWS = 2, 0.2, 2, 1500
PERM_ORDER, DISP_M, DISP_C, SHANNON_BINS = 5, 2, 6, 32
KNN_K = 5
OUT = "study_results"


# ============================== signal tools ==============================
def welch_amplitude_spectrum(x, fs, n_seg=6):
    """Hann-windowed, 50 %-overlap, averaged single-sided amplitude spectrum."""
    x = np.asarray(x, float)
    n = len(x)
    seg = min(max(int(np.floor(2 * n / (n_seg + 1))), 16), n)
    step = max(seg // 2, 1)
    win = hann(seg)
    half = seg // 2 + 1
    acc, cnt = np.zeros(half), 0
    for s in range(0, n - seg + 1, step):
        p = np.abs(np.fft.fft((x[s:s + seg] - x[s:s + seg].mean()) * win) / seg)[:half] / win.mean()
        p[1:-1] *= 2
        acc += p
        cnt += 1
    return fs * np.arange(half) / seg, acc / cnt


def vmd_decompose(x, K, alpha=2000.0, tau=0.0, tol=1e-7, max_iter=500):
    """Variational Mode Decomposition (Dragomiretskiy & Zosso, 2014), ADMM solution.
    Returns modes [K x N] (low to high centre frequency) and centre frequencies in cycles/sample."""
    x = np.asarray(x, float)
    x = x[: len(x) // 2 * 2] - np.mean(x[: len(x) // 2 * 2])
    T0 = len(x)
    half = T0 // 2
    f = np.concatenate([x[:half][::-1], x, x[-half:][::-1]])          # mirror extension
    L = len(f)
    nb = L // 2
    w = np.arange(nb) / L
    F = np.fft.fft(f)[:nb]
    mag = np.convolve(np.abs(F), np.ones(21) / 21.0, mode="same")      # start at the strongest spectral peaks
    pk, _ = find_peaks(mag, distance=max(nb // (8 * K), 1))
    om = np.sort(w[pk[np.argsort(mag[pk])[::-1]][:K]])
    if len(om) < K:
        om = np.sort(np.concatenate([om, (0.5 / K) * np.arange(K - len(om)) + 0.5 / (2 * K)]))
    om = om.astype(float)
    u = np.zeros((K, nb), complex)
    lam = np.zeros(nb, complex)
    total = np.zeros(nb, complex)
    for _ in range(max_iter):
        diff = 0.0
        for k in range(K):
            new = (F - (total - u[k]) - lam / 2) / (1.0 + alpha * (w - om[k]) ** 2)   # Wiener filter around om[k]
            diff += np.sum(np.abs(new - u[k]) ** 2) / L
            total += new - u[k]
            u[k] = new
            p = np.abs(new) ** 2
            if p.sum() > 0:
                om[k] = np.dot(w, p) / p.sum()                                         # centre of mass
        if tau:
            lam = lam + tau * (total - F)
        if diff < tol:
            break
    order = np.argsort(om)
    om, u = om[order], u[order]
    modes = np.zeros((K, T0))
    for k in range(K):
        full = np.zeros(L, complex)
        full[:nb] = u[k]
        full[L - nb + 1:] = np.conj(u[k][1:])[::-1]
        modes[k] = np.real(np.fft.ifft(full))[half:half + T0]
    return modes, om


def line_snr_db(f, a, f0, tol=0.6, guard=1.5, bw=15.0):
    """Peak near f0 in dB above the median of the surrounding spectrum (+/- bw Hz without +/- guard Hz)."""
    df = f[1] - f[0]
    tol, guard = max(tol, df), max(guard, 2 * df)
    w = (f > f0 - tol) & (f < f0 + tol)
    if not w.any():
        return 0.0
    nb = (f > f0 - bw) & (f < f0 + bw) & ~((f > f0 - guard) & (f < f0 + guard))
    noise = np.median(a[nb]) + 1e-15 if nb.any() else np.median(a) + 1e-15
    return float(20 * np.log10(max(a[w].max(), 1e-15) / noise))


# ============================== the seven entropies ==============================
def _std(x):
    return np.std(x, ddof=1)


def sample_entropy(x, m=EN_M):
    x = np.asarray(x, float)
    r = EN_R * _std(x)
    n = len(x) - m
    def pairs(dim):
        X = np.column_stack([x[k:k + n] for k in range(dim)])
        t = cKDTree(X)
        return (t.count_neighbors(t, r, p=np.inf) - n) / 2.0
    B, A = pairs(m), pairs(m + 1)
    return np.nan if A == 0 or B == 0 else float(-np.log(A / B))


def approximate_entropy(x, m=EN_M):
    x = np.asarray(x, float)
    r = EN_R * _std(x)
    N = len(x)
    def phi(dim):
        n = N - dim + 1
        X = np.column_stack([x[k:k + n] for k in range(dim)])
        c = cKDTree(X).query_ball_point(X, r, p=np.inf, return_length=True)
        return float(np.mean(np.log(c / n)))
    return phi(m) - phi(m + 1)


def fuzzy_entropy(x, m=EN_M, r=EN_R, n_exp=FUZZY_N, max_rows=FUZZY_ROWS, chunk=256):
    x = np.asarray(x, float)
    z = (x - x.mean()) / _std(x)
    n = len(z) - m
    rows = np.arange(0, n, max(1, int(math.ceil(n / max_rows))))
    def phi(dim):
        X = np.column_stack([z[k:k + n] for k in range(dim)])
        X = (X - X.mean(axis=1, keepdims=True)).astype(np.float32)
        tot = 0.0
        for s in range(0, len(rows), chunk):
            sel = rows[s:s + chunk]
            d = np.abs(X[sel][:, 0:1] - X[:, 0][None, :])
            for k in range(1, dim):
                d = np.maximum(d, np.abs(X[sel][:, k:k + 1] - X[:, k][None, :]))
            tot += float(np.exp(-(d ** n_exp) / r).sum()) - len(sel)
        return tot / (len(rows) * (n - 1))
    pm, pm1 = phi(m), phi(m + 1)
    return np.nan if pm <= 0 or pm1 <= 0 else float(np.log(pm) - np.log(pm1))


def permutation_entropy(x, order=PERM_ORDER):
    x = np.asarray(x, float)
    n = len(x) - order + 1
    X = x[np.arange(n)[:, None] + np.arange(order)[None, :]]
    code = (np.argsort(X, axis=1, kind="stable") * (order ** np.arange(order))).sum(axis=1)
    p = np.unique(code, return_counts=True)[1] / n
    return float(-np.sum(p * np.log(p)) / np.log(math.factorial(order)))


def dispersion_entropy(x, m=DISP_M, c=DISP_C):
    x = np.asarray(x, float)
    z = np.clip(np.round(c * norm.cdf(x, x.mean(), _std(x)) + 0.5).astype(int), 1, c)
    n = len(z) - m + 1
    code = (z[np.arange(n)[:, None] + np.arange(m)[None, :]] - 1) @ (c ** np.arange(m))
    p = np.unique(code, return_counts=True)[1] / n
    return float(-np.sum(p * np.log(p)) / np.log(c ** m))


def spectral_entropy(x, fs=FS):
    _, a = welch_amplitude_spectrum(x, fs, 6)
    p = a ** 2 / np.sum(a ** 2)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(a)))


def shannon_entropy(x, bins=SHANNON_BINS):
    c, _ = np.histogram(x, bins=bins)
    p = c[c > 0] / c.sum()
    return float(-np.sum(p * np.log(p)) / np.log(bins))


ENT_FN = {"SampEn": sample_entropy, "ApEn": approximate_entropy, "FuzzyEn": fuzzy_entropy,
          "PermEn": permutation_entropy, "DispEn": dispersion_entropy, "SpecEn": spectral_entropy,
          "ShanEn": shannon_entropy}


def seven_entropies(x, timing=None):
    out = {}
    for k in ENT_KEYS:
        t0 = time.perf_counter()
        try:
            out[k] = float(ENT_FN[k](x))
        except Exception:
            out[k] = np.nan
        if timing is not None:
            timing[k] = timing.get(k, 0.0) + time.perf_counter() - t0
    return out


# ============================== STEP 1: data ==============================
def find_folder(root, key, weight):
    """<...>/normal  or  <...>/underhang/<...>/<key>/<weight>."""
    for dp, _, fns in os.walk(root):
        if not any(f.lower().endswith(".csv") for f in fns):
            continue
        parts = [p.lower() for p in os.path.normpath(os.path.relpath(dp, root)).split(os.sep)]
        if key == "normal" and parts[-1] == "normal":
            return dp
        if key != "normal" and "underhang" in parts and parts[-2:] == [key, weight]:
            return dp
    return None


def name_hz(path):
    try:
        return float(os.path.splitext(os.path.basename(path))[0])
    except ValueError:
        return np.inf


def select_files(root, weight, speeds):
    """For every class the file whose name (shaft speed in Hz) is closest to each target speed."""
    sel = []
    for c in CLASSES:
        folder = find_folder(root, c, weight)
        if folder is None:
            raise SystemExit(f"No folder for {c} {weight} under {root}")
        files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".csv")]
        for sp in speeds:
            p = min(files, key=lambda f: abs(name_hz(f) - sp))
            sel.append({"cls": c, "group": sp, "file": p, "hz": name_hz(p)})
    return pd.DataFrame(sel)


def tach_speed(tach, fs):
    """Shaft speed from the once-per-turn tachometer (Schmitt trigger at 75 % / 25 % of the range)."""
    lo, hi = np.percentile(tach, [5, 95])
    a, b = lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)
    edges, armed = [], True
    for i in np.flatnonzero((tach < a) | (tach > b)):
        if armed and tach[i] > b:
            edges.append(i); armed = False
        elif not armed and tach[i] < a:
            armed = True
    return fs / float(np.median(np.diff(edges))) if len(edges) >= 3 else float("nan")


def load_signal(path, sensor):
    """-> (signal at 10 kHz, shaft speed in Hz). A tachometer read > 5 % from the file name is replaced."""
    x = pd.read_csv(path, header=None, usecols=[0, SENSORS[sensor] - 1]).to_numpy(float)
    fr, hint = tach_speed(x[:, 0], FS_RAW), name_hz(path)
    if np.isfinite(hint) and (not np.isfinite(fr) or abs(fr - hint) > 0.05 * hint):
        fr = 0.977 * hint
    s = decimate(x[:, 1] - x[:, 1].mean(), FS_RAW // FS)
    return s, fr


def segments(sig):
    n = int(SEG_S * FS)
    return [sig[i * n:(i + 1) * n] for i in range(len(sig) // n)]


# ============================== classification ==============================
def classifiers():
    return {"kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=KNN_K)),
            "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))}


def evaluate(X, y, seg, group):
    """Accuracies (%) for time split and leave-one-speed-out, plus time-split SVM predictions."""
    X = np.nan_to_num(np.asarray(X, float).reshape(len(y), -1))
    tr = seg < int(TRAIN_S / SEG_S)
    res, pred = {}, None
    for name, clf in classifiers().items():
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[~tr])
        res[f"{name}_time"] = 100 * np.mean(p == y[~tr])
        if name == "SVM":
            pred = (y[~tr], p)
        accs = []
        for g in np.unique(group):
            m = group == g
            clf.fit(X[~m], y[~m])
            accs.append(np.mean(clf.predict(X[m]) == y[m]))
        res[f"{name}_speed"] = 100 * np.mean(accs)
    return res, pred


def fisher_score(v, y):
    """Between-class variance / within-class variance (higher = classes further apart)."""
    v, y = np.asarray(v, float), np.asarray(y)
    ok = np.isfinite(v)
    v, y = v[ok], y[ok]
    mu = v.mean()
    num = sum((y == c).sum() * (v[y == c].mean() - mu) ** 2 for c in np.unique(y))
    den = sum((y == c).sum() * v[y == c].var() for c in np.unique(y))
    return float(num / den) if den > 0 else np.nan


def plot_confusion(true, pred, title, path):
    cm = confusion_matrix(true, pred, labels=CLASSES)
    pct = 100 * cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0f}%", ha="center", va="center",
                    color="white" if pct[i, j] > 55 else "black", fontsize=9)
    ax.set_xticks(range(4), [LABEL[c] for c in CLASSES])
    ax.set_yticks(range(4), [LABEL[c] for c in CLASSES])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title, fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return pct


# ============================== PART A: entropy title ==============================
def _job_raw(args):
    row, sensor = args
    sig, fr = load_signal(row["file"], sensor)
    timing, out = {}, []
    for i, s in enumerate(segments(sig)):
        out.append({"cls": row["cls"], "group": row["group"], "hz": row["hz"], "fr": fr, "seg": i,
                    **seven_entropies(s, timing)})
    return out, timing, len(out)


def part_entropy(files, a, tag):
    print("\n=================== PART A - ENTROPY (raw signal) ===================")
    cache = os.path.join(OUT, f"A_entropy_values_{tag}.csv")
    with Pool(a.jobs) as pool:
        res = pool.map(_job_raw, [(r, a.sensor) for _, r in files.iterrows()])
    df = pd.DataFrame([r for out, _, _ in res for r in out])
    df.to_csv(cache, index=False)
    nseg = sum(n for _, _, n in res)
    ms = {k: 1000 * sum(t[k] for _, t, _ in res) / nseg for k in ENT_KEYS}

    y, seg, grp = df["cls"].to_numpy(), df["seg"].to_numpy(), df["group"].to_numpy()
    rows, preds = [], {}
    for k in ENT_KEYS:
        r, p = evaluate(df[[k]].to_numpy(), y, seg, grp)
        preds[k] = p
        rows.append({"entropy": k, "Fisher": fisher_score(df[k], y), **r, "ms_per_segment": ms[k]})
    r, p = evaluate(df[ENT_KEYS].to_numpy(), y, seg, grp)
    preds["all 7"] = p
    rank = pd.DataFrame(rows).sort_values(["SVM_time", "SVM_speed", "Fisher"], ascending=False)
    rank.insert(0, "rank", range(1, len(rank) + 1))
    allrow = {"rank": "-", "entropy": "all 7", "Fisher": np.nan, **r, "ms_per_segment": sum(ms.values())}
    rank = pd.concat([rank, pd.DataFrame([allrow])], ignore_index=True)
    rank.round(3).to_csv(os.path.join(OUT, f"A_entropy_ranking_{tag}.csv"), index=False)

    print(f"{len(df)} segments ({SEG_S:g} s each). Accuracy in % (time split = unseen data, speed = unseen speed)\n")
    print("  rank entropy   Fisher  kNN time  SVM time  kNN speed  SVM speed  ms/seg")
    for _, r in rank.iterrows():
        print(f"  {str(r['rank']):>4} {r['entropy']:8s} {r['Fisher']:7.2f} {r['kNN_time']:8.0f}  {r['SVM_time']:8.0f}"
              f"  {r['kNN_speed']:9.0f}  {r['SVM_speed']:9.0f}  {r['ms_per_segment']:6.1f}")
    best = rank.iloc[0]["entropy"]
    print(f"\n  BEST SINGLE ENTROPY: {best}")

    # box plots
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, k in zip(axes.ravel(), ENT_KEYS):
        data = [df.loc[df["cls"] == c, k].dropna() for c in CLASSES]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6)
        for patch, c in zip(bp["boxes"], CLASSES):
            patch.set_facecolor(COLOR[c]); patch.set_alpha(0.55)
        for j, c in enumerate(CLASSES):
            for g, mk in zip(sorted(df["group"].unique()), ("o", "s", "^")):
                v = df.loc[(df["cls"] == c) & (df["group"] == g), k]
                ax.scatter(np.full(len(v), j + 1) + np.random.uniform(-0.18, 0.18, len(v)), v, s=6,
                           marker=mk, color="k", alpha=0.35)
        f = rank.loc[rank["entropy"] == k].iloc[0]
        ax.set_title(f"{k}  (Fisher {f['Fisher']:.2f}, SVM {f['SVM_time']:.0f} %)", fontsize=10, fontweight="bold")
        ax.set_xticks(range(1, 5), [LABEL[c] for c in CLASSES], fontsize=8)
        ax.grid(True, alpha=0.3)
    ax = axes.ravel()[-1]
    ax.axis("off")
    ax.text(0.02, 0.6, "Dots: segments\n  o low speed\n  s medium speed\n  ^ high speed\n\n"
            "Fisher = between-class /\nwithin-class variance", fontsize=10, va="center")
    fig.suptitle(f"PART A - entropy of the raw signal per bearing condition | {a.sensor} | {a.weight}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"A_boxplots_{tag}.png"), dpi=120); plt.close(fig)

    # ranking bar chart
    r7 = rank[rank["entropy"] != "all 7"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    xi = np.arange(len(r7))
    for j, (col, lab) in enumerate([("SVM_time", "SVM, time split"), ("kNN_time", "k-NN, time split"),
                                    ("SVM_speed", "SVM, unseen speed")]):
        ax.bar(xi + (j - 1) * 0.27, r7[col], 0.27, label=lab)
    ax.axhline(25, color="grey", ls=":", lw=1); ax.text(len(r7) - 0.5, 26, "chance 25 %", ha="right", fontsize=8)
    ax.set_xticks(xi, r7["entropy"]); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105)
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    ax.set_title("PART A - accuracy of each entropy alone (4 classes)", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"A_ranking_{tag}.png"), dpi=130); plt.close(fig)

    plot_confusion(*preds[best], f"PART A - {best} alone, SVM, time split",
                   os.path.join(OUT, f"A_confusion_{best}_{tag}.png"))
    return rank


# ============================== PART B: VMD title ==============================
def centre_frequency_check(files, a, tag):
    """STEP 2B: centre frequencies for K = 2..10 (Wang et al. 2015). When K is too large two modes get
    centre frequencies very close together (over-decomposition)."""
    Ks = list(range(2, 11))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    print("\nSTEP 2B - centre-frequency check (first 1 s, medium speed, alpha 2000)")
    print("  smallest gap between neighbouring centre frequencies (Hz):")
    print("  class       " + "".join(f"K={k:<5d}" for k in Ks))
    mid = sorted(files["group"].unique())[len(files["group"].unique()) // 2]
    for ax, c in zip(axes, CLASSES):
        row = files[(files["cls"] == c) & (files["group"] == mid)].iloc[0]
        sig, _ = load_signal(row["file"], a.sensor)
        x = sig[:FS]
        gaps = []
        for K in Ks:
            _, om = vmd_decompose(x, K, alpha=2000)
            cf = om * FS
            ax.scatter(np.full(K, K), cf, color=COLOR[c], s=18)
            gaps.append(np.min(np.diff(cf)))
        print(f"  {c:11s} " + "".join(f"{g:<7.0f}" for g in gaps))
        ax.set_title(f"{LABEL[c]} ({row['hz']:g} Hz)", fontsize=10, fontweight="bold")
        ax.set_xlabel("K"); ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Centre frequency (Hz)")
    fig.suptitle("STEP 2B - VMD centre frequencies for K = 2..10 (close neighbours = too many modes)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"B_centre_frequencies_{tag}.png"), dpi=120); plt.close(fig)


def _job_vmd(args):
    row, sensor, K, alpha = args
    sig, fr = load_signal(row["file"], sensor)
    out = []
    for i, s in enumerate(segments(sig)):
        modes, om = vmd_decompose(s, K, alpha=alpha)
        for m in range(K):
            out.append({"cls": row["cls"], "group": row["group"], "hz": row["hz"], "seg": i, "K": K,
                        "alpha": alpha, "mode": m + 1, "centre_hz": om[m] * FS, **seven_entropies(modes[m])})
    return out


def vmd_features(files, a, tag):
    """STEP 2B: VMD + 7 entropies per mode for every (K, alpha); one cache file per setting (resumable)."""
    allv = []
    for K in a.k:
        for alpha in a.alpha:
            path = os.path.join(OUT, "cache", f"B_vmd_K{K}_a{alpha:g}_{tag}.csv")
            if os.path.exists(path):
                d = pd.read_csv(path)
                print(f"  K={K} alpha={alpha:g}: loaded from cache")
            else:
                t0 = time.time()
                with Pool(a.jobs) as pool:
                    res = pool.map(_job_vmd, [(r, a.sensor, K, alpha) for _, r in files.iterrows()])
                d = pd.DataFrame([r for out in res for r in out])
                d.to_csv(path, index=False)
                print(f"  K={K} alpha={alpha:g}: done in {time.time() - t0:.0f} s")
            allv.append(d)
    return pd.concat(allv, ignore_index=True)


def part_vmd(files, a, tag):
    print("\n=================== PART B - VMD + ENTROPY ===================")
    centre_frequency_check(files, a, tag)
    print("\nSTEP 2B - VMD of every segment, then the 7 entropies of every mode")
    V = vmd_features(files, a, tag)

    rows, preds, mode_acc = [], {}, {}
    for (K, alpha), d in V.groupby(["K", "alpha"]):
        d = d.sort_values(["cls", "group", "seg", "mode"])
        key = d[d["mode"] == 1][["cls", "group", "seg"]]
        y, seg, grp = key["cls"].to_numpy(), key["seg"].to_numpy(), key["group"].to_numpy()
        for e in ENT_KEYS:
            X = d[e].to_numpy().reshape(len(y), K)                    # one row = entropy of mode 1..K
            r, p = evaluate(X, y, seg, grp)
            rows.append({"K": K, "alpha": alpha, "entropy": e, **r})
            preds[(K, alpha, e)] = p
            mode_acc[(K, alpha, e)] = [evaluate(X[:, [m]], y, seg, grp)[0]["SVM_time"] for m in range(K)]
            mode_acc[(K, alpha, e, "cf")] = d.groupby("mode")["centre_hz"].median().to_numpy()
    acc = pd.DataFrame(rows).sort_values(["SVM_time", "SVM_speed", "K"], ascending=[False, False, True])
    acc.insert(0, "rank", range(1, len(acc) + 1))
    acc.round(2).to_csv(os.path.join(OUT, f"B_combination_accuracy_{tag}.csv"), index=False)

    print("\nSTEP 4B - accuracy (%) of every VMD + entropy combination, SVM time split")
    piv = acc.pivot_table(index=["K", "alpha"], columns="entropy", values="SVM_time")[ENT_KEYS]
    print("  K  alpha " + "".join(f"{e:>9s}" for e in ENT_KEYS))
    for (K, alpha), r in piv.iterrows():
        print(f"  {K:<2d} {alpha:<6g}" + "".join(f"{v:9.0f}" for v in r))
    print("\n  TOP 5 (time split / unseen speed, SVM and k-NN):")
    for _, r in acc.head(5).iterrows():
        print(f"   {r['rank']}. VMD K={r['K']} alpha={r['alpha']:g} + {r['entropy']:8s} SVM {r['SVM_time']:.0f} % / "
              f"{r['SVM_speed']:.0f} %   kNN {r['kNN_time']:.0f} % / {r['kNN_speed']:.0f} %")
    win = acc.iloc[0]
    K, alpha, e = int(win["K"]), float(win["alpha"]), win["entropy"]
    print(f"\n  MOST ACCURATE COMBINATION: VMD K={K}, alpha={alpha:g} + {e}")

    # heat map
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(piv) + 2))
    im = ax.imshow(piv.to_numpy(), cmap="viridis", vmin=25, vmax=100, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v < 70 else "black", fontsize=9)
    ax.set_xticks(range(len(ENT_KEYS)), ENT_KEYS)
    ax.set_yticks(range(len(piv)), [f"K={k}, a={al:g}" for k, al in piv.index])
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    ax.set_title("STEP 4B - accuracy of VMD + entropy combinations (SVM, time split)", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"B_accuracy_heatmap_{tag}.png"), dpi=130); plt.close(fig)

    # STEP 5B: confusion matrix of the winner
    pct = plot_confusion(*preds[(K, alpha, e)], f"STEP 5B - VMD K={K}, alpha={alpha:g} + {e}, SVM, time split",
                         os.path.join(OUT, f"B_confusion_winner_{tag}.png"))
    print("\nSTEP 5B - per class (correctly identified, time split):")
    for i, c in enumerate(CLASSES):
        print(f"  {LABEL[c]:11s} {pct[i, i]:5.0f} %")

    # STEP 6B: envelope spectrum of the most useful mode
    m_acc = mode_acc[(K, alpha, e)]
    best_mode = int(np.argmax(m_acc))
    cf = mode_acc[(K, alpha, e, "cf")]
    print(f"\nSTEP 6B - accuracy of each mode alone ({e}, SVM time split): " +
          ", ".join(f"mode {m + 1} ({cf[m]:.0f} Hz) {v:.0f} %" for m, v in enumerate(m_acc)))
    print(f"  most useful mode: {best_mode + 1} (about {cf[best_mode]:.0f} Hz)")
    envelope_check(files, a, tag, K, alpha, best_mode)
    return acc


def envelope_check(files, a, tag, K, alpha, mode):
    """STEP 6B: VMD of the whole 5 s file (medium speed), envelope spectrum of the chosen mode, fault lines."""
    mid = sorted(files["group"].unique())[len(files["group"].unique()) // 2]
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    print(f"  envelope spectrum line strength (dB above the local background), mode {mode + 1}, medium speed:")
    print("  class        shaft   " + "".join(f"{n:>8s}" for n in FACTORS))
    for ax, c in zip(axes, CLASSES):
        row = files[(files["cls"] == c) & (files["group"] == mid)].iloc[0]
        sig, fr = load_signal(row["file"], a.sensor)
        modes, om = vmd_decompose(sig, K, alpha=alpha)
        u = modes[mode]
        env = np.abs(hilbert(u - u.mean()))
        f, amp = welch_amplitude_spectrum(env - env.mean(), FS, n_seg=3)
        fmax = 11 * fr
        m = (f > 1) & (f <= fmax)
        ax.plot(f[m], amp[m], color=COLOR[c], lw=0.8)
        for h in range(1, 11):
            ax.axvline(h * fr, color="grey", ls=":", lw=0.7)
        snr = {}
        for n, fac in FACTORS.items():
            f0 = fac * fr * (2 if n == "BSF" else 1)                # ball faults show at 2 x BSF
            snr[n] = line_snr_db(f, amp, f0)
            ax.axvline(f0, color=LINE_COL[n], lw=1.4, alpha=0.8)
            ax.text(f0, ax.get_ylim()[1] * 0.92, ("2xBSF" if n == "BSF" else n) + f"\n{snr[n]:.1f} dB",
                    color=LINE_COL[n], fontsize=8, ha="center", va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
        print(f"  {c:11s} {fr:6.2f}   " + "".join(f"{snr[n]:8.1f}" for n in FACTORS))
        ax.set_xlim(0, fmax)
        ax.set_ylabel("Amplitude")
        ax.set_title(f"{LABEL[c]} ({row['hz']:g} Hz file, shaft {fr:.2f} Hz) - envelope spectrum of VMD mode "
                     f"{mode + 1} (centre {om[mode] * FS:.0f} Hz)", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Frequency (Hz)   (grey dotted = shaft speed multiples)")
    fig.suptitle(f"STEP 6B - fault frequencies in the winner's mode (VMD K={K}, alpha={alpha:g})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"B_envelope_check_{tag}.png"), dpi=120); plt.close(fig)


# ============================== main ==============================
def main():
    ap = argparse.ArgumentParser(description="VMD + entropy bearing fault study on MaFaulDa.")
    ap.add_argument("--root", default="test", help="folder with the normal and underhang folders")
    ap.add_argument("--part", default="both", choices=["entropy", "vmd", "both"])
    ap.add_argument("--weight", default="0g", choices=["0g", "6g", "20g", "35g"])
    ap.add_argument("--sensor", default="UH_radial", choices=list(SENSORS))
    ap.add_argument("--speeds", type=float, nargs="+", default=[13, 25, 51])
    ap.add_argument("--k", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--alpha", type=float, nargs="+", default=[1000, 2000, 5000])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)
    tag = f"{a.sensor}_{a.weight}"
    files = select_files(a.root, a.weight, a.speeds)
    print(f"STEP 1 - {len(files)} files, sensor {a.sensor}, weight {a.weight}, {SEG_S:g} s segments at {FS} Hz")
    for _, r in files.iterrows():
        print(f"  {r['cls']:11s} target {r['group']:>4g} Hz -> {os.path.relpath(r['file'], a.root)}")

    rank = part_entropy(files, a, tag) if a.part in ("entropy", "both") else None
    acc = part_vmd(files, a, tag) if a.part in ("vmd", "both") else None

    if rank is not None and acc is not None:
        print("\n=================== STEP 5 - ENTROPY ALONE vs VMD + ENTROPY ===================")
        print("  method                                     SVM time  SVM speed  kNN time  kNN speed")
        best = rank.iloc[0]
        lines = [(f"Part A: {best['entropy']} alone (raw)", best),
                 ("Part A: all 7 entropies (raw)", rank[rank["entropy"] == "all 7"].iloc[0])]
        w = acc.iloc[0]
        lines.append((f"Part B: VMD K={w['K']} a={w['alpha']:g} + {w['entropy']}", w))
        same = acc[acc["entropy"] == best["entropy"]].iloc[0]
        if same["entropy"] != w["entropy"]:
            lines.append((f"Part B: VMD K={same['K']} a={same['alpha']:g} + {same['entropy']}", same))
        for n, r in lines:
            print(f"  {n:42s} {r['SVM_time']:8.0f}  {r['SVM_speed']:9.0f}  {r['kNN_time']:8.0f}  {r['kNN_speed']:9.0f}")
        pd.DataFrame([{"method": n, **{k: r[k] for k in ("SVM_time", "SVM_speed", "kNN_time", "kNN_speed")}}
                      for n, r in lines]).round(1).to_csv(os.path.join(OUT, f"comparison_{tag}.csv"), index=False)
    print(f"\nAll tables and figures are in {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
