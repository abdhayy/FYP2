"""
BEARING FAULT DETECTION - VMD FIRST, THEN ENVELOPE  (ALL-IN-ONE: no other .py file needed)
===========================================================================================
Everything is in this one file: VMD, Hilbert envelope, envelope spectrum + fault-line strength (dB),
the seven entropies, the thresholds from a healthy reference, the 11-page viewer and a batch run.
Needs only: numpy, scipy, pandas, matplotlib (and openpyxl for the Excel files).

ORDER OF THE METHOD (as in the literature, e.g. Randall & Antoni 2011; Zhang, Jiang & Feng 2017):
  raw signal -> VMD (K modes) -> pick the modes with the highest ENVELOPE KURTOSIS (the band excited by the
  bearing impacts) -> Hilbert envelope -> envelope spectrum -> strength (dB) of the FTF / BPFO / BPFI / BSF lines
  -> envelope verdict.  The seven entropies of the raw signal give a second opinion ("is there a fault?").

  PAGE  1  Raw vibration signal (time)             PAGE  7  Envelope spectrum + fault lines (frequency)
  PAGE  2  FFT spectrum + shaft speed (frequency)  PAGE  8  Line strength in dB + verdict (decision)
  PAGE  3  Bearing fault frequencies (calculation) PAGE  9  Seven entropies vs healthy range (calculation)
  PAGE  4  VMD modes (time + frequency)            PAGE 10  Entropy z-score verdict (decision)
  PAGE  5  Mode selection by envelope kurtosis     PAGE 11  Final condition (decision)
  PAGE  6  Hilbert envelope of the selected modes (time)

TWO KINDS OF DATA
  A) YOUR rig (Excel, 2000 Hz, "Time (s)" + Group_N columns): 10 s windows, shaft speed estimated from the FFT,
     cage frequency 9.52 Hz (measured), give --balls 8 so BPFO/BPFI are used.
       python bearing_vmd_envelope_allinone.py --file Vibration_Dataset_Faulty1_2000Hz.xlsx --label Faulty ^
              --reference Vibration_Dataset_Healthy_2000Hz.xlsx --balls 8
  B) MaFaulDa (CSV, 50 kHz, 5 s, 8 columns): resampled to 25 kHz (sensors are rated up to 10 kHz), 1 s windows
     (5 per file), shaft speed from the tachometer (column 1), fault frequencies from the MaFaulDa bearing data
     (FTF 0.375, BSF 1.871, BPFO 2.998, BPFI 5.002 x shaft speed), healthy reference = the files in a "normal" folder.
       one file, 11 pages:  python bearing_vmd_envelope_allinone.py --file test\\underhang\\underhang\\cage_fault\\0g\\24.3712.csv ^
                                   --reference test\\normal
       whole folder:        python bearing_vmd_envelope_allinone.py --mafaulda test
     Sensor: --sensor UH_radial (default), UH_axial, UH_tangential, OH_axial, OH_radial, OH_tangential.

KEYS (page viewer)  right/left = next/previous page, up/down = next/previous window, 1-9, 0, - = page 1-11,
                    s = save page as PNG, q = quit
OPTIONS  --window N  start window      --save-pages FOLDER  save the 11 pages as PNG     --scan  verdict per window
         --k 4 --alpha 1000 --nmodes 2  VMD settings      --fault-db X  fixed envelope threshold
"""
import argparse
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks, decimate
from scipy.signal.windows import hann
from scipy.spatial import cKDTree
from scipy.stats import kurtosis, norm

warnings.filterwarnings("ignore")
import matplotlib
if any(a in sys.argv for a in ("--save-pages", "--scan", "--mafaulda")):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.lines import Line2D

# ============================== settings ==============================
# your rig
RIG_WIN_S = 10.0                 # seconds per analysis window
RIG_FTF = 9.52                   # cage frequency measured on your Faulty recordings (Hz)
RIG_DEFAULT_DB = 7.0             # envelope threshold if no --reference (Healthy max was 5.7 dB)
# MaFaulDa (dataset web page)
MF_FS = 50000
MF_FS_USE = 25000                # resampled rate (accelerometers rated 0.27-10 kHz)
MF_WIN_S = 1.0                   # 5 windows per 5 s file
MF_FACTORS = {"FTF": 0.3750, "BSF": 1.8710, "BPFO": 2.9980, "BPFI": 5.0020}
MF_SENSORS = {"UH_axial": 2, "UH_radial": 3, "UH_tangential": 4, "OH_axial": 5, "OH_radial": 6, "OH_tangential": 7}
# entropy (same settings as the 23nov26 script)
ANALYSIS_FS = 500                # entropies are computed at this rate
EN_M, EN_R, FUZZY_N, FUZZY_ROWS = 2, 0.2, 2, 1500
PERM_ORDER, DISP_M, DISP_C, SHANNON_BINS = 5, 2, 6, 32
ENT_KEYS = ["SampEn", "ApEn", "FuzzyEn", "PermEn", "DispEn", "SpecEn", "ShanEn"]
ENT_RELIABLE = {"DispEn", "FuzzyEn"}          # best on your recordings (10 Nov test)
ENT_Z_CLEAR = 3.0
ENT_DEFAULT_STATS = {                         # built-in healthy range of YOUR rig (Healthy file, 30 x 10 s)
    "mean": {"SampEn": 1.8935, "ApEn": 1.90372, "FuzzyEn": 1.27496, "PermEn": 0.93948, "DispEn": 0.97033,
             "SpecEn": 0.47215, "ShanEn": 0.88005},
    "std": {"SampEn": 0.05018, "ApEn": 0.03841, "FuzzyEn": 0.0323, "PermEn": 0.00544, "DispEn": 0.00293,
            "SpecEn": 0.00979, "ShanEn": 0.015},
    "source": "built-in (Vibration_Dataset_Healthy_2000Hz.xlsx)"}

FAULT_COL = {"FTF": "#2e7d32", "BPFO": "#1f6fb5", "BPFI": "#d62728", "BSF": "#8e44ad"}
DOM = {"TIME": "#2a6fb0", "FREQUENCY": "#d9622b", "TIME + FREQUENCY": "#7a4fb0", "CALCULATION": "#b58a00",
       "DECISION": "#2e7d32"}
PAGES = [("Raw vibration signal", "TIME"), ("FFT spectrum and shaft speed", "FREQUENCY"),
         ("Bearing fault frequencies", "CALCULATION"), ("VMD modes", "TIME + FREQUENCY"),
         ("Mode selection (envelope kurtosis)", "DECISION"), ("Hilbert envelope", "TIME"),
         ("Envelope spectrum and fault lines", "FREQUENCY"), ("Line strength (dB) and verdict", "DECISION"),
         ("Seven entropies", "CALCULATION"), ("Entropy z-score verdict", "DECISION"), ("Final condition", "DECISION")]
NPAGE = len(PAGES)


# ============================== basic signal tools ==============================
def welch_amplitude_spectrum(x, fs, n_seg=6):
    """Hann-windowed, ~50 %-overlap, averaged single-sided amplitude spectrum (units of x)."""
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


def decimate_stages(x, q):
    """Anti-alias filter + downsample by q, in stages of at most 8."""
    while q > 1:
        for s in (8, 7, 6, 5, 4, 3, 2):
            if q % s == 0:
                x = decimate(x, s)
                q //= s
                break
        else:
            break
    return x


def vmd_decompose(x, K, alpha=1000.0, tau=0.0, tol=1e-7, max_iter=500):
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


# ============================== bearing lines ==============================
def fault_lines(F, fmax):
    """Where each fault shows in the ENVELOPE spectrum: BPFO/FTF 1-4x, BPFI and BPFI +/- fr and 2xBPFI,
    2xBSF and 2xBSF +/- FTF and 4xBSF."""
    fr, ftf, bpfo, bpfi, bsf = F["fr"], F["FTF"], F["BPFO"], F["BPFI"], F["BSF"]
    L = {"BPFO": [(f"{k}xBPFO" if k > 1 else "BPFO", k * bpfo) for k in range(1, 5)],
         "BPFI": [("BPFI", bpfi), ("BPFI-fr", bpfi - fr), ("BPFI+fr", bpfi + fr), ("2xBPFI", 2 * bpfi)],
         "BSF": [("2xBSF", 2 * bsf), ("2xBSF-FTF", 2 * bsf - ftf), ("2xBSF+FTF", 2 * bsf + ftf), ("4xBSF", 4 * bsf)],
         "FTF": [(f"{k}xFTF" if k > 1 else "FTF", k * ftf) for k in range(1, 5)]}
    return {k: [(n, f) for n, f in v if f < fmax] for k, v in L.items()}


def line_snr_db(f, a, f0, tol=0.6, guard=1.5, bw=15.0):
    """Peak near f0 in dB above the median level of the surrounding spectrum (+/- bw Hz, excluding +/- guard Hz).
    The search half-width is at least one frequency bin, so short windows still find the line."""
    df = f[1] - f[0]
    tol, guard = max(tol, df), max(guard, 2 * df)
    w = (f > f0 - tol) & (f < f0 + tol)
    if not w.any():
        return 0.0
    nb = (f > f0 - bw) & (f < f0 + bw) & ~((f > f0 - guard) & (f < f0 + guard))
    noise = np.median(a[nb]) + 1e-15 if nb.any() else np.median(a) + 1e-15
    return float(20 * np.log10(max(a[w].max(), 1e-15) / noise))


def envelope_of(sig):
    return np.abs(hilbert(sig - sig.mean()))


def vmd_pick(x, fs, K, alpha, nmodes):
    """VMD first; the nmodes modes with the highest envelope kurtosis are summed."""
    modes, om = vmd_decompose(x, K, alpha=alpha)
    ek = np.array([float(kurtosis(envelope_of(u), fisher=False)) for u in modes])
    chosen = np.argsort(-ek)[:nmodes]
    return modes, om * fs, ek, chosen, modes[chosen].sum(axis=0)


def evidence_from_signal(sig, fs, F, fmax):
    e = envelope_of(sig)
    f, a = welch_amplitude_spectrum(e - e.mean(), fs, n_seg=3)
    snr = {k: [(n, fl, line_snr_db(f, a, fl)) for n, fl in v] for k, v in fault_lines(F, fmax).items()}
    ev = {k: (float(np.mean(sorted([s for _, _, s in v], reverse=True)[:2])) if v else 0.0) for k, v in snr.items()}
    return e, f, a, snr, ev


def envelope_verdict(ev, known, thr):
    cand = {k: v for k, v in ev.items() if known.get(k, False)}
    top = max(cand, key=cand.get)
    return (f"{top} FAULTY", top) if cand[top] >= thr else ("HEALTHY", None)


# ============================== entropies ==============================
def _std(x):
    return np.std(x, ddof=1)


def sample_entropy(x, m=EN_M, r=None):
    x = np.asarray(x, float)
    r = EN_R * _std(x) if r is None else r
    n = len(x) - m
    if n < 2:
        return np.nan
    def pairs(dim):
        X = np.column_stack([x[k:k + n] for k in range(dim)])
        t = cKDTree(X)
        return (t.count_neighbors(t, r, p=np.inf) - n) / 2.0
    B, A = pairs(m), pairs(m + 1)
    return np.nan if A == 0 or B == 0 else float(-np.log(A / B))


def approximate_entropy(x, m=EN_M, r=None):
    x = np.asarray(x, float)
    r = EN_R * _std(x) if r is None else r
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


def spectral_entropy(x, fs):
    _, a = welch_amplitude_spectrum(x, fs, 6)
    p = a ** 2 / np.sum(a ** 2)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(a)))


def shannon_entropy(x, bins=SHANNON_BINS):
    c, _ = np.histogram(x, bins=bins)
    p = c[c > 0] / c.sum()
    return float(-np.sum(p * np.log(p)) / np.log(bins))


def seven_entropies(x, fs):
    """The seven entropies of the RAW window, decimated to ANALYSIS_FS (anti-alias filter)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    q = int(round(fs / ANALYSIS_FS))
    d = decimate_stages(x, q) if q > 1 else x
    fd = fs / q
    fns = {"SampEn": lambda s: sample_entropy(s), "ApEn": lambda s: approximate_entropy(s),
           "FuzzyEn": lambda s: fuzzy_entropy(s), "PermEn": lambda s: permutation_entropy(s),
           "DispEn": lambda s: dispersion_entropy(s), "SpecEn": lambda s: spectral_entropy(s, fd),
           "ShanEn": lambda s: shannon_entropy(s)}
    out = {}
    for k in ENT_KEYS:
        try:
            out[k] = float(fns[k](d))
        except Exception:
            out[k] = np.nan
    return out


def entropy_result(x, fs, stats):
    v = seven_entropies(x, fs)
    z = {k: (v[k] - stats["mean"][k]) / stats["std"][k] for k in ENT_KEYS}
    verdict = "FAULTY" if all(z[k] <= -ENT_Z_CLEAR for k in ("DispEn", "FuzzyEn")) else "HEALTHY"
    return {"vals": v, "z": z, "verdict": verdict}


# ============================== loading data ==============================
def load_excel(path):
    """Your Excel format: 'Time (s)' + one column per 5 s group -> continuous stream, fs."""
    df = pd.read_excel(path)
    t = df.iloc[:, 0].to_numpy(float)
    fs = int(round(1.0 / np.mean(np.diff(t))))
    s = df.iloc[:, 1:].to_numpy(float).T.reshape(-1)
    return s - np.median(s), fs


def tach_speed(tach, fs):
    """Shaft speed from a once-per-turn tachometer (Schmitt trigger at 75 % / 25 % of the range)."""
    lo, hi = np.percentile(tach, [5, 95])
    a, b = lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)
    edges, armed = [], True
    for i in np.flatnonzero((tach < a) | (tach > b)):
        if armed and tach[i] > b:
            edges.append(i); armed = False
        elif not armed and tach[i] < a:
            armed = True
    return fs / float(np.median(np.diff(edges))) if len(edges) >= 3 else float("nan")


def load_mafaulda(path, sensor):
    """MaFaulDa CSV -> (signal resampled to 25 kHz, 25000, shaft speed from the tachometer)."""
    x = pd.read_csv(path, header=None, usecols=[0, MF_SENSORS[sensor] - 1]).to_numpy(float)
    fr = tach_speed(x[:, 0], MF_FS)
    try:
        hint = float(os.path.splitext(os.path.basename(path))[0])           # file name = nominal speed in Hz
        # tachometer read on the test set is typically 2.3 % below the name; more than 5 % away = bad tachometer read
        if not np.isfinite(fr) or abs(fr - hint) > 0.05 * hint:
            fr = 0.977 * hint
    except ValueError:
        pass
    s = decimate_stages(x[:, 1] - x[:, 1].mean(), MF_FS // MF_FS_USE)
    return s, MF_FS_USE, fr


def rig_shaft_speed(stream, fs):
    """Your rig: the 15-40 Hz FFT peak whose 2x and 3x are also strong."""
    x = stream[: int(60 * fs)]
    f, a = welch_amplitude_spectrum(x, fs, 5)
    m = (f > 15) & (f < 40)
    cand = f[m][np.argsort(a[m])[::-1][:3]]
    return float(max(cand, key=lambda c: sum(a[np.argmin(np.abs(f - k * c))] for k in (1, 2, 3))))


def rig_bearing(stream, fs, a):
    fr = a.fr or rig_shaft_speed(stream, fs)
    n = a.balls or 8
    ftf = a.ftf or RIG_FTF
    c = 1.0 - 2.0 * ftf / fr
    F = {"fr": fr, "FTF": ftf, "BPFO": n * ftf, "BPFI": n * (fr - ftf), "BSF": fr / (2 * c) * (1 - c ** 2)}
    known = {"FTF": True, "BSF": True, "BPFO": a.balls is not None, "BPFI": a.balls is not None}
    return F, known, n


def mf_bearing(fr):
    return {"fr": fr, **{k: v * fr for k, v in MF_FACTORS.items()}}, {k: True for k in MF_FACTORS}, 8


# ============================== analysis ==============================
def analyze(window, t0, ctx):
    fs, F, known, a = ctx["fs"], ctx["F"], ctx["known"], ctx["args"]
    x = np.asarray(window, float)
    x = x[: len(x) // 2 * 2]
    R = dict(x=x, t0=t0, fs=fs, thr=ctx["thr"])
    R["lp"] = sosfiltfilt(butter(6, min(150, 0.4 * fs) / (fs / 2), output="sos"), x - x.mean())
    R["fft"] = welch_amplitude_spectrum(x, fs, 6)
    R["modes"], R["cf"], R["ek"], R["chosen"], R["sig"] = vmd_pick(x, fs, a.k, a.alpha, a.nmodes)
    R["env"], R["fq"], R["aq"], R["snr"], R["ev"] = evidence_from_signal(R["sig"], fs, F, ctx["fmax"])
    R["env_verdict"], R["env_fault"] = envelope_verdict(R["ev"], known, ctx["thr"])
    R["ent"] = entropy_result(x, fs, ctx["ent_stats"])
    ev = R["ent"]["verdict"]
    if ev == "FAULTY" and R["env_fault"]:
        R["final"], R["final_col"] = f"FAULTY - {R['env_fault']}", "#b71c1c"
    elif ev == "HEALTHY" and R["env_fault"] is None:
        R["final"], R["final_col"] = "HEALTHY", "#2e7d32"
    else:
        R["final"], R["final_col"] = f"CHECK  (entropy: {ev}, envelope: {R['env_verdict']})", "#e65100"
    return R


def calibrate(windows, fs, F_of, known, a, fmax_of):
    """Healthy reference: envelope threshold = highest healthy evidence + 1 dB (known faults);
    entropy range = mean / std of the seven entropies over the healthy windows.
    windows = list of (signal window, shaft speed)."""
    best, vals = 0.0, {k: [] for k in ENT_KEYS}
    for w, fr in windows:
        F = F_of(fr)
        _, _, _, _, sig = vmd_pick(w, fs, a.k, a.alpha, a.nmodes)
        ev = evidence_from_signal(sig, fs, F, fmax_of(F))[4]
        best = max(best, max(v for k, v in ev.items() if known.get(k, False)))
        e = seven_entropies(w, fs)
        for k in ENT_KEYS:
            vals[k].append(e[k])
    if len(windows) < 3:
        raise SystemExit("The healthy reference must give at least 3 windows.")
    stats = {"mean": {k: float(np.nanmean(vals[k])) for k in ENT_KEYS},
             "std": {k: max(float(np.nanstd(vals[k], ddof=1)), 1e-9) for k in ENT_KEYS},
             "source": f"healthy reference ({len(windows)} windows)"}
    return best + 1.0, stats


def fmax_for(F):
    """Envelope-spectrum range: a little above the highest fault line of interest."""
    return max(200.0, 1.15 * max(4 * F["BPFO"], 2 * F["BPFI"], 4 * F["BSF"]))


# ============================== drawing ==============================
def style(ax, xl, yl):
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=0.3)


def draw_page(fig, i, R, ctx):
    fig.clf()
    fs, F, known = R["fs"], ctx["F"], ctx["known"]
    title, dom = PAGES[i]
    fig.text(0.02, 0.965, f"PAGE {i + 1} of {NPAGE}:  {title}", fontsize=17, fontweight="bold", va="center")
    fig.text(0.98, 0.965, "Domain: " + dom, fontsize=12, fontweight="bold", color=DOM[dom], ha="right", va="center")
    fig.text(0.02, 0.928, f"{ctx['label']}   |   window {ctx['win'] + 1} of {ctx['nwin']}   |   "
             f"{R['t0']:.0f}-{R['t0'] + len(R['x']) / fs:.0f} s   |   Fs used {fs} Hz   |   shaft {F['fr']:.2f} Hz",
             fontsize=10.5, color="dimgray", va="center")
    ax = fig.add_axes([0.08, 0.22, 0.88, 0.64])
    t = np.arange(len(R["x"])) / fs
    show_s = min(1.0, len(R["x"]) / fs)
    fe = ctx["fmax"]
    note = ""
    if i == 0:
        ax.plot(t, R["x"] - R["x"].mean(), lw=0.5, color="#9bb7d4", label="raw (mean removed)")
        ax.plot(t, R["lp"], lw=1.0, color="#1f4e8c", label="smoothed (low-pass 150 Hz)")
        style(ax, "Time in window (s)", "Acceleration"); ax.legend(loc="upper right")
        note = f"RMS = {np.std(R['x']):.4f}    peak-to-peak = {np.ptp(R['x']):.4f}    {len(R['x'])} samples at {fs} Hz"
    elif i == 1:
        f, a = R["fft"]; m = (f <= max(300, 8 * F["fr"])) & (f > 0)
        ax.plot(f[m], a[m], color="#d9622b", lw=1.0); ax.set_yscale("log")
        for k in (1, 2, 3):
            ax.axvline(k * F["fr"], color="k", ls="--", lw=0.9)
            ax.text(k * F["fr"], 0.97, f" {k}x fr", fontsize=9, va="top", transform=ax.get_xaxis_transform())
        style(ax, "Frequency (Hz)", "Amplitude")
        note = f"Shaft speed fr = {F['fr']:.2f} Hz ({F['fr'] * 60:.0f} rpm), " + ctx["fr_how"]
    elif i == 2:
        f, a = R["fft"]; m = (f <= fe) & (f > 0)
        ax.plot(f[m], a[m], color="#bbbbbb", lw=0.9); ax.set_yscale("log")
        for k, v in (("FTF", F["FTF"]), ("BPFO", F["BPFO"]), ("BPFI", F["BPFI"]), ("BSF", 2 * F["BSF"])):
            ax.axvline(v, color=FAULT_COL[k], lw=2)
            ax.text(v, 0.95, f" {k if k != 'BSF' else '2xBSF'}\n {v:.1f} Hz", color=FAULT_COL[k], fontsize=10,
                    va="top", fontweight="bold", transform=ax.get_xaxis_transform())
        style(ax, "Frequency (Hz)", "Amplitude")
        note = (f"FTF {F['FTF']:.2f} Hz   BPFO {F['BPFO']:.1f} Hz   BPFI {F['BPFI']:.1f} Hz   2xBSF {2 * F['BSF']:.1f} Hz   "
                f"(n = {ctx['n']} balls)   " + ctx["bearing_how"])
    elif i == 3:
        fig.delaxes(ax); K = len(R["modes"]); h = 0.62 / K
        for k in range(K):
            y0 = 0.80 - (k + 1) * h + 0.02
            a1 = fig.add_axes([0.07, y0, 0.40, h * 0.82]); a2 = fig.add_axes([0.56, y0, 0.40, h * 0.82])
            u = R["modes"][k]; sel = k in R["chosen"]; n1 = int(min(1.0, show_s) * fs)
            a1.plot(t[:n1], u[:n1], lw=0.6, color="#7a4fb0")
            f, a = welch_amplitude_spectrum(u, fs, 6)
            a2.plot(f, a, lw=0.9, color="#7a4fb0"); a2.axvline(R["cf"][k], color="r", lw=0.8, ls="--")
            a1.set_ylabel(f"Mode {k + 1}", fontsize=9, color="#b71c1c" if sel else "k", fontweight="bold" if sel else None)
            a2.text(0.99, 0.8, f"centre {R['cf'][k]:.0f} Hz", transform=a2.transAxes, ha="right", fontsize=9)
            for q in (a1, a2):
                q.grid(alpha=0.3); q.tick_params(labelsize=8)
            if k < K - 1:
                a1.set_xticklabels([]); a2.set_xticklabels([])
        a1.set_xlabel("Time (s)"); a2.set_xlabel("Frequency (Hz)")
        fig.text(0.07, 0.855, "Time domain of each mode", fontsize=11, fontweight="bold")
        fig.text(0.56, 0.855, "Frequency domain of each mode", fontsize=11, fontweight="bold")
        note = f"VMD: K = {ctx['args'].k} modes, alpha = {ctx['args'].alpha:g}.  Red = the modes chosen on the next page."
    elif i == 4:
        K = len(R["ek"]); cols = ["#d62728" if k in R["chosen"] else "#9aa5b1" for k in range(K)]
        ax.bar(range(K), R["ek"], color=cols)
        ax.set_xticks(range(K)); ax.set_xticklabels([f"Mode {k + 1}\n{R['cf'][k]:.0f} Hz" for k in range(K)])
        ax.axhline(3, color="k", ls=":", lw=1); ax.text(-0.45, 3, "kurtosis 3 (Gaussian)", va="bottom", fontsize=9)
        style(ax, "VMD mode (centre frequency)", "Envelope kurtosis")
        note = (f"The {ctx['args'].nmodes} modes with the highest envelope kurtosis (red) are summed; the choice does NOT use "
                "the fault lines. Chosen: " + ", ".join(f"mode {k + 1} ({R['cf'][k]:.0f} Hz)" for k in sorted(R["chosen"])))
    elif i == 5:
        s = slice(0, int(show_s * fs)); d = R["sig"] - R["sig"].mean()
        ax.plot(t[s], d[s], lw=0.6, color="#9bb7d4", label="selected signal (sum of chosen modes)")
        ax.plot(t[s], R["env"][s], lw=1.2, color="#c0392b", label="Hilbert envelope e(t)")
        style(ax, "Time (s)", "Acceleration"); ax.legend(loc="upper right")
        note = "e(t) = | x + j H{x} | = sqrt( x^2 + H{x}^2 )   (H = Hilbert transform; the mean is removed before the spectrum)"
    elif i == 6:
        m = R["fq"] <= fe
        ax.plot(R["fq"][m], R["aq"][m], color="#555", lw=1.0)
        ymax = R["aq"][m & (R["fq"] > 3)].max() * 1.15; ax.set_ylim(0, ymax); ax.set_xlim(0, fe)
        for j, (k, lines) in enumerate(R["snr"].items()):
            for n_, fl, _ in lines:
                ax.axvline(fl, color=FAULT_COL[k], lw=1.2, alpha=0.8)
                ax.text(fl, ymax * (0.97 - 0.07 * j), n_, color=FAULT_COL[k], fontsize=7.5, rotation=90, va="top", ha="right")
        ax.legend(handles=[Line2D([0], [0], color=c, lw=2, label=k) for k, c in FAULT_COL.items()], loc="upper right")
        style(ax, "Frequency (Hz)", "Envelope amplitude")
        note = (f"Welch spectrum of the envelope (3 segments, resolution {R['fq'][1]:.2f} Hz). "
                "Coloured lines = fault lines from page 3.")
    elif i == 7:
        names = list(R["ev"]); vals = [R["ev"][k] for k in names]
        ax.bar(names, vals, color=[FAULT_COL[k] if known.get(k, False) else "#cccccc" for k in names])
        ax.axhline(R["thr"], color="k", ls="--", lw=1.6); ax.text(-0.45, R["thr"], f"threshold {R['thr']:.2f} dB", va="bottom", fontsize=10)
        for j, v in enumerate(vals):
            ax.text(j, v, f"{v:.1f}", ha="center", va="bottom", fontsize=10)
        style(ax, "Fault", "Line strength (dB above the noise floor)"); ax.set_ylim(0, max(max(vals), R["thr"]) * 1.3 + 1)
        ax.text(0.01, 0.95, "ENVELOPE VERDICT:  " + R["env_verdict"], transform=ax.transAxes, fontsize=17, fontweight="bold",
                color="#b71c1c" if R["env_fault"] else "#2e7d32", va="top")
        note = ("SNR = 20 log10(peak near the line / median of +/-15 Hz around it); evidence = mean of the 2 strongest lines. "
                "Threshold = highest healthy evidence + 1 dB.")
    elif i == 8:
        fig.delaxes(ax); st = ctx["ent_stats"]
        for j, k in enumerate(ENT_KEYS):
            a_ = fig.add_axes([0.06 + (j % 4) * 0.235, 0.58 - (j // 4) * 0.30, 0.19, 0.22])
            mu, sd, v = st["mean"][k], st["std"][k], R["ent"]["vals"][k]
            a_.axhspan(mu - 3 * sd, mu + 3 * sd, color="#c8e6c9"); a_.axhline(mu, color="#2e7d32", lw=1)
            lo, hi = np.nanmin([v, mu - 3 * sd]), np.nanmax([v, mu + 3 * sd]); pad = (hi - lo) * 0.25 + 1e-9
            a_.set_ylim(lo - pad, hi + pad)
            out = abs(R["ent"]["z"][k]) >= ENT_Z_CLEAR
            a_.plot([0], [v], "o", ms=11, color="#d62728" if out else "#1f4e8c")
            a_.set_xticks([]); a_.set_xlim(-1, 1); a_.tick_params(labelsize=8)
            a_.set_title(k + ("  (reliable)" if k in ENT_RELIABLE else ""), fontsize=10.5)
            a_.text(0.5, 0.04, f"value {v:.3f}", transform=a_.transAxes, ha="center", fontsize=8.5)
        fig.text(0.06, 0.865, "Green band = healthy mean +/- 3 std.  Red dot = outside the band (clear change).", fontsize=11)
        note = f"Lower entropy = more regular signal. Computed on the raw window decimated to {ANALYSIS_FS} Hz. Range: {st['source']}"
    elif i == 9:
        z = [R["ent"]["z"][k] for k in ENT_KEYS]
        ax.bar(range(7), z, color=["#d62728" if abs(v) >= ENT_Z_CLEAR else "#9aa5b1" for v in z])
        ax.set_xticks(range(7)); ax.set_xticklabels([k + ("\n(reliable)" if k in ENT_RELIABLE else "") for k in ENT_KEYS])
        for s in (-3, 3):
            ax.axhline(s, color="k", ls="--", lw=1)
        zz = [abs(v) for v in z if np.isfinite(v)]
        zmax = max(6.0, max(zz) * 1.15 if zz else 6.0); ax.set_ylim(-zmax, zmax)
        style(ax, "Entropy", "z = (value - healthy mean) / healthy std")
        ax.text(0.01, 0.95, "ENTROPY VERDICT:  " + R["ent"]["verdict"], transform=ax.transAxes, fontsize=17, fontweight="bold",
                color="#b71c1c" if R["ent"]["verdict"] == "FAULTY" else "#2e7d32", va="top")
        note = "FAULTY when Dispersion z <= -3 AND Fuzzy z <= -3. Entropy says THAT a fault exists, not WHICH one."
    else:
        ax.axis("off")
        ax.text(0.5, 0.80, R["final"], ha="center", va="center", fontsize=28, fontweight="bold", color=R["final_col"], transform=ax.transAxes)
        kn = {k: v for k, v in R["ev"].items() if known.get(k, False)}; top = max(kn, key=kn.get)
        rows = [("Envelope verdict (page 8)", R["env_verdict"]), ("Entropy verdict (page 10)", R["ent"]["verdict"]),
                ("Strongest fault evidence", f"{top}  {kn[top]:.1f} dB  (threshold {R['thr']:.2f} dB)"),
                ("Selected VMD modes", ", ".join(f"{R['cf'][k]:.0f} Hz" for k in sorted(R["chosen"])))]
        for j, (a_, b_) in enumerate(rows):
            ax.text(0.12, 0.55 - j * 0.1, a_ + ":", fontsize=14, fontweight="bold", transform=ax.transAxes)
            ax.text(0.50, 0.55 - j * 0.1, b_, fontsize=14, transform=ax.transAxes)
        note = "Both faulty = FAULTY + fault name, both healthy = HEALTHY, otherwise CHECK."
    fig.text(0.02, 0.075, note, fontsize=9.5, color="#333", va="center", wrap=True)


# ============================== MaFaulDa batch ==============================
def mafaulda_files(root):
    out = []
    for dp, _, fns in os.walk(root):
        parts = [p.lower() for p in os.path.normpath(os.path.relpath(dp, root)).split(os.sep)]
        for fn in sorted(fns):
            if not fn.lower().endswith(".csv"):
                continue
            p = os.path.join(dp, fn)
            if "normal" in parts:
                out.append((p, "normal", "-", "-"))
            else:
                cls = next((c for c in ("cage_fault", "outer_race", "ball_fault") if c in parts), None)
                bear = "underhang" if "underhang" in parts else "overhang" if "overhang" in parts else None
                w = next((q for q in parts if q.endswith("g") and q[:-1].isdigit()), "-")
                if cls and bear:
                    out.append((p, cls, bear, w))
    return out


def mf_windows(sig, fs):
    L = int(MF_WIN_S * fs)
    return [sig[i * L:(i + 1) * L] for i in range(len(sig) // L)]


K_REF = 3            # healthy reference of a MaFaulDa file = the K_REF normal files with the closest shaft speed


def name_hz(path):
    try:
        return float(os.path.splitext(os.path.basename(path))[0])
    except ValueError:
        return float("nan")


def nearest_normals(normals, fr, exclude=None, k=K_REF):
    """The k normal files whose speed (file name) is closest to fr; a file is never its own reference."""
    cand = [p for p in normals if os.path.abspath(p) != (os.path.abspath(exclude) if exclude else None)
            and np.isfinite(name_hz(p))]
    if len(cand) < k:                       # files without a speed in their name (e.g. normal.csv) as a last resort
        cand += [p for p in normals if p not in cand and os.path.abspath(p) != (os.path.abspath(exclude) if exclude else None)]
    return sorted(cand, key=lambda p: abs(name_hz(p) - fr) if np.isfinite(name_hz(p)) else 1e9)[:k]


def mf_reference(paths, a):
    wins = []
    for p in paths:
        s, fs, fr = load_mafaulda(p, a.sensor)
        wins += [(w, fr) for w in mf_windows(s, fs)]
    thr, stats = calibrate(wins, MF_FS_USE, lambda fr: mf_bearing(fr)[0], {k: True for k in MF_FACTORS}, a,
                           lambda F: fmax_for(F))
    return thr, stats, float(np.mean([fr for _, fr in wins]))


def _mf_raw(args_tuple):
    """Step 1 of the batch: per 1 s window the fault evidence (dB) and the seven entropies. No thresholds needed yet."""
    p, a = args_tuple
    s, fs, fr = load_mafaulda(p, a.sensor)
    F, _, _ = mf_bearing(fr)
    rows = []
    for i, w in enumerate(mf_windows(s, fs)):
        _, cf, _, chosen, sig = vmd_pick(w, fs, a.k, a.alpha, a.nmodes)
        ev = evidence_from_signal(sig, fs, F, fmax_for(F))[4]
        ent = seven_entropies(w, fs)
        rows.append({"file": p, "win": i + 1, "fr": round(fr, 3),
                     "modes_hz": " ".join(f"{cf[k]:.0f}" for k in sorted(chosen)),
                     **{f"ev_{k}": round(v, 3) for k, v in ev.items()}, **{k: v for k, v in ent.items()}})
    return rows


def run_mafaulda(a):
    from concurrent.futures import ProcessPoolExecutor
    files = mafaulda_files(a.mafaulda)
    meta = {p: (c, b, w) for p, c, b, w in files}
    normals = [p for p, c, _, _ in files if c == "normal"]
    if len(normals) < K_REF + 1:
        raise SystemExit(f"Need at least {K_REF + 1} normal CSV files under {a.mafaulda} (found {len(normals)}).")
    here = os.path.dirname(os.path.abspath(__file__))
    cache = os.path.join(here, f"vmd_envelope_windows_{a.sensor}_K{a.k}_a{a.alpha:g}_n{a.nmodes}.csv")
    done = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=["file"])
    todo = [p for p, *_ in files if p not in set(done.file)]
    print(f"{len(files)} files ({len(normals)} normal). Sensor {a.sensor}. VMD K={a.k}, alpha={a.alpha:g}, {a.nmodes} modes. "
          f"{len(todo)} still to analyse (saved results are reused).")
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        for i, r in enumerate(ex.map(_mf_raw, [(p, a) for p in todo]), 1):
            rows += r
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} files")
                pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(cache, index=False)
    W = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    W = W[W.file.isin(meta)]

    # Step 2: every file against ITS OWN healthy reference (the K_REF normal files closest in speed, never itself)
    evk = [f"ev_{k}" for k in MF_FACTORS]
    byfile = {f: g for f, g in W.groupby("file")}
    out = []
    for p, (c, b, w) in meta.items():
        g = byfile[p]
        fr = float(g.fr.iloc[0])
        refs = nearest_normals(normals, fr, exclude=p)
        R = pd.concat([byfile[r] for r in refs])
        thr = float(R[evk].max(axis=1).max()) + 1.0 if a.fault_db is None else a.fault_db
        mu, sd = R[ENT_KEYS].mean(), R[ENT_KEYS].std(ddof=1).clip(lower=1e-9)
        z = (g[ENT_KEYS] - mu) / sd
        ent_f = (z.DispEn <= -ENT_Z_CLEAR) & (z.FuzzyEn <= -ENT_Z_CLEAR)
        top = g[evk].idxmax(axis=1).str[3:]
        env_f = g[evk].max(axis=1) >= thr
        env_lab = np.where(env_f, top, "HEALTHY")
        final = np.where(env_f & ent_f, "FAULTY", np.where(~env_f & ~ent_f, "HEALTHY", "CHECK"))
        n = len(g)
        out.append({"file": os.path.relpath(p, a.mafaulda), "folder_class": c, "bearing": b, "weight": w, "fr": round(fr, 2),
                    "reference": " ".join(f"{name_hz(r):g}" for r in refs), "threshold_dB": round(thr, 2),
                    "windows": n, "env_faulty": int(env_f.sum()), "ent_faulty": int(ent_f.sum()),
                    "env_says": pd.Series(env_lab).value_counts().idxmax(),
                    "final": pd.Series(final).value_counts().idxmax(),
                    "file_env_faulty": bool(env_f.sum() > n / 2), "file_ent_faulty": bool(ent_f.sum() > n / 2),
                    **{f"{k}_dB": round(float(g[f'ev_{k}'].mean()), 2) for k in MF_FACTORS},
                    "DispEn_z": round(float(z.DispEn.mean()), 2), "FuzzyEn_z": round(float(z.FuzzyEn.mean()), 2)})
    df = pd.DataFrame(out).sort_values(["folder_class", "weight", "fr"])
    res = os.path.join(here, f"vmd_envelope_results_{a.sensor}.csv")
    df.to_csv(res, index=False)

    print(f"\nEach file is compared with the {K_REF} normal files closest in shaft speed (a normal file never with itself).")
    print("A file counts as faulty when more than half of its 1 s windows are faulty.\n")
    print(f"  {'folder':11s} {'weight':6s} {'files':>5s} {'envelope':>9s} {'entropy':>8s}   envelope names")
    for (c, w), g in df.groupby(["folder_class", "weight"], sort=True):
        print(f"  {c:11s} {w:6s} {len(g):5d} {g.file_env_faulty.mean():9.0%} {g.file_ent_faulty.mean():8.0%}   " +
              ", ".join(f"{k} {v}" for k, v in g.env_says.value_counts().items()))
    print(f"\nSaved {res}\n  (per-window values: {cache})")
    zdf = zscore_method(W, meta, normals, a)
    zdf.to_csv(os.path.join(here, f"vmd_envelope_zscore_results_{a.sensor}.csv"), index=False)
    if a.summary_png:
        summary_figure(df, a, os.path.join(here, f"vmd_envelope_summary_{a.sensor}.png"))


K_Z = 10      # method B: healthy range from the 10 normal files closest in shaft speed


def zscore_method(W, meta, normals, a):
    """METHOD B (like the earlier MaFaulDa analysis): every file is described by the MEAN of its 1 s windows
    (VMD -> envelope -> evidence of FTF / BSF / BPFO / BPFI in dB, and the seven entropies). The healthy range is the
    mean and std of the same numbers over the K_Z normal files closest in speed (never the file itself).
    z = (value - healthy mean) / healthy std.  Envelope FAULTY when any fault evidence has z >= 3 (the fault with the
    largest z is named); entropy FAULTY when Dispersion AND Fuzzy z <= -3."""
    evk = [f"ev_{k}" for k in MF_FACTORS]
    per = W.groupby("file")[["fr"] + evk + ENT_KEYS].mean()
    rows = []
    for p, (c, b, w) in meta.items():
        refs = nearest_normals(normals, float(per.loc[p, "fr"]), exclude=p, k=K_Z)
        R = per.loc[refs]
        mu, sd = R.mean(), R.std(ddof=1).clip(lower=1e-9)
        z = (per.loc[p] - mu) / sd
        zev = {k: float(z[f"ev_{k}"]) for k in MF_FACTORS}
        top = max(zev, key=zev.get)
        env_f = zev[top] >= ENT_Z_CLEAR
        ent_f = bool(z["DispEn"] <= -ENT_Z_CLEAR and z["FuzzyEn"] <= -ENT_Z_CLEAR)
        ent_any = bool(max(abs(float(z[k])) for k in ENT_KEYS) >= ENT_Z_CLEAR)
        rows.append({"file": os.path.relpath(p, a.mafaulda), "folder_class": c, "bearing": b, "weight": w,
                     "fr": round(float(per.loc[p, "fr"]), 2), "reference": " ".join(f"{name_hz(r):g}" for r in refs),
                     **{f"z_{k}": round(v, 2) for k, v in zev.items()},
                     **{f"z_{k}": round(float(z[k]), 2) for k in ENT_KEYS},
                     "env_faulty": env_f, "env_says": top if env_f else "HEALTHY",
                     "ent_faulty": ent_f, "ent_any_faulty": ent_any})
    df = pd.DataFrame(rows).sort_values(["folder_class", "weight", "fr"])
    print(f"\nMETHOD B - z-score against the {K_Z} normal files closest in speed (file = mean of its 1 s windows)")
    print("  envelope FAULTY: z of any fault evidence >= 3 | entropy FAULTY: Dispersion AND Fuzzy z <= -3 | "
          "any-entropy: one of the 7 entropies |z| >= 3\n")
    print(f"  {'folder':11s} {'weight':6s} {'files':>5s} {'envelope':>9s} {'entropy':>8s} {'any-ent':>8s}   envelope names")
    for (c, w), g in df.groupby(["folder_class", "weight"], sort=True):
        print(f"  {c:11s} {w:6s} {len(g):5d} {g.env_faulty.mean():9.0%} {g.ent_faulty.mean():8.0%} {g.ent_any_faulty.mean():8.0%}   " +
              ", ".join(f"{k} {v}" for k, v in g.env_says.value_counts().items()))
    return df


def summary_figure(df, a, path):
    """One picture: detection rate per fault and mass (envelope / entropy), and the result of every file vs speed."""
    classes = ["normal", "cage_fault", "outer_race", "ball_fault"]
    weights = ["-", "0g", "6g", "20g", "35g"]
    fig = plt.figure(figsize=(16, 10))
    for j, (col, name) in enumerate((("file_env_faulty", "ENVELOPE (VMD -> envelope -> fault lines)"),
                                     ("file_ent_faulty", "ENTROPY (Dispersion AND Fuzzy z <= -3)"))):
        ax = fig.add_axes([0.06 + j * 0.48, 0.56, 0.40, 0.34])
        M = np.full((len(classes), len(weights)), np.nan)
        N = np.zeros_like(M)
        for i, c in enumerate(classes):
            for k, w in enumerate(weights):
                g = df[(df.folder_class == c) & (df.weight == w)]
                if len(g):
                    M[i, k], N[i, k] = g[col].mean(), len(g)
        good = M.copy()
        good[0] = 1 - M[0]                         # normal: 0 % called faulty is GOOD (green)
        ax.imshow(np.where(np.isnan(good), 0.5, good), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        for i in range(len(classes)):
            for k in range(len(weights)):
                if not np.isnan(M[i, k]):
                    want = 1 - M[i, k] if classes[i] == "normal" else M[i, k]
                    ax.text(k, i, f"{M[i, k]:.0%}\n({int(N[i, k])} files)", ha="center", va="center", fontsize=10,
                            fontweight="bold", color="black")
                else:
                    ax.text(k, i, "-", ha="center", va="center", color="gray")
        ax.set_xticks(range(len(weights))); ax.set_xticklabels(["no mass" if w == "-" else w for w in weights])
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
        ax.set_title(f"{name}\n% of files called FAULTY  (green = correct, red = wrong)", fontsize=11, fontweight="bold")
    # bottom: every file vs speed
    ax = fig.add_axes([0.06, 0.07, 0.88, 0.38])
    colors = {"normal": "tab:green", "cage_fault": "tab:red", "outer_race": "tab:orange", "ball_fault": "tab:purple"}
    off = {"normal": -0.3, "cage_fault": -0.1, "outer_race": 0.1, "ball_fault": 0.3}
    for c in classes:
        g = df[df.folder_class == c]
        y = np.array([{"-": 0, "0g": 1, "6g": 2, "20g": 3, "35g": 4}[w] for w in g.weight]) + off[c]
        filled = g.file_ent_faulty.to_numpy()
        ax.scatter(g.fr[filled], y[filled], s=70, color=colors[c], label=f"{c} - entropy FAULTY", marker="o")
        ax.scatter(g.fr[~filled], y[~filled], s=70, facecolors="none", edgecolors=colors[c], marker="o",
                   label=f"{c} - entropy healthy")
        ef = g.file_env_faulty.to_numpy()
        ax.scatter(g.fr[ef], y[ef], s=160, facecolors="none", edgecolors="black", marker="s", lw=1.2)
    ax.set_yticks(range(5)); ax.set_yticklabels(["normal", "0g", "6g", "20g", "35g"])
    ax.set_xlabel("Shaft speed (Hz)"); ax.grid(alpha=0.3)
    ax.set_title("Every file: filled dot = entropy FAULTY, open dot = entropy healthy, black square = envelope FAULTY",
                 fontsize=11, fontweight="bold")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"MaFaulDa test set - VMD first + envelope + entropy  |  sensor {a.sensor}  |  K={a.k}, alpha={a.alpha:g}, "
                 f"{a.nmodes} modes  |  reference: {K_REF} normal files closest in speed", fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=110)
    print(f"Saved {path}")


# ============================== main ==============================
def build_args():
    ap = argparse.ArgumentParser(description="Bearing fault detection: VMD first, then envelope (all-in-one).")
    ap.add_argument("--file", help="Excel recording (your rig) or MaFaulDa CSV file")
    ap.add_argument("--mafaulda", help="MaFaulDa folder (with normal/ and underhang/ ...): batch run")
    ap.add_argument("--label", default=None, help="name shown on the pages")
    ap.add_argument("--reference", default=None,
                    help="healthy reference: Excel file (rig) or a CSV file / folder of normal CSV files (MaFaulDa)")
    ap.add_argument("--sensor", default="UH_radial", choices=list(MF_SENSORS), help="MaFaulDa channel")
    ap.add_argument("--balls", type=int, default=None, help="(rig) number of balls: BPFO/BPFI used only if given")
    ap.add_argument("--fr", type=float, default=None, help="(rig) shaft speed in Hz (default: estimated)")
    ap.add_argument("--ftf", type=float, default=None, help="(rig) cage frequency in Hz (default 9.52)")
    ap.add_argument("--k", type=int, default=4, help="VMD modes (tuned on your rig: 4)")
    ap.add_argument("--alpha", type=float, default=1000.0, help="VMD bandwidth penalty (tuned: 1000)")
    ap.add_argument("--nmodes", type=int, default=2, help="top-kurtosis modes summed (tuned: 2)")
    ap.add_argument("--fault-db", type=float, default=None, help="fixed envelope threshold in dB")
    ap.add_argument("--window", type=int, default=1, help="start window (1-based)")
    ap.add_argument("--save-pages", default=None, help="folder: save the 11 pages as PNG and exit")
    ap.add_argument("--scan", action="store_true", help="print the verdict of every window and exit")
    ap.add_argument("--summary-png", action="store_true", help="(--mafaulda) also save a summary picture")
    return ap.parse_args()


def main():
    a = build_args()
    if a.mafaulda:
        run_mafaulda(a)
        return
    if not a.file or not os.path.isfile(a.file):
        sys.exit("Give --file (an existing Excel or CSV file) or --mafaulda FOLDER.")
    ctx = dict(args=a, win=0)
    if a.file.lower().endswith(".csv"):                              # ---- MaFaulDa file
        s, fs, fr = load_mafaulda(a.file, a.sensor)
        F, known, n = mf_bearing(fr)
        wins = mf_windows(s, fs)
        ctx.update(fr_how="measured from the tachometer (column 1)",
                   bearing_how="MaFaulDa bearing: FTF 0.375, BSF 1.871, BPFO 2.998, BPFI 5.002 x fr")
        if a.reference:
            refs = ([os.path.join(a.reference, f) for f in os.listdir(a.reference) if f.lower().endswith(".csv")]
                    if os.path.isdir(a.reference) else [a.reference])
            if len(refs) > K_REF:
                refs = nearest_normals(refs, fr, exclude=a.file)      # the normal files closest in shaft speed
            print(f"Calibrating on {len(refs)} normal file(s): " + ", ".join(os.path.basename(r) for r in refs))
            thr, stats, _ = mf_reference(refs, a)
        else:
            sys.exit("MaFaulDa needs --reference (a normal CSV file or the normal folder).")
        label = a.label or os.path.relpath(a.file)
    else:                                                            # ---- your rig (Excel)
        s, fs = load_excel(a.file)
        F, known, n = rig_bearing(s, fs, a)
        L = int(RIG_WIN_S * fs)
        wins = [s[i * L:(i + 1) * L] for i in range(len(s) // L)]
        ctx.update(fr_how="the 15-40 Hz peak with the largest A(fr)+A(2fr)+A(3fr)",
                   bearing_how=f"cage frequency {F['FTF']:.2f} Hz measured; BPFO = n FTF, BPFI = n (fr - FTF)")
        if a.reference:
            rs, rfs = load_excel(a.reference)
            print("Calibrating on the Healthy reference (about a minute) ...")
            thr, stats = calibrate([(rs[i * L:(i + 1) * L], F["fr"]) for i in range(len(rs) // L)], rfs,
                                   lambda fr: F, known, a, lambda _F: 450.0)
        else:
            thr, stats = RIG_DEFAULT_DB, ENT_DEFAULT_STATS
        label = a.label or os.path.basename(a.file)
    if a.fault_db is not None:
        thr = a.fault_db
    ctx.update(fs=fs, F=F, known=known, n=n, thr=thr, ent_stats=stats, label=label, nwin=len(wins),
               fmax=fmax_for(F) if a.file.lower().endswith(".csv") else 450.0)
    win_s = len(wins[0]) / fs
    print(f"{label}: Fs used {fs} Hz, {len(wins)} windows of {win_s:g} s, shaft {F['fr']:.2f} Hz. "
          f"Envelope threshold {thr:.2f} dB; entropy range {stats['source']}.")

    cache = {}
    def get(w):
        if w not in cache:
            cache[w] = analyze(wins[w], w * win_s, ctx)
        return cache[w]

    if a.scan:
        print(f"{'win':>4} {'time':>8} {'strongest':>10} {'dB':>6} {'envelope':>14} {'entropy':>8}   final")
        for w in range(len(wins)):
            R = get(w); kn = {k: v for k, v in R["ev"].items() if known.get(k, False)}; top = max(kn, key=kn.get)
            print(f"{w + 1:>4} {w * win_s:>6.0f} s {top:>10} {kn[top]:>6.1f} {R['env_verdict']:>14} {R['ent']['verdict']:>8}   {R['final']}")
        return
    w0 = min(max(a.window, 1), len(wins)) - 1
    if a.save_pages:
        os.makedirs(a.save_pages, exist_ok=True); ctx["win"] = w0
        R = get(w0); fig = plt.figure(figsize=(14, 8))
        for i in range(NPAGE):
            draw_page(fig, i, R, ctx); fig.savefig(os.path.join(a.save_pages, f"page_{i + 1:02d}.png"), dpi=90)
        print(f"Saved {NPAGE} pages to {a.save_pages}  ->  {R['final']}")
        return

    state = {"page": 0, "win": w0}
    fig = plt.figure(figsize=(14, 8)); fig.canvas.manager.set_window_title("Bearing fault detection - VMD first")
    btns = {}

    def show():
        ctx["win"] = state["win"]
        if state["win"] not in cache:
            print(f"Computing window {state['win'] + 1} of {len(wins)} ...")
        draw_page(fig, state["page"], get(state["win"]), ctx)
        bb, bn = fig.add_axes([0.40, 0.012, 0.08, 0.04]), fig.add_axes([0.52, 0.012, 0.08, 0.04])
        btns["b"], btns["n"] = Button(bb, "< Back"), Button(bn, "Next >")
        btns["b"].on_clicked(lambda e: go(-1)); btns["n"].on_clicked(lambda e: go(1))
        fig.canvas.draw_idle()

    def go(d=0, page=None, win=0):
        state["page"] = page % NPAGE if page is not None else (state["page"] + d) % NPAGE
        state["win"] = min(max(state["win"] + win, 0), len(wins) - 1)
        show()

    keymap = {str(i + 1): i for i in range(9)}; keymap.update({"0": 9, "-": 10})

    def on_key(e):
        if e.key in ("right", "n"): go(1)
        elif e.key in ("left", "p"): go(-1)
        elif e.key == "up": go(win=1)
        elif e.key == "down": go(win=-1)
        elif e.key in keymap: go(page=keymap[e.key])
        elif e.key == "s":
            name = f"page_{state['page'] + 1:02d}_window_{state['win'] + 1:02d}.png"; fig.savefig(name, dpi=120); print("saved", name)
        elif e.key == "q": plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()


if __name__ == "__main__":
    main()
