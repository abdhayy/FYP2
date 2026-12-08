"""
BEARING FAULT DETECTION - VMD FIRST, THEN ENVELOPE   (11 pages, 1 page = 1 result, in process order)
=====================================================================================================
Reads one of your Excel recordings and shows ONE 10 s window, one result per page:

  PAGE  1  Raw vibration signal (time)             PAGE  7  Envelope spectrum + fault lines (frequency)
  PAGE  2  FFT spectrum + shaft speed (frequency)  PAGE  8  Line strength in dB + verdict (decision)
  PAGE  3  Bearing fault frequencies (calculation) PAGE  9  Seven entropies vs Healthy range (calculation)
  PAGE  4  VMD modes (time + frequency)            PAGE 10  Entropy z-score verdict (decision)
  PAGE  5  Mode selection by envelope kurtosis     PAGE 11  Final condition (decision)
  PAGE  6  Hilbert envelope of the selected modes (time)

ORDER OF THE METHOD (as in the literature): VMD first -> pick the modes with the highest envelope kurtosis ->
Hilbert envelope -> envelope spectrum -> fault lines in dB -> verdict.  VMD settings K = 4, alpha = 1000, 2 modes
summed were tuned on 8 Healthy + 8 Faulty1 windows (see the chat); entropy is kept as the second opinion.

REQUIRES  plot_dataset_time_fft_entropy_bearing_23nov26.py in the SAME folder (its VMD, entropy and line functions are
reused).  Needs numpy, scipy, pandas, openpyxl, matplotlib (already installed if the 23nov26 script runs).

RUN (Faulty example; the Healthy file is the reference that sets the thresholds)
  python bearing_vmd_first_pages_29nov26.py --file Vibration_Dataset_Faulty1_2000Hz.xlsx --label Faulty ^
         --reference Vibration_Dataset_Healthy_2000Hz.xlsx --balls 8
  (on Linux/Mac use \\ instead of ^ at the end of the line)

KEYS   right / left arrow (or the Next / Back buttons) = next / previous page      1-9, 0, - = jump to page 1-11
       up / down arrow = next / previous 10 s window       s = save the current page as PNG       q = quit
OPTIONS  --window N     start at window N (1-30)           --save-pages FOLDER   save all 11 pages as PNG, no screen
         --scan         print the verdict of every window in the console (no plots)
         --k 4 --alpha 1000 --nmodes 2    VMD settings    --fault-db X   fixed envelope threshold in dB
"""
import argparse, os, sys, time, warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_NEED = "plot_dataset_time_fft_entropy_bearing_23nov26(1)"
import glob, importlib.util
# finds the 23nov26 file even if the download renamed it, e.g. "...23nov26 (1).py" or "...23nov26(1).py"
_cands = sorted(glob.glob(os.path.join(HERE, _NEED + "*.py")), key=len)
if not _cands:
    found = sorted(f for f in os.listdir(HERE) if f.endswith(".py"))
    sys.exit(f"ERROR: {_NEED}.py is not in this folder:\n  {HERE}\n"
             f"Python files found here: {', '.join(found) or 'none'}\n"
             f"Copy {_NEED}.py (from the chat) into this folder. An older version such as 10nov26 will NOT work.")
try:
    _spec = importlib.util.spec_from_file_location(_NEED, _cands[0])
    B = importlib.util.module_from_spec(_spec)
    sys.modules[_NEED] = B
    _spec.loader.exec_module(B)
except Exception as e:
    sys.exit(f"ERROR: {os.path.basename(_cands[0])} was found but could not be loaded: {e}\n"
             "If it names a missing package, install it with:  pip install numpy scipy pandas openpyxl matplotlib")

import matplotlib
if "--save-pages" in sys.argv or "--scan" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

WIN_S = 10.0                       # seconds per analysis window
DEFAULT_DB = 7.0                   # envelope threshold if no --reference is given (Healthy max was 5.7 dB)
FAULT_COL = {"FTF": "#2e7d32", "BPFO": "#1f6fb5", "BPFI": "#d62728", "BSF": "#8e44ad"}
DOM = {"TIME": "#2a6fb0", "FREQUENCY": "#d9622b", "TIME + FREQUENCY": "#7a4fb0", "CALCULATION": "#b58a00", "DECISION": "#2e7d32"}
PAGES = [
    ("Raw vibration signal", "TIME"), ("FFT spectrum and shaft speed", "FREQUENCY"),
    ("Bearing fault frequencies", "CALCULATION"), ("VMD modes", "TIME + FREQUENCY"),
    ("Mode selection (envelope kurtosis)", "DECISION"), ("Hilbert envelope", "TIME"),
    ("Envelope spectrum and fault lines", "FREQUENCY"), ("Line strength (dB) and verdict", "DECISION"),
    ("Seven entropies", "CALCULATION"), ("Entropy z-score verdict", "DECISION"), ("Final condition", "DECISION")]
NPAGE = len(PAGES)


# ============================== calculations ==============================
def envelope_of(sig):
    return np.abs(hilbert(sig - sig.mean()))


def vmd_pick(x, fs, K, alpha, nmodes):
    """VMD first. Returns modes, centre freqs (Hz), envelope kurtosis per mode, chosen mode indices, summed signal."""
    modes, om, _ = B.vmd_decompose(x, K, alpha=alpha)
    cf = om * fs
    ek = np.array([float(kurtosis(envelope_of(u), fisher=False)) for u in modes])
    chosen = np.argsort(-ek)[:nmodes]
    return modes, cf, ek, chosen, modes[chosen].sum(axis=0)


def evidence_from_signal(sig, fs, F, known):
    """Envelope spectrum of `sig` and the evidence (mean of the 2 strongest lines, dB) of every fault."""
    e = envelope_of(sig)
    f, a = B.welch_amplitude_spectrum(e - e.mean(), fs, n_seg=3)
    lines = B.fault_lines(F)
    snr = {k: [(n, fl, B.line_snr_db(f, a, fl)) for n, fl in v] for k, v in lines.items()}
    ev = {k: float(np.mean(sorted([s for _, _, s in v], reverse=True)[:2])) for k, v in snr.items()}
    return e, f, a, snr, ev


def envelope_verdict(ev, known, thr):
    cand = {k: v for k, v in ev.items() if known.get(k, False)}
    top = max(cand, key=cand.get)
    return (f"{top} FAULTY", top) if cand[top] >= thr else ("HEALTHY", None)


def analyze(window, t0, ctx):
    """Everything the 11 pages show for ONE window."""
    fs, F, known, a = ctx["fs"], ctx["F"], ctx["known"], ctx["args"]
    x = np.asarray(window, float)
    x = x[: len(x) // 2 * 2]
    R = dict(x=x, t0=t0, fs=fs)
    R["lp"] = sosfiltfilt(butter(6, 150 / (fs / 2), output="sos"), x - x.mean())
    R["fft"] = B.welch_amplitude_spectrum(x, fs, 6)
    R["modes"], R["cf"], R["ek"], R["chosen"], R["sig"] = vmd_pick(x, fs, a.k, a.alpha, a.nmodes)
    R["env"], R["fq"], R["aq"], R["snr"], R["ev"] = evidence_from_signal(R["sig"], fs, F, known)
    R["thr"] = ctx["thr"]
    R["env_verdict"], R["env_fault"] = envelope_verdict(R["ev"], known, ctx["thr"])
    ent = B.analyze_entropy_window(x, fs, ctx["ent_stats"], B.ANALYSIS_FS, t0)
    R["ent"] = ent
    ent_v = ent["verdict"]
    if ent_v == "FAULTY" and R["env_fault"]:
        R["final"], R["final_col"] = f"FAULTY - {R['env_fault']}", "#b71c1c"
    elif ent_v == "HEALTHY" and R["env_fault"] is None:
        R["final"], R["final_col"] = "HEALTHY", "#2e7d32"
    else:
        R["final"], R["final_col"] = f"CHECK  (entropy: {ent_v}, envelope: {R['env_verdict']})", "#e65100"
    return R


def calibrate(ref_data, fs, F, known, a):
    """Thresholds from the Healthy reference: envelope = highest Healthy evidence + 1 dB (all known faults),
    entropy = mean/std of the seven entropies over the Healthy windows."""
    stream = ref_data.T.reshape(-1)
    stream = stream - np.median(stream)
    L = int(WIN_S * fs)
    best = 0.0
    for i in range(len(stream) // L):
        w = stream[i * L:(i + 1) * L]
        _, _, _, _, sig = vmd_pick(w, fs, a.k, a.alpha, a.nmodes)
        ev = evidence_from_signal(sig, fs, F, known)[4]
        best = max(best, max(v for k, v in ev.items() if known.get(k, False)))
    stats = B.calibrate_entropy_reference(ref_data, fs)
    return best + 1.0, stats


# ============================== drawing ==============================
def style(ax, xl, yl, title=None):
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    if title: ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)


def draw_page(fig, i, R, ctx):
    fig.clf()
    fs, F, known = R["fs"], ctx["F"], ctx["known"]
    title, dom = PAGES[i]
    fig.text(0.02, 0.965, f"PAGE {i + 1} of {NPAGE}:  {title}", fontsize=17, fontweight="bold", va="center")
    fig.text(0.98, 0.965, "Domain: " + dom, fontsize=12, fontweight="bold", color=DOM[dom], ha="right", va="center")
    fig.text(0.02, 0.928, f"{ctx['label']}   |   window {ctx['win'] + 1} of {ctx['nwin']}   |   "
             f"{R['t0']:.0f}-{R['t0'] + len(R['x']) / fs:.0f} s of the recording", fontsize=10.5, color="dimgray", va="center")
    ax = fig.add_axes([0.08, 0.22, 0.88, 0.64])
    t = np.arange(len(R["x"])) / fs
    note = ""

    if i == 0:                                                  # raw time
        ax.plot(t, R["x"] - R["x"].mean(), lw=0.5, color="#9bb7d4", label="raw (mean removed)")
        ax.plot(t, R["lp"], lw=1.0, color="#1f4e8c", label="smoothed (low-pass 150 Hz, zero phase)")
        style(ax, "Time in window (s)", "Acceleration (g)"); ax.legend(loc="upper right")
        note = f"RMS = {np.std(R['x']):.4f} g    peak-to-peak = {np.ptp(R['x']):.4f} g    {len(R['x'])} samples at Fs = {fs} Hz"

    elif i == 1:                                                # FFT + fr
        f, a = R["fft"]; m = f <= 300
        ax.plot(f[m], a[m], color="#d9622b", lw=1.0)
        for k in (1, 2, 3):
            ax.axvline(k * F["fr"], color="k", ls="--", lw=0.9)
            ax.text(k * F["fr"], ax.get_ylim()[1] * 0.95, f" {k}x fr", fontsize=9, va="top")
        style(ax, "Frequency (Hz)", "Amplitude (g)"); ax.set_yscale("log")
        note = f"Shaft speed fr = {F['fr']:.2f} Hz ({F['fr'] * 60:.0f} rpm): the 15-40 Hz peak with the largest A(c)+A(2c)+A(3c)"

    elif i == 2:                                                # bearing frequencies
        f, a = R["fft"]; m = f <= 200
        ax.plot(f[m], a[m], color="#bbbbbb", lw=0.9)
        for k, v in (("FTF", F["FTF"]), ("BPFO", F["BPFO"]), ("BPFI", F["BPFI"]), ("BSF", 2 * F["BSF"])):
            ax.axvline(v, color=FAULT_COL[k], lw=2)
            ax.text(v, ax.get_ylim()[1] * 0.9, f" {k if k != 'BSF' else '2xBSF'}\n {v:.1f} Hz", color=FAULT_COL[k],
                    fontsize=10, va="top", fontweight="bold")
        style(ax, "Frequency (Hz)", "Amplitude (g)"); ax.set_yscale("log")
        note = (f"FTF = fr/2 (1-r) = {F['FTF']:.2f} Hz    BPFO = n FTF = {F['BPFO']:.1f} Hz    BPFI = n (fr-FTF) = {F['BPFI']:.1f} Hz    "
                f"2 BSF = {2 * F['BSF']:.1f} Hz     (n = {ctx['n']} balls; BPFO/BPFI used for the verdict only if --balls is given)")

    elif i == 3:                                                # VMD modes
        fig.delaxes(ax); K = len(R["modes"])
        h = 0.62 / K
        for k in range(K):
            y0 = 0.80 - (k + 1) * h + 0.02
            a1 = fig.add_axes([0.07, y0, 0.40, h * 0.82]); a2 = fig.add_axes([0.56, y0, 0.40, h * 0.82])
            u = R["modes"][k]; sel = k in R["chosen"]
            a1.plot(t[:int(1.0 * fs)], u[:int(1.0 * fs)], lw=0.7, color="#7a4fb0")
            f, a = B.welch_amplitude_spectrum(u, fs, 6)
            a2.plot(f, a, lw=0.9, color="#7a4fb0"); a2.axvline(R["cf"][k], color="r", lw=0.8, ls="--")
            a1.set_ylabel(f"Mode {k + 1}", fontsize=9, color="#b71c1c" if sel else "k", fontweight="bold" if sel else None)
            a2.text(0.99, 0.8, f"centre {R['cf'][k]:.0f} Hz", transform=a2.transAxes, ha="right", fontsize=9)
            for q in (a1, a2):
                q.grid(alpha=0.3); q.tick_params(labelsize=8)
            if k < K - 1: a1.set_xticklabels([]); a2.set_xticklabels([])
        a1.set_xlabel("Time (s) - first 1 s"); a2.set_xlabel("Frequency (Hz)")
        fig.text(0.07, 0.855, "Time domain of each mode", fontsize=11, fontweight="bold")
        fig.text(0.56, 0.855, "Frequency domain of each mode", fontsize=11, fontweight="bold")
        note = f"VMD: K = {ctx['args'].k} modes, alpha = {ctx['args'].alpha:g}.  Red = the modes chosen on the next page."

    elif i == 4:                                                # mode selection
        K = len(R["ek"]); cols = ["#d62728" if k in R["chosen"] else "#9aa5b1" for k in range(K)]
        ax.bar(range(K), R["ek"], color=cols)
        ax.set_xticks(range(K)); ax.set_xticklabels([f"Mode {k + 1}\n{R['cf'][k]:.0f} Hz" for k in range(K)])
        ax.axhline(3, color="k", ls=":", lw=1); ax.text(-0.45, 3, "kurtosis 3 (Gaussian)", va="bottom", ha="left", fontsize=9)
        style(ax, "VMD mode (centre frequency)", "Envelope kurtosis")
        note = (f"The {ctx['args'].nmodes} modes with the highest envelope kurtosis (red) are summed. The choice does NOT use the fault lines. "
                f"Chosen: " + ", ".join(f"mode {k + 1} ({R['cf'][k]:.0f} Hz)" for k in sorted(R["chosen"])))

    elif i == 5:                                                # envelope
        s = slice(0, int(1.0 * fs)); d = R["sig"] - R["sig"].mean()
        ax.plot(t[s], d[s], lw=0.6, color="#9bb7d4", label="selected signal (sum of chosen modes)")
        ax.plot(t[s], R["env"][s], lw=1.4, color="#c0392b", label="Hilbert envelope e(t)")
        style(ax, "Time in window (s) - first 1 s", "Acceleration (g)"); ax.legend(loc="upper right")
        note = "e(t) = | x + j H{x} | = sqrt( x^2 + H{x}^2 )    (H = Hilbert transform; the mean is removed before the spectrum)"

    elif i == 6:                                                # envelope spectrum
        m = R["fq"] <= 200
        ax.plot(R["fq"][m], R["aq"][m], color="#555", lw=1.0)
        ymax = R["aq"][m & (R["fq"] > 3)].max() * 1.15
        ax.set_ylim(0, ymax)
        for k, lines in R["snr"].items():
            for n_, fl, s_ in lines:
                ax.axvline(fl, color=FAULT_COL[k], lw=1.2, alpha=0.8)
                ax.text(fl, ymax * (0.97 - 0.07 * list(R["snr"]).index(k)), f"{n_}", color=FAULT_COL[k], fontsize=7.5, rotation=90, va="top", ha="right")
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0], [0], color=c, lw=2, label=k) for k, c in FAULT_COL.items()], loc="upper right")
        style(ax, "Frequency (Hz)", "Envelope amplitude (g)")
        note = "Welch spectrum of the envelope (Hann, 50 % overlap, 3 segments). Each coloured line is one fault line from page 3 (FTF 1-4x, BPFO 1-4x, BPFI +/- fr, 2BSF +/- FTF)."

    elif i == 7:                                                # dB + verdict
        names = list(R["ev"]); vals = [R["ev"][k] for k in names]
        cols = [FAULT_COL[k] if known.get(k, False) else "#cccccc" for k in names]
        ax.bar(names, vals, color=cols)
        ax.axhline(R["thr"], color="k", ls="--", lw=1.6); ax.text(-0.45, R["thr"], f"threshold {R['thr']:.2f} dB", va="bottom", ha="left", fontsize=10)
        for j, v in enumerate(vals): ax.text(j, v, f"{v:.1f}", ha="center", va="bottom", fontsize=10)
        style(ax, "Fault", "Line strength (dB above the noise floor)"); ax.set_ylim(0, max(max(vals), R["thr"]) * 1.3 + 1)
        col = "#b71c1c" if R["env_fault"] else "#2e7d32"
        ax.text(0.01, 0.95, "ENVELOPE VERDICT:  " + R["env_verdict"], transform=ax.transAxes, fontsize=17, fontweight="bold", color=col, va="top")
        note = ("SNR(dB) = 20 log10( peak within +/-0.6 Hz / median within +/-15 Hz excluding +/-1.5 Hz ); evidence = mean of the 2 strongest lines.  "
                "Grey bars = fault not used for the verdict (ball count not given).")

    elif i == 8:                                                # entropies
        fig.delaxes(ax); keys = B.ENT_KEYS; st = ctx["ent_stats"]
        for j, k in enumerate(keys):
            a_ = fig.add_axes([0.06 + (j % 4) * 0.235, 0.58 - (j // 4) * 0.30, 0.19, 0.22])
            mu, sd = st["mean"][k], st["std"][k]; v = R["ent"]["vals"][k]
            a_.axhspan(mu - 3 * sd, mu + 3 * sd, color="#c8e6c9"); a_.axhline(mu, color="#2e7d32", lw=1)
            lo, hi = min(v, mu - 3 * sd), max(v, mu + 3 * sd); pad = (hi - lo) * 0.25 + 1e-9
            a_.set_ylim(lo - pad, hi + pad)
            rel = k in B.ENT_RELIABLE; out = abs(R["ent"]["z"][k]) >= B.ENT_Z_CLEAR
            a_.plot([0], [v], "o", ms=11, color="#d62728" if out else "#1f4e8c")
            a_.set_xticks([]); a_.set_xlim(-1, 1); a_.tick_params(labelsize=8)
            a_.set_title(k + ("  (reliable)" if rel else ""), fontsize=10.5, fontweight="bold" if rel else None)
            a_.text(0.5, 0.04, f"value {v:.3f}", transform=a_.transAxes, ha="center", fontsize=8.5)
        fig.text(0.06, 0.865, "Green band = Healthy mean +/- 3 std.  Dot outside the band (red) = clear change.", fontsize=11)
        note = "Lower entropy = more regular signal.  Computed on the whole 10 s window decimated to 500 Hz.  Reliable = tested best (Dispersion, Fuzzy)."

    elif i == 9:                                                # z-score verdict
        keys = B.ENT_KEYS; z = [R["ent"]["z"][k] for k in keys]
        cols = ["#d62728" if abs(v) >= B.ENT_Z_CLEAR else "#9aa5b1" for v in z]
        ax.bar(range(len(keys)), z, color=cols)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([k + ("\n(reliable)" if k in B.ENT_RELIABLE else "") for k in keys])
        for s in (-3, 3): ax.axhline(s, color="k", ls="--", lw=1)
        zmax = max(6.0, max(abs(v) for v in z) * 1.15); ax.set_ylim(-zmax, zmax)
        style(ax, "Entropy", "z = (value - Healthy mean) / Healthy std")
        col = "#b71c1c" if R["ent"]["verdict"] == "FAULTY" else "#2e7d32"
        ax.text(0.01, 0.95, "ENTROPY VERDICT:  " + R["ent"]["verdict"], transform=ax.transAxes, fontsize=17, fontweight="bold", color=col, va="top")
        note = "FAULTY when Dispersion z <= -3 AND Fuzzy z <= -3.  Entropy says THAT a fault exists, not WHICH one.  Cut-offs: " + ctx["ent_stats"]["source"]

    else:                                                       # final
        ax.axis("off")
        ax.text(0.5, 0.80, R["final"], ha="center", va="center", fontsize=30, fontweight="bold", color=R["final_col"], transform=ax.transAxes)
        rows = [("Envelope verdict (page 8)", R["env_verdict"]), ("Entropy verdict (page 10)", R["ent"]["verdict"]),
                ("Strongest fault evidence", max((k for k in R["ev"] if known.get(k, False)), key=lambda k: R["ev"][k]) +
                 f"  {max(v for k, v in R['ev'].items() if known.get(k, False)):.1f} dB  (threshold {R['thr']:.2f} dB)"),
                ("Selected VMD modes", ", ".join(f"{R['cf'][k]:.0f} Hz" for k in sorted(R["chosen"])))]
        for j, (a_, b_) in enumerate(rows):
            ax.text(0.12, 0.55 - j * 0.1, a_ + ":", fontsize=14, fontweight="bold", transform=ax.transAxes)
            ax.text(0.50, 0.55 - j * 0.1, b_, fontsize=14, transform=ax.transAxes)
        note = ("Entropy answers THAT a fault exists; the envelope lines answer WHICH.  Both faulty = FAULTY + fault name, both healthy = HEALTHY, "
                "otherwise CHECK.  Only the cage fault (FTF) is present in the four recordings.")
    fig.text(0.02, 0.075, note, fontsize=9.5, color="#333", va="center", wrap=True)
    return fig


# ============================== program ==============================
def build_args():
    ap = argparse.ArgumentParser(description="Bearing fault detection: VMD first, then envelope. 11 pages, 1 page = 1 result.")
    ap.add_argument("--file", default=B.DATASET_FILE, help="Excel recording to analyse")
    ap.add_argument("--label", default="Unlabelled", help="name shown on the pages (e.g. Faulty)")
    ap.add_argument("--reference", default=None, help="Healthy Excel file that sets the envelope and entropy thresholds")
    ap.add_argument("--balls", type=int, default=None, help="number of balls (needed for BPFO/BPFI in the verdict)")
    ap.add_argument("--fr", type=float, default=None, help="shaft speed in Hz (default: estimated)")
    ap.add_argument("--ftf", type=float, default=None, help="cage frequency in Hz (default 9.52)")
    ap.add_argument("--ball-d", type=float, default=None); ap.add_argument("--pitch-d", type=float, default=None)
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--k", type=int, default=4, help="VMD modes (tuned: 4)")
    ap.add_argument("--alpha", type=float, default=1000.0, help="VMD bandwidth penalty (tuned: 1000)")
    ap.add_argument("--nmodes", type=int, default=2, help="how many top-kurtosis modes to sum (tuned: 2)")
    ap.add_argument("--fault-db", type=float, default=None, help="fixed envelope threshold in dB (overrides the reference)")
    ap.add_argument("--window", type=int, default=1, help="start at this 10 s window (1-based)")
    ap.add_argument("--save-pages", default=None, help="folder: save all 11 pages as PNG and exit")
    ap.add_argument("--scan", action="store_true", help="print the verdict of every window and exit")
    return ap.parse_args()


def main():
    a = build_args()
    if not os.path.isfile(a.file):
        sys.exit(f"ERROR: cannot find {a.file}. Run from the folder that holds the Excel files, or give the full path.")
    _, fs, _, data = B.load_dataset(a.file)
    stream = data.T.reshape(-1); stream = stream - np.median(stream)
    L = int(WIN_S * fs); nwin = len(stream) // L
    F, known, n, how = B.resolve_bearing_params(a, stream, fs)
    print(f"File {a.file}: Fs = {fs} Hz, {nwin} windows of {WIN_S:g} s.   fr = {F['fr']:.2f} Hz.   {how}")
    ctx = dict(fs=fs, F=F, known=known, n=n, args=a, label=a.label, nwin=nwin, win=0)
    if a.reference:
        if not os.path.isfile(a.reference):
            sys.exit(f"ERROR: cannot find the reference file {a.reference}")
        _, fs_r, _, ref = B.load_dataset(a.reference)
        print("Calibrating thresholds on the Healthy reference (about a minute)...")
        thr, stats = calibrate(ref, fs_r, F, known, a)
        print(f"  envelope threshold = highest Healthy evidence + 1 dB = {thr:.2f} dB;  entropy range from {stats['source']}")
    else:
        thr, stats = DEFAULT_DB, B.ENT_DEFAULT_STATS
        print(f"No --reference: envelope threshold {thr:g} dB, entropy range {stats['source']}")
    if a.fault_db is not None:
        thr = a.fault_db
    ctx["thr"], ctx["ent_stats"] = thr, stats

    cache = {}
    def get(w):
        if w not in cache:
            cache[w] = analyze(stream[w * L:(w + 1) * L], w * WIN_S, ctx)
        return cache[w]

    if a.scan:
        print(f"{'win':>4} {'time':>9} {'strongest':>14} {'dB':>6} {'envelope':>14} {'entropy':>8}   final")
        for w in range(nwin):
            R = get(w); kn = {k: v for k, v in R["ev"].items() if known.get(k, False)}; top = max(kn, key=kn.get)
            print(f"{w + 1:>4} {w * WIN_S:>6.0f} s  {top:>14} {kn[top]:>6.1f} {R['env_verdict']:>14} {R['ent']['verdict']:>8}   {R['final']}")
        return
    w0 = min(max(a.window, 1), nwin) - 1
    if a.save_pages:
        os.makedirs(a.save_pages, exist_ok=True); ctx["win"] = w0
        R = get(w0); fig = plt.figure(figsize=(14, 8))
        for i in range(NPAGE):
            draw_page(fig, i, R, ctx); p = os.path.join(a.save_pages, f"page_{i + 1:02d}.png"); fig.savefig(p, dpi=90)
        print(f"Saved {NPAGE} pages to {a.save_pages}  ->  {R['final']}")
        return

    state = {"page": 0, "win": w0}
    fig = plt.figure(figsize=(14, 8)); fig.canvas.manager.set_window_title("Bearing fault detection - VMD first")
    btns = {}

    def show():
        ctx["win"] = state["win"]
        if state["win"] not in cache: print("Computing window %d of %d ..." % (state["win"] + 1, nwin))
        R = get(state["win"])
        draw_page(fig, state["page"], R, ctx)
        bax_b = fig.add_axes([0.40, 0.012, 0.08, 0.04]); bax_n = fig.add_axes([0.52, 0.012, 0.08, 0.04])
        btns["b"], btns["n"] = Button(bax_b, "< Back"), Button(bax_n, "Next >")
        btns["b"].on_clicked(lambda e: go(-1)); btns["n"].on_clicked(lambda e: go(1))
        fig.canvas.draw_idle()

    def go(d=0, page=None, win=0):
        if page is not None: state["page"] = page % NPAGE
        else: state["page"] = (state["page"] + d) % NPAGE
        state["win"] = min(max(state["win"] + win, 0), nwin - 1); show()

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
