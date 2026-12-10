"""
VMD + envelope: healthy vs faulty, with the bearing fault lines (FTF, BSF, 2xBSF, BPFO, BPFI).

Steps for each file
  1. read the column (default "axial") and the tachometer, skip the all-zero first row
  2. shaft speed from the tachometer (falls back to the number in the file name)
  3. decimate to 10 kHz (anti-alias filter), keep the whole 5 s
  4. VMD with K = 6, alpha = 1000  ->  6 modes
  5. Hilbert envelope of every mode; the mode with the highest envelope kurtosis is the fault band
  6. envelope spectrum (FFT of the envelope) with the fault lines; each line strength in dB above
     the local background (median of +/- 15 Hz around it)

Usage (PowerShell, in the FYP2 folder; the two data files in the same folder):
    python plot_envelope_healthy_vs_fault.py
    python plot_envelope_healthy_vs_fault.py --healthy 12.288_with_time.xlsx --fault 13.1072withtime.csv
    python plot_envelope_healthy_vs_fault.py --column radial --fmax 400 --no-show

Output: envelope_plots/envelope_healthy_vs_fault.png   (main comparison)
        envelope_plots/envelope_all_modes.png          (envelope spectrum of all 6 modes, both files)
        envelope_plots/envelope_lines.csv              (dB of every fault line)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import decimate, hilbert
from scipy.stats import kurtosis

import vmd_entropy_fault_study as S          # vmd_decompose, line_snr_db, tach_speed, FACTORS

FS = 10000
LINES = {"FTF": (S.FACTORS["FTF"], "#2e7d32"), "BSF": (S.FACTORS["BSF"], "#8e44ad"),
         "2xBSF": (2 * S.FACTORS["BSF"], "#c2185b"), "BPFO": (S.FACTORS["BPFO"], "#1f6fb5"),
         "BPFI": (S.FACTORS["BPFI"], "#d62728")}
OUT = "envelope_plots"


def load(path, column):
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    for need in (column, "time"):
        if need not in cols:
            raise SystemExit(f"{path}: no column '{need}' (found {list(df.columns)})")
    if np.allclose(df.iloc[0].to_numpy(float), 0):                       # all-zero start row
        df = df.iloc[1:]
    t = df[cols["time"]].to_numpy(float)
    x = df[cols[column]].to_numpy(float)
    fs_raw = 1.0 / np.median(np.diff(t))
    m = re.search(r"(\d+(?:\.\d+)?)", os.path.basename(path))
    hint = float(m.group(1)) if m else float("nan")
    fr = float("nan")
    for tc in ("tacho", "tach", "tachometer"):
        if tc in cols:
            fr = S.tach_speed(df[cols[tc]].to_numpy(float), fs_raw)
    if not np.isfinite(fr) or (np.isfinite(hint) and abs(fr - hint) > 0.05 * hint):
        fr = hint
    q = int(round(fs_raw / FS))
    x = x - x.mean()
    x = decimate(x, q) if q > 1 else x
    return x, fr, fs_raw


def env_spectrum(e, fs):
    e = e - e.mean()
    w = np.hanning(len(e))
    a = np.abs(np.fft.rfft(e * w)) / len(e) / w.mean()
    a[1:-1] *= 2
    return np.fft.rfftfreq(len(e), 1 / fs), a


def analyse(path, label, a):
    x, fr, fs_raw = load(path, a.column)
    print(f"{label}: {os.path.basename(path)}  fs {fs_raw:,.0f} Hz -> {FS} Hz, shaft {fr:.3f} Hz; VMD K={a.k} alpha={a.alpha:g} ...")
    modes, om = S.vmd_decompose(x, a.k, alpha=a.alpha)
    envs = [np.abs(hilbert(u - u.mean())) for u in modes]
    ek = np.array([kurtosis(e, fisher=False) for e in envs])
    best = int(np.argmax(ek))
    spectra = [env_spectrum(e, FS) for e in envs]
    f, amp = spectra[best]
    db = {n: S.line_snr_db(f, amp, fac * fr) for n, (fac, _) in LINES.items()}
    print(f"   mode centres (Hz): {np.round(om * FS).astype(int).tolist()}")
    print(f"   envelope kurtosis: {np.round(ek, 1).tolist()}  -> mode {best + 1} ({om[best] * FS:.0f} Hz)")
    print("   line strength (dB): " + ", ".join(f"{n} {v:.1f}" for n, v in db.items()))
    return {"label": label, "file": os.path.basename(path), "x": x, "fr": fr, "modes": modes, "om": om,
            "envs": envs, "ek": ek, "best": best, "spectra": spectra, "db": db}


def draw_lines(ax, fr, top, db=None, fmax=300):
    for h in range(1, int(fmax // fr) + 1):                                # shaft harmonics
        ax.axvline(h * fr, color="0.75", ls=":", lw=0.7, zorder=0)
    for i, (n, (fac, c)) in enumerate(LINES.items()):
        f0 = fac * fr
        if f0 > fmax:
            continue
        ax.axvline(f0, color=c, lw=1.3, alpha=0.85)
        txt = n if db is None else f"{n}\n{db[n]:.1f} dB"
        ax.text(f0, top * (0.98 - 0.13 * (i % 2)), txt, color=c, fontsize=8, ha="center", va="top",
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))


def main_figure(H, F, a):
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.5, 1], hspace=0.45, wspace=0.15,
                          left=0.06, right=0.98, top=0.90, bottom=0.06)
    fig.suptitle(f"VMD (K = {a.k}, alpha = {a.alpha:g}) + envelope  |  {a.column}  |  healthy vs ball fault",
                 fontsize=14, fontweight="bold")
    fig.text(0.5, 0.935, "Mode = the VMD mode with the highest envelope kurtosis (most impulsive). "
             "Lines: FTF cage, BSF / 2xBSF ball, BPFO outer race, BPFI inner race; grey dotted = shaft harmonics.",
             ha="center", fontsize=9.5, style="italic")
    tops = []
    for R in (H, F):
        f, amp = R["spectra"][R["best"]]
        tops.append(amp[(f > 2) & (f <= a.fmax)].max())
    top = max(tops) * 1.35
    n = int(a.zoom * FS)
    ylim = 1.1 * max(max(np.abs(R["modes"][R["best"]][:n]).max(), R["envs"][R["best"]][:n].max()) for R in (H, F))
    for j, (R, col) in enumerate(((H, "tab:green"), (F, "tab:purple"))):
        b = R["best"]
        n = int(a.zoom * FS)
        t = np.arange(n) / FS
        ax = fig.add_subplot(gs[0, j])
        ax.plot(t, R["modes"][b][:n], color=col, lw=0.5, alpha=0.6, label=f"VMD mode {b + 1}")
        ax.plot(t, R["envs"][b][:n], color="k", lw=0.9, label="envelope")
        ax.set_title(f"{R['label']} ({R['file']}, shaft {R['fr']:.2f} Hz) - same y-scale\nmode {b + 1}: centre "
                     f"{R['om'][b] * FS:.0f} Hz, envelope kurtosis {R['ek'][b]:.1f}", fontsize=10)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
        ax.set_xlim(0, a.zoom); ax.set_ylim(-ylim, ylim)

        ax = fig.add_subplot(gs[1, j])
        f, amp = R["spectra"][b]
        k = (f > 0.5) & (f <= a.fmax)
        ax.plot(f[k], amp[k], color=col, lw=0.8)
        draw_lines(ax, R["fr"], top, R["db"], a.fmax)
        ax.set_ylim(0, top); ax.set_xlim(0, a.fmax)
        ax.set_title(f"Envelope spectrum - {R['label']} (same y-scale for both; FTF {LINES['FTF'][0] * R['fr']:.1f}, "
                     f"BSF {LINES['BSF'][0] * R['fr']:.1f}, BPFO {LINES['BPFO'][0] * R['fr']:.1f}, "
                     f"BPFI {LINES['BPFI'][0] * R['fr']:.1f} Hz)", fontsize=9.5)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Envelope amplitude"); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, :])
    names = list(LINES)
    xx = np.arange(len(names))
    hv = [H["db"][n] for n in names]
    fv = [F["db"][n] for n in names]
    ax.bar(xx - 0.2, hv, 0.4, color="tab:green", label=H["label"])
    ax.bar(xx + 0.2, fv, 0.4, color="tab:purple", label=F["label"])
    for i in range(len(names)):
        ax.text(xx[i] - 0.2, hv[i] + 0.3, f"{hv[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(xx[i] + 0.2, fv[i] + 0.3, f"{fv[i]:.1f}", ha="center", fontsize=8.5)
    ax.axhline(3, color="grey", ls="--", lw=1)
    ax.text(len(names) - 0.5, 3.2, "3 dB", ha="right", fontsize=8, color="grey")
    ax.set_xticks(xx, [f"{n}\n({LINES[n][0]:.3f} x shaft)" for n in names])
    ax.set_ylabel("Line strength (dB above background)")
    rise = {n: F["db"][n] - H["db"][n] for n in names}
    topn = max(rise, key=rise.get)
    ax.set_title(f"Fault-line strength: healthy vs faulty.  Biggest rise in the faulty file: {topn} "
                 f"(+{rise[topn]:.1f} dB)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(min(0, min(hv + fv) * 1.2), max(hv + fv) * 1.55)
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3, axis="y")
    ax.text(0.99, 0.95, f"Envelope kurtosis (impulsiveness)\nhealthy {H['ek'][H['best']]:.1f}   |   "
            f"faulty {F['ek'][F['best']]:.1f}", transform=ax.transAxes, ha="right", va="top", fontsize=10,
            fontweight="bold", bbox=dict(facecolor="#f3f4fb", edgecolor="#9aa0b4"))
    return fig, rise


def all_modes_figure(H, F, a):
    K = a.k
    fig, axes = plt.subplots(K, 2, figsize=(15, 2.1 * K + 1.5), sharex=True)
    fig.suptitle(f"Envelope spectrum of every VMD mode (K = {K}, alpha = {a.alpha:g})  |  "
                 f"left: {H['label']}, right: {F['label']}", fontsize=12, fontweight="bold")
    for j, (R, col) in enumerate(((H, "tab:green"), (F, "tab:purple"))):
        for m in range(K):
            ax = axes[m, j]
            f, amp = R["spectra"][m]
            k = (f > 0.5) & (f <= a.fmax)
            ax.plot(f[k], amp[k], color=col, lw=0.6)
            top = amp[k].max() * 1.3
            draw_lines(ax, R["fr"], top, None, a.fmax)
            ax.set_ylim(0, top); ax.set_xlim(0, a.fmax); ax.grid(alpha=0.3)
            star = "  <- most impulsive" if m == R["best"] else ""
            ax.set_title(f"mode {m + 1}: centre {R['om'][m] * FS:.0f} Hz, envelope kurtosis {R['ek'][m]:.1f}{star}",
                         fontsize=9, loc="left", fontweight="bold" if star else "normal")
    for ax in axes[-1]:
        ax.set_xlabel("Frequency (Hz)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def main():
    ap = argparse.ArgumentParser(description="VMD + envelope, healthy vs faulty")
    ap.add_argument("--healthy", default="12.288_with_time.xlsx")
    ap.add_argument("--fault", default="13.1072withtime.csv")
    ap.add_argument("--column", default="axial", help="signal column, e.g. axial, radial, tangen")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=1000)
    ap.add_argument("--fmax", type=float, default=100, help="highest frequency in the envelope spectrum (Hz)")
    ap.add_argument("--zoom", type=float, default=1.0, help="seconds of the mode / envelope shown")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    a.column = a.column.lower()

    H = analyse(a.healthy, "Healthy", a)
    F = analyse(a.fault, "Ball fault", a)
    os.makedirs(OUT, exist_ok=True)
    fig, rise = main_figure(H, F, a)
    fig.savefig(os.path.join(OUT, "envelope_healthy_vs_fault.png"), dpi=150)
    all_modes_figure(H, F, a).savefig(os.path.join(OUT, "envelope_all_modes.png"), dpi=130)
    pd.DataFrame([{"line": n, "x_shaft": LINES[n][0],
                   "healthy_Hz": round(LINES[n][0] * H["fr"], 2), "healthy_dB": round(H["db"][n], 2),
                   "fault_Hz": round(LINES[n][0] * F["fr"], 2), "fault_dB": round(F["db"][n], 2),
                   "rise_dB": round(rise[n], 2)} for n in LINES]).to_csv(os.path.join(OUT, "envelope_lines.csv"), index=False)
    print("\nrise in the faulty file (dB): " + ", ".join(f"{n} {v:+.1f}" for n, v in rise.items()))
    print(f"saved in {OUT}/")
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
