"""
Time-domain and FFT plots of the AXIAL column against TIME for one or more files.

Works with .csv and .xlsx files that have a header row containing "axial" and "time"
(for example 12.288_with_time.xlsx and 13.1072withtime.csv).

Usage (PowerShell, in the folder of this script):
    python plot_axial_time_fft.py                                   # the two default files below
    python plot_axial_time_fft.py 12.288_with_time.xlsx 13.1072withtime.csv
    python plot_axial_time_fft.py myfile.csv --fmax 2000 --zoom 0.1 --no-show

Output: one figure per file (time full, time zoom, FFT) + one figure comparing all files,
saved as PNG in the folder "axial_plots".
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DEFAULT_FILES = ["12.288_with_time.xlsx", "13.1072withtime.csv"]
COLORS = ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange"]
OUT = "axial_plots"


def load_axial(path):
    """-> time (s), axial signal, sampling rate (Hz). Column names are matched without case."""
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "axial" not in cols or "time" not in cols:
        raise SystemExit(f"{path}: needs columns 'axial' and 'time', found {list(df.columns)}")
    t = df[cols["time"]].to_numpy(float)
    x = df[cols["axial"]].to_numpy(float)
    if t[0] == 0 and x[0] == 0 and len(t) > 1 and t[1] > 0:  # first row of all zeros = start marker, skip it
        if np.allclose(df.iloc[0].to_numpy(float), 0):
            t, x = t[1:], x[1:]
    fs = 1.0 / np.median(np.diff(t))
    return t, x, fs


def shaft_hz(path):
    """Shaft speed from the file name (MaFaulDa names files by rotation frequency in Hz), else NaN."""
    m = re.search(r"(\d+(?:\.\d+)?)", os.path.basename(path))
    return float(m.group(1)) if m else float("nan")


def fft_amplitude(x, fs):
    """Single-sided amplitude spectrum of the whole signal, Hann window, mean removed."""
    x = x - x.mean()
    w = np.hanning(len(x))
    a = np.abs(np.fft.rfft(x * w)) / len(x) / w.mean()
    a[1:-1] *= 2
    return np.fft.rfftfreq(len(x), 1 / fs), a


def plot_file(path, color, a):
    t, x, fs = load_axial(path)
    f, amp = fft_amplitude(x, fs)
    fr = shaft_hz(path)
    name = os.path.basename(path)
    rms, peak = np.sqrt(np.mean((x - x.mean()) ** 2)), np.max(np.abs(x - x.mean()))
    kurt = np.mean((x - x.mean()) ** 4) / np.var(x) ** 2

    fig, ax = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle(f"{name}  |  axial  |  fs = {fs:,.0f} Hz, {t[-1] - t[0]:.2f} s  |  "
                 f"RMS {rms:.3f}, peak {peak:.3f}, kurtosis {kurt:.2f}", fontsize=12, fontweight="bold")

    ax[0].plot(t, x, color=color, lw=0.3)
    ax[0].set_title("Time domain - full signal")
    ax[0].set_xlim(t[0], t[-1])

    m = t <= t[0] + a.zoom
    ax[1].plot(t[m], x[m], color=color, lw=0.8)
    ax[1].set_title(f"Time domain - zoom first {a.zoom:g} s")
    ax[1].set_xlim(t[0], t[0] + a.zoom)
    for ax_ in ax[:2]:
        ax_.set_xlabel("Time (s)"); ax_.set_ylabel("Axial amplitude"); ax_.grid(alpha=0.3)

    k = f <= a.fmax
    ax[2].plot(f[k], amp[k], color=color, lw=0.7)
    ax[2].set_title(f"FFT - amplitude spectrum (0 - {a.fmax:g} Hz)")
    ax[2].set_xlabel("Frequency (Hz)"); ax[2].set_ylabel("Amplitude"); ax[2].grid(alpha=0.3)
    ax[2].set_xlim(0, a.fmax)
    if np.isfinite(fr):                                       # shaft speed and harmonics
        top = amp[k].max()
        for h in range(1, int(a.fmax // fr) + 1):
            if h > 10:
                break
            ax[2].axvline(h * fr, color="grey", ls=":", lw=0.8)
            if h == 1:
                ax[2].text(fr, top * 0.97, f" 1x = {fr:g} Hz", fontsize=8, ha="left", va="top", color="grey")
        ax[2].set_title(f"FFT - amplitude spectrum (0 - {a.fmax:g} Hz); dotted = shaft speed x1 ... x10")
    # five biggest peaks
    kk = np.flatnonzero(k)
    order = kk[np.argsort(amp[kk])[::-1]]
    picked = []
    for i in order:
        if all(abs(f[i] - f[j]) > 2 for j in picked):
            picked.append(i)
        if len(picked) == 5:
            break
    for n_, j in enumerate(sorted(picked, key=lambda i: f[i])):
        ax[2].annotate(f"{f[j]:.1f} Hz", (f[j], amp[j]), textcoords="offset points",
                       xytext=(4, 4 + 10 * (n_ % 2)), fontsize=8)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"axial_time_fft_{os.path.splitext(name)[0]}.png")
    fig.savefig(out, dpi=150)
    print(f"{name}: fs = {fs:,.0f} Hz, {len(x)} samples, shaft ~ {fr:g} Hz, RMS {rms:.3f}, kurtosis {kurt:.2f}")
    print("   biggest FFT peaks (Hz): " + ", ".join(f"{f[j]:.1f}" for j in sorted(picked)))
    print(f"   saved {out}")
    return name, t, x, f, amp


def plot_compare(results, a):
    fig, ax = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle("Comparison - axial", fontsize=12, fontweight="bold")
    for (name, t, x, f, amp), c in zip(results, COLORS):
        m = t <= t[0] + a.zoom
        ax[0].plot(t[m] - t[0], x[m], color=c, lw=0.7, alpha=0.8, label=name)
        k = f <= a.fmax
        ax[1].plot(f[k], amp[k], color=c, lw=0.7, alpha=0.8, label=name)
    ax[0].set_title(f"Time domain - first {a.zoom:g} s"); ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Axial amplitude")
    ax[1].set_title(f"FFT (0 - {a.fmax:g} Hz)"); ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel("Amplitude")
    ax[1].set_xlim(0, a.fmax)
    for ax_ in ax:
        ax_.grid(alpha=0.3); ax_.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(OUT, "axial_comparison.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description="Plot axial vs time and its FFT")
    ap.add_argument("files", nargs="*", default=DEFAULT_FILES, help=".csv or .xlsx files")
    ap.add_argument("--fmax", type=float, default=1000, help="highest frequency shown in the FFT (Hz)")
    ap.add_argument("--zoom", type=float, default=0.05, help="length of the time zoom (s)")
    ap.add_argument("--no-show", action="store_true", help="only save the PNGs, do not open windows")
    a = ap.parse_args()
    results = [plot_file(p, COLORS[i % len(COLORS)], a) for i, p in enumerate(a.files)]
    if len(results) > 1:
        plot_compare(results, a)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
