"""
MaFaulDa - time domain + FFT of a NORMAL file and the three UNDERHANG bearing faults
---------------------------------------------------------------------------------
Step 1 of the FYP on the public dataset: look at the raw signals before any analysis.

One row per condition (Normal, cage_fault, outer_race, ball_fault), two columns:
  left  = time domain (full 5 s, plus a zoom of the first 0.2 s so single impacts are visible)
  right = FFT (Welch-averaged amplitude spectrum), with the shaft speed and the bearing
          fault frequencies marked (FTF, 2xBSF, BPFO, BPFI from the MaFaulDa bearing data)

All four files are taken at (nearly) the same shaft speed and the same sensor, so the
rows can be compared directly. The shaft speed of each file is measured from its tachometer.

Usage (Windows PowerShell, from the FYP2 folder):
  python plot_mafaulda_time_fft.py --root "C:\\Users\\User\\Desktop\\python fyp"
  python plot_mafaulda_time_fft.py --root "..." --speed 40 --weight 20g
  python plot_mafaulda_time_fft.py --root "..." --sensor UH_axial --fmax 3000 --save

Options:
  --speed   shaft speed in Hz to look for (default 25; each file closest to it is used)
  --weight  imbalance mass of the fault files: 0g (default), 6g, 20g, 35g
  --sensor  UH_axial, UH_radial (default), UH_tangential, OH_axial, OH_radial, OH_tangential, mic
  --fmax    upper limit of the FFT axis in Hz (default 500)
  --save    save a PNG next to this script instead of only showing the window

MaFaulDa facts (dataset web page): 50 kHz, 5 s per file; column 1 tachometer, 2-4 underhang
accelerometer (axial, radial, tangential), 5-7 overhang accelerometer, 8 microphone.
Bearing: 8 balls; FTF = 0.3750, BSF = 1.8710, BPFO = 2.9980, BPFI = 5.0020 x shaft speed.
NOTE: the web page calls the three faulty bearings outer race, rolling element and inner race,
while the folders are named cage_fault, outer_race, ball_fault. The plot shows the folder name.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.signal.windows import hann

FS = 50000
SENSORS = {"UH_axial": 2, "UH_radial": 3, "UH_tangential": 4,
           "OH_axial": 5, "OH_radial": 6, "OH_tangential": 7, "mic": 8}
FACTORS = {"FTF": 0.3750, "BSF": 1.8710, "BPFO": 2.9980, "BPFI": 5.0020}
ROWS = [("normal", "Normal"), ("cage_fault", "Underhang - cage_fault"),
        ("outer_race", "Underhang - outer_race"), ("ball_fault", "Underhang - ball_fault")]
ROW_COLORS = {"normal": "tab:green", "cage_fault": "tab:red", "outer_race": "tab:orange", "ball_fault": "tab:purple"}
LINE_COLORS = {"FTF": "tab:green", "2xBSF": "tab:purple", "BPFO": "tab:red", "BPFI": "tab:orange"}


# ---------------------------------------------------------------- finding the files
def find_folder(root, key, weight):
    """Folder with the CSV files: <...>/normal  or  <...>/underhang/<...>/<key>/<weight>
    (copies like underhang/underhang from unzipping are fine)."""
    for dp, _, fns in os.walk(root):
        if not any(f.lower().endswith(".csv") for f in fns):
            continue
        parts = [p.lower() for p in os.path.normpath(os.path.relpath(dp, root)).split(os.sep)]
        if key == "normal" and parts[-1] == "normal":
            return dp
        if key != "normal" and "underhang" in parts and parts[-2:] == [key, weight]:
            return dp
    return None


def closest_file(folder, speed):
    files = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]
    if not files:
        return None
    def hz(f):
        try:
            return float(os.path.splitext(f)[0])
        except ValueError:
            return np.inf
    return os.path.join(folder, min(files, key=lambda f: abs(hz(f) - speed)))


# ---------------------------------------------------------------- signal processing
def shaft_speed(tach):
    """Shaft speed (Hz) from the tachometer, one pulse per turn. Schmitt trigger: a pulse counts when the signal
    rises above 75 % of its range, and the next one only after it fell below 25 % (noise spikes are ignored)."""
    lo, hi = np.percentile(tach, [5, 95])
    a, b = lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)
    edges, armed = [], True
    for i in np.flatnonzero((tach < a) | (tach > b)):
        if armed and tach[i] > b:
            edges.append(i)
            armed = False
        elif not armed and tach[i] < a:
            armed = True
    return FS / float(np.median(np.diff(edges))) if len(edges) >= 3 else float("nan")


def welch_amplitude(x, fs, seg_seconds=1.0):
    """Hann-windowed, 50 % overlap, averaged single-sided amplitude spectrum (same units as x).
    1 s segments -> 1 Hz resolution, 9 averages over the 5 s file."""
    n = int(seg_seconds * fs)
    win = hann(n)
    gain = win.mean()
    acc, count = 0.0, 0
    for s in range(0, len(x) - n + 1, n // 2):
        seg = (x[s:s + n] - x[s:s + n].mean()) * win
        sp = np.abs(np.fft.rfft(seg)) / n / gain
        sp[1:-1] *= 2
        acc = acc + sp
        count += 1
    return np.fft.rfftfreq(n, 1 / fs), acc / count


def load(path, col):
    x = pd.read_csv(path, header=None, usecols=[0, col - 1]).to_numpy(dtype=float)
    return x[:, 0], x[:, 1] - x[:, 1].mean()


# ---------------------------------------------------------------- plot
def main():
    ap = argparse.ArgumentParser(description="MaFaulDa: time domain + FFT of normal and the underhang bearing faults.")
    ap.add_argument("--root", required=True, help='folder that contains the normal and underhang folders')
    ap.add_argument("--speed", type=float, default=25.0, help="shaft speed in Hz to look for (default 25)")
    ap.add_argument("--weight", default="0g", choices=["0g", "6g", "20g", "35g"], help="mass of the fault files")
    ap.add_argument("--sensor", default="UH_radial", choices=list(SENSORS), help="which channel to plot")
    ap.add_argument("--fmax", type=float, default=500.0, help="FFT x-axis limit in Hz")
    ap.add_argument("--zoom", type=float, default=0.2, help="seconds shown in the zoomed time plot")
    ap.add_argument("--save", action="store_true", help="also save a PNG")
    args = ap.parse_args()

    col = SENSORS[args.sensor]
    picks = []
    for key, title in ROWS:
        folder = find_folder(args.root, key, args.weight)
        path = closest_file(folder, args.speed) if folder else None
        if not path:
            print(f"  ! no files found for {title} ({args.weight})")
            continue
        picks.append((key, title, path))
    if not picks:
        raise SystemExit(f"No MaFaulDa files found under {args.root}")

    fig = plt.figure(figsize=(16, 3.1 * len(picks) + 1.2))
    gs = fig.add_gridspec(len(picks), 3, width_ratios=[1.25, 0.75, 1.6], hspace=0.55, wspace=0.22,
                          left=0.055, right=0.985, top=0.9, bottom=0.06)
    b, a = butter(4, 1000 / (FS / 2), btype="low")          # 1 kHz low-pass, only for the smooth overlay
    ymax_t, ymax_f, axes_t, axes_z, axes_f = 0, 0, [], [], []
    print(f"\nSensor {args.sensor} (column {col}), target speed {args.speed:g} Hz, fault files at {args.weight}\n")
    for i, (key, title, path) in enumerate(picks):
        tach, x = load(path, col)
        fr = shaft_speed(tach)
        t = np.arange(len(x)) / FS
        f, amp = welch_amplitude(x, FS)
        rms = float(np.sqrt(np.mean(x ** 2)))
        peak = float(np.max(np.abs(x)))
        print(f"  {title:26s} {os.path.relpath(path, args.root):48s} fr = {fr:6.2f} Hz   RMS {rms:.3f}   peak {peak:.3f}   crest {peak / rms:.1f}")

        # time domain: full 5 s (every 10th sample is enough for the eye) + zoom
        ax = fig.add_subplot(gs[i, 0])
        ax.plot(t[::10], x[::10], color="lightsteelblue", lw=0.5, label="raw")
        ax.plot(t[::10], filtfilt(b, a, x)[::10], color=ROW_COLORS[key], lw=0.8, label="low-pass 1 kHz")
        ax.set_title(f"{title}  -  time domain (5 s)", fontsize=10, fontweight="bold", color=ROW_COLORS[key])
        ax.set_xlim(0, t[-1])
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.35)
        ax.text(0.01, 0.95, f"RMS {rms:.3f}   peak {peak:.3f}   crest factor {peak / rms:.1f}", transform=ax.transAxes,
                fontsize=8, va="top", bbox=dict(facecolor="white", alpha=0.8, lw=0))
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
        axes_t.append(ax)
        ymax_t = max(ymax_t, peak)

        az = fig.add_subplot(gs[i, 1])
        nz = int(args.zoom * FS)
        az.plot(t[:nz] * 1000, x[:nz], color=ROW_COLORS[key], lw=0.6)
        az.set_title(f"zoom: first {args.zoom * 1000:.0f} ms", fontsize=9)
        az.set_xlim(0, args.zoom * 1000)
        az.grid(True, alpha=0.35)
        axes_z.append(az)

        # FFT with shaft harmonics and fault frequencies
        af = fig.add_subplot(gs[i, 2])
        m = f <= args.fmax
        af.plot(f[m], amp[m], color=ROW_COLORS[key], lw=0.8)
        tr = af.get_xaxis_transform()
        for k in range(1, int(args.fmax // fr) + 1):
            af.axvline(k * fr, color="gray", ls=":", lw=0.7, alpha=0.7)
            if k <= 6:
                af.text(k * fr, 0.98, f" {k}x", transform=tr, fontsize=7, color="dimgray", va="top")
        marks = {"FTF": FACTORS["FTF"] * fr, "2xBSF": 2 * FACTORS["BSF"] * fr,
                 "BPFO": FACTORS["BPFO"] * fr, "BPFI": FACTORS["BPFI"] * fr}
        for j, (name, fq) in enumerate(marks.items()):
            if fq <= args.fmax:
                af.axvline(fq, color=LINE_COLORS[name], ls="--", lw=1.0)
                af.text(fq, 0.80 - 0.12 * j, f" {name} {fq:.1f}", transform=tr, fontsize=7.5, color=LINE_COLORS[name],
                        fontweight="bold")
        af.set_xlim(0, args.fmax)
        af.set_title(f"FFT (Welch, 1 Hz resolution)  -  shaft {fr:.2f} Hz = {fr * 60:.0f} rpm", fontsize=10)
        af.set_ylabel("Amplitude")
        af.grid(True, alpha=0.35)
        axes_f.append(af)
        ymax_f = max(ymax_f, float(np.max(amp[m & (f > 2)])))

    for ax in axes_t + axes_z:                 # same scale in every row so the conditions can be compared
        ax.set_ylim(-1.1 * ymax_t, 1.1 * ymax_t)
    for ax in axes_f:
        ax.set_ylim(0, 1.15 * ymax_f)
    axes_t[-1].set_xlabel("Time (s)")
    axes_z[-1].set_xlabel("Time (ms)")
    axes_f[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle(f"MaFaulDa - time domain and FFT  |  sensor {args.sensor.replace('_', ' ')} (column {col})  |  "
                 f"fault files: underhang, {args.weight}  |  speed near {args.speed:g} Hz", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.935, "dotted grey = shaft harmonics (1x, 2x, ...)   dashed = bearing fault frequencies (MaFaulDa data:"
             " FTF 0.375, 2xBSF 3.742, BPFO 2.998, BPFI 5.002 x shaft speed)   same y-scale in every row",
             ha="center", fontsize=8.5, color="dimgray")
    if args.save:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           f"mafaulda_time_fft_{args.sensor}_{args.weight}_{args.speed:g}Hz.png")
        fig.savefig(out, dpi=130)
        print(f"\nSaved {out}")
    plt.show()


if __name__ == "__main__":
    main()
