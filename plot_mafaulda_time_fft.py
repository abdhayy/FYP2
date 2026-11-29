"""
MaFaulDa - time domain and FFT
------------------------------
Shows the time domain and the FFT of a NORMAL file and of the three UNDERHANG bearing faults
(cage_fault, outer_race, ball_fault), one row per condition. All files are taken at nearly the
same shaft speed and from the same sensor, so the rows can be compared.

Usage (from the FYP2 folder):
  python plot_mafaulda_time_fft.py --root "C:\\Users\\User\\Desktop\\python fyp"

Options:
  --speed   shaft speed in Hz to look for, from the file name (default 25)
  --weight  imbalance mass of the fault files: 0g (default), 6g, 20g, 35g
  --sensor  UH_axial, UH_radial (default), UH_tangential, OH_axial, OH_radial, OH_tangential, mic
  --fmax    upper limit of the FFT axis in Hz (default 500)
  --save    also save the figure as a PNG

MaFaulDa: 50 kHz, 5 s per file; column 1 tachometer, 2-4 underhang accelerometer (axial, radial,
tangential), 5-7 overhang accelerometer, 8 microphone.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FS = 50000
SENSORS = {"UH_axial": 2, "UH_radial": 3, "UH_tangential": 4,
           "OH_axial": 5, "OH_radial": 6, "OH_tangential": 7, "mic": 8}
ROWS = [("normal", "Normal"), ("cage_fault", "Underhang - cage_fault"),
        ("outer_race", "Underhang - outer_race"), ("ball_fault", "Underhang - ball_fault")]
COLORS = {"normal": "tab:green", "cage_fault": "tab:red", "outer_race": "tab:orange", "ball_fault": "tab:purple"}


def find_folder(root, key, weight):
    """<...>/normal  or  <...>/underhang/<...>/<key>/<weight>  (copies like underhang/underhang are fine)."""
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
    """The CSV whose name (= shaft speed in Hz) is closest to `speed`."""
    def hz(f):
        try:
            return float(os.path.splitext(f)[0])
        except ValueError:
            return np.inf
    files = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]
    return os.path.join(folder, min(files, key=lambda f: abs(hz(f) - speed))) if files else None


def fft_amplitude(x, fs):
    """Single-sided amplitude spectrum of the whole signal (Hann window)."""
    n = len(x)
    w = np.hanning(n)
    amp = np.abs(np.fft.rfft((x - x.mean()) * w)) / n / w.mean()
    amp[1:-1] *= 2
    return np.fft.rfftfreq(n, 1 / fs), amp


def main():
    ap = argparse.ArgumentParser(description="MaFaulDa: time domain and FFT of normal and the underhang bearing faults.")
    ap.add_argument("--root", required=True, help="folder that contains the normal and underhang folders")
    ap.add_argument("--speed", type=float, default=25.0)
    ap.add_argument("--weight", default="0g", choices=["0g", "6g", "20g", "35g"])
    ap.add_argument("--sensor", default="UH_radial", choices=list(SENSORS))
    ap.add_argument("--fmax", type=float, default=500.0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    col = SENSORS[args.sensor]
    picks = []
    for key, title in ROWS:
        folder = find_folder(args.root, key, args.weight)
        path = closest_file(folder, args.speed) if folder else None
        if path:
            picks.append((key, title, path))
        else:
            print(f"  ! no files found for {title}")
    if not picks:
        raise SystemExit(f"No MaFaulDa files found under {args.root}")

    fig, axes = plt.subplots(len(picks), 2, figsize=(15, 2.8 * len(picks) + 0.8), squeeze=False)
    for i, (key, title, path) in enumerate(picks):
        x = pd.read_csv(path, header=None, usecols=[col - 1]).to_numpy(dtype=float).ravel()
        x = x - x.mean()
        t = np.arange(len(x)) / FS
        f, amp = fft_amplitude(x, FS)
        m = f <= args.fmax
        name = os.path.basename(path)
        print(f"  {title:26s} {os.path.relpath(path, args.root)}")

        ax = axes[i, 0]
        ax.plot(t, x, color=COLORS[key], lw=0.4)
        ax.set_title(f"{title} ({name}) - time domain", fontsize=10, fontweight="bold")
        ax.set_xlim(0, t[-1])
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.35)

        ax = axes[i, 1]
        ax.plot(f[m], amp[m], color=COLORS[key], lw=0.7)
        ax.set_title(f"{title} - FFT", fontsize=10, fontweight="bold")
        ax.set_xlim(0, args.fmax)
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.35)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.suptitle(f"MaFaulDa - time domain and FFT | sensor {args.sensor.replace('_', ' ')} | "
                 f"underhang faults {args.weight} | speed near {args.speed:g} Hz", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if args.save:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           f"mafaulda_time_fft_{args.sensor}_{args.weight}_{args.speed:g}Hz.png")
        fig.savefig(out, dpi=130)
        print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    main()
