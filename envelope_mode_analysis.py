"""
Per-mode envelope analysis: healthy vs faulty, mode by mode, as numbers.

Companion to plot_envelope_healthy_vs_fault.py: same loading, same VMD (K = 6, alpha = 1000),
same envelope spectrum, so the mode centres and kurtosis match envelope_all_modes.png.
Instead of a figure it prints (and saves as CSV), for every VMD mode of both files:

  - centre frequency, share of signal energy, envelope kurtosis
  - envelope kurtosis again without the first --trim seconds (a start-up burst can inflate it)
  - number of impulse bursts (envelope > 8 x its median) and when they happen
  - strength (dB above the local background) of FTF, BSF, 2xBSF, the FTF sidebands of BSF and
    2xBSF, BPFO and BPFI, and of the shaft harmonics 1x ... 7x
  - the 6 tallest envelope-spectrum peaks (1-fmax Hz) with what each one matches

Note: on this bearing BPFO = 2.998 x shaft and BPFI = 5.002 x shaft, so they sit on the 3rd and
5th shaft harmonics. A peak there can be plain shaft vibration, so it is labelled BPFO(~3x) /
BPFI(~5x). Judge a ball fault by BSF / 2xBSF and their FTF sidebands.

Usage (PowerShell, in the FYP2 folder; the two data files in the same folder):
    python envelope_mode_analysis.py
    python envelope_mode_analysis.py --healthy 12.288_with_time.xlsx --fault 13.1072withtime.csv
    python envelope_mode_analysis.py --column radial --trim 0.5
    python envelope_mode_analysis.py --speed-healthy 12.083 --speed-fault 12.811

Shaft speed comes from the tachometer and is checked against the first number in the file name,
so keep the original file names (or give --speed-healthy / --speed-fault).

Output: envelope_plots/envelope_modes_summary.csv   (one row per file and mode)
        envelope_plots/envelope_modes_peaks.csv     (the tallest peaks of every mode)
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, hilbert
from scipy.stats import kurtosis

import plot_envelope_healthy_vs_fault as P   # load, env_spectrum, FS
import vmd_entropy_fault_study as S          # vmd_decompose, line_snr_db, FACTORS

F = S.FACTORS
LINES = {"FTF": F["FTF"], "BSF": F["BSF"], "2xBSF": 2 * F["BSF"],
         "BSF-FTF": F["BSF"] - F["FTF"], "BSF+FTF": F["BSF"] + F["FTF"],
         "2xBSF-FTF": 2 * F["BSF"] - F["FTF"], "2xBSF+FTF": 2 * F["BSF"] + F["FTF"],
         "BPFO(~3x)": F["BPFO"], "BPFI(~5x)": F["BPFI"]}
SHAFT_H = range(1, 8)
BURST_X = 8.0          # a burst = envelope above 8 x its median
MATCH_TOL = 0.6        # Hz, how close a peak must be to a line to be named after it


def name_peak(f0, fr):
    """Name of the shaft harmonic or bearing line within MATCH_TOL Hz of f0, else '?'."""
    cands = {f"{h}x": h * fr for h in range(1, 9)}
    cands.update({"FTF": F["FTF"] * fr, "2xFTF": 2 * F["FTF"] * fr, "1x-FTF": (1 - F["FTF"]) * fr,
                  "1x+FTF": (1 + F["FTF"]) * fr, "3xBSF": 3 * F["BSF"] * fr})
    cands.update({n: v * fr for n, v in LINES.items() if "~" not in n})
    n, v = min(cands.items(), key=lambda kv: abs(kv[1] - f0))
    return n if abs(v - f0) < MATCH_TOL else "?"


def bursts(e, start=0):
    med = np.median(e[start:])
    pk, _ = find_peaks(e[start:], height=BURST_X * med, distance=int(0.01 * P.FS))
    return (pk + start) / P.FS


def analyse(path, label, speed, a):
    x, fr, fs_raw = P.load(path, a.column)
    if speed:
        fr = speed
    print(f"\n{label}: {os.path.basename(path)}  fs {fs_raw:,.0f} Hz -> {P.FS} Hz, shaft {fr:.3f} Hz; "
          f"VMD K={a.k} alpha={a.alpha:g} ...")
    modes, om = S.vmd_decompose(x, a.k, alpha=a.alpha)
    n0 = int(a.trim * P.FS)
    total = sum(np.var(m) for m in modes)
    rows, peaks = [], []
    print(f"   lines (Hz): " + ", ".join(f"{n} {v * fr:.2f}" for n, v in LINES.items() if "-" not in n and "+" not in n))
    for m, u in enumerate(modes):
        e = np.abs(hilbert(u - u.mean()))
        f, amp = P.env_spectrum(e, P.FS)
        k = (f > 1) & (f <= a.fmax)
        ff, aa = f[k], amp[k]
        floor = float(np.median(aa))
        t_all, t_trim = bursts(e), bursts(e, n0)
        row = {"file": label, "mode": m + 1, "centre_Hz": round(om[m] * P.FS), "shaft_Hz": round(fr, 3),
               "energy_pct": round(100 * np.var(u) / total, 1),
               "env_kurtosis": round(kurtosis(e, fisher=False), 2),
               f"env_kurtosis_after_{a.trim:g}s": round(kurtosis(e[n0:], fisher=False), 2),
               "bursts": len(t_all), f"bursts_after_{a.trim:g}s": len(t_trim),
               "burst_times_s": " ".join(f"{t:.3f}" for t in t_all[:10]),
               "background": round(floor, 5)}
        row.update({f"{n}_dB": round(S.line_snr_db(f, amp, v * fr), 1) for n, v in LINES.items()})
        row.update({f"{h}x_dB": round(S.line_snr_db(f, amp, h * fr), 1) for h in SHAFT_H})
        rows.append(row)

        idx, _ = find_peaks(aa)
        idx = idx[np.argsort(aa[idx])[::-1][:6]]
        top = [(ff[i], aa[i], name_peak(ff[i], fr)) for i in idx]
        peaks += [{"file": label, "mode": m + 1, "rank": r + 1, "freq_Hz": round(fp, 2), "amplitude": round(ap, 5),
                   "x_background": round(ap / floor, 1), "matches": nm} for r, (fp, ap, nm) in enumerate(top)]

        print(f" mode {m + 1}: centre {row['centre_Hz']} Hz, energy {row['energy_pct']}%, envelope kurtosis "
              f"{row['env_kurtosis']} ({row[f'env_kurtosis_after_{a.trim:g}s']} without first {a.trim:g} s), "
              f"bursts {len(t_all)}" + (f" at {row['burst_times_s']} s" if len(t_all) else ""))
        print("   fault lines dB: " + ", ".join(f"{n} {row[n + '_dB']}" for n in LINES))
        print("   shaft dB      : " + ", ".join(f"{h}x {row[f'{h}x_dB']}" for h in SHAFT_H))
        print("   tallest peaks : " + ", ".join(f"{fp:.1f} Hz {ap:.4f} ({ap / floor:.0f}x bg) [{nm}]" for fp, ap, nm in top))
    return rows, peaks


def main():
    ap = argparse.ArgumentParser(description="Per-mode envelope analysis, healthy vs faulty")
    ap.add_argument("--healthy", default="12.288_with_time.xlsx")
    ap.add_argument("--fault", default="13.1072withtime.csv")
    ap.add_argument("--column", default="axial", help="signal column, e.g. axial, radial, tangen")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=1000)
    ap.add_argument("--fmax", type=float, default=100, help="highest envelope frequency checked (Hz)")
    ap.add_argument("--trim", type=float, default=0.2, help="seconds left out for the second kurtosis")
    ap.add_argument("--speed-healthy", type=float, help="shaft speed (Hz) instead of the tachometer")
    ap.add_argument("--speed-fault", type=float, help="shaft speed (Hz) instead of the tachometer")
    a = ap.parse_args()
    a.column = a.column.lower()

    print(f"Note: BPFO = {F['BPFO']} x shaft and BPFI = {F['BPFI']} x shaft fall on the 3x and 5x shaft "
          "harmonics, so judge a ball fault by BSF / 2xBSF and their FTF sidebands.")
    rows, peaks = [], []
    for path, label, speed in ((a.healthy, "Healthy", a.speed_healthy), (a.fault, "Ball fault", a.speed_fault)):
        r, p = analyse(path, label, speed, a)
        rows += r
        peaks += p
    os.makedirs(P.OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(P.OUT, "envelope_modes_summary.csv"), index=False)
    pd.DataFrame(peaks).to_csv(os.path.join(P.OUT, "envelope_modes_peaks.csv"), index=False)
    print(f"\nsaved {P.OUT}/envelope_modes_summary.csv and {P.OUT}/envelope_modes_peaks.csv")


if __name__ == "__main__":
    main()
