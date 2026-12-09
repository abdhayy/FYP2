"""
FYP VISUAL REPORT - every stage of the study as graphs
=====================================================
One window with Previous / Next buttons (or the left / right arrow keys), one page per stage:

   1  Time domain                       (4 classes x 3 speeds)
   2  FFT with FTF, BSF, BPFO, BPFI      (4 classes x 3 speeds)
   3  VMD modes - time domain           (every mode of every class)
   4  VMD modes - FFT                   (every mode of every class)
   5  VMD + envelope - envelope spectrum of the VMD mode with the highest envelope kurtosis
   6  VMD + envelope - result: envelope signal, fault-line strength (dB), fault named per weight
   7  Entropy of the raw signal - box plots of all 7 entropies
   8  Entropy of the raw signal - ranking (accuracy of each entropy alone)
   9  VMD + entropy - the entropy of every VMD mode per class (the "fingerprint")
  10  VMD + entropy - accuracy of every K / alpha / entropy combination
  11  VMD + envelope + entropy - accuracy of every combination
  12  Confusion matrices of the best method of each kind
  13  Method comparison for every weight that has been run
  14  Per-class accuracy of VMD + entropy for every weight

Run vmd_entropy_fault_study.py first (once per weight): this viewer reads its saved results.

Usage (from the FYP2 folder):
  python fyp_visual_report.py                       (0g, opens the window)
  python fyp_visual_report.py --weight 20g
  python fyp_visual_report.py --pdf                 (also saves every page into one PDF for the report)
  python fyp_visual_report.py --pdf --no-show       (only the PDF)
Options: --root test  --sensor UH_radial  --speeds 13 25 51  --vmd-k 6 --vmd-alpha 1000
"""
import argparse
import os
import sys

import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.widgets import Button
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.stats import kurtosis
from sklearn.metrics import confusion_matrix

import vmd_entropy_fault_study as S

WEIGHTS = ["0g", "6g", "20g", "35g"]


# ============================== data ==============================
def prepare(a):
    """Load the 12 signals, compute FFT, VMD (1 s and 5 s) and envelope once; read the saved study results."""
    tag = f"{a.sensor}_{a.weight}"
    need = [f"S6_entropy_values_{tag}.csv", f"S7_combination_accuracy_{tag}.csv",
            f"S7e_env_combination_accuracy_{tag}.csv"]
    missing = [n for n in need if not os.path.exists(os.path.join(S.OUT, n))]
    if missing:
        raise SystemExit(f"Results for {a.weight} not found ({', '.join(missing)}).\n"
                         f"Run first:  python vmd_entropy_fault_study.py --root {a.root} --weight {a.weight}")

    files = S.select_files(a.root, a.weight, a.speeds)
    groups = sorted(files["group"].unique())
    mid = S.mid_group(files)
    D = {"files": files, "groups": groups, "mid": mid, "tag": tag, "sig": {}}
    K, alpha = a.vmd_k, a.vmd_alpha
    print(f"Loading {len(files)} files and running VMD (K={K}, alpha={alpha:g}) ...")
    for _, r in files.iterrows():
        key = (r["cls"], r["group"])
        x, fr = S.load_signal(r["file"], a.sensor)
        f, amp = S.fft_amplitude(x, S.FS)
        item = {"x": x, "fr": fr, "hz": r["hz"], "f": f, "amp": amp}
        modes, om = S.vmd_decompose(x, K, alpha=alpha)                  # whole 5 s -> envelope page
        envs = [np.abs(hilbert(u - u.mean())) for u in modes]
        ek = [kurtosis(e, fisher=False) for e in envs]
        k = int(np.argmax(ek))
        fe, ae = S.welch_amplitude_spectrum(envs[k] - envs[k].mean(), S.FS, n_seg=3)
        n5 = S.FS // 2
        item.update(env_mode=k, env_cf=om[k] * S.FS, env_f=fe, env_a=ae, env_u=modes[k][:n5], env_e=envs[k][:n5])
        if r["group"] == mid:                                             # first 1 s -> mode pages
            m1, o1 = S.vmd_decompose(x[:S.FS], K, alpha=alpha)
            item.update(modes=m1, om=o1 * S.FS)
        D["sig"][key] = item
        print(f"  {r['cls']:11s} {r['hz']:g} Hz")

    rd = lambda n: pd.read_csv(os.path.join(S.OUT, f"{n}_{tag}.csv"))
    D["ent"] = rd("S6_entropy_values")
    D["rank"] = rd("S6_entropy_ranking")
    D["acc"] = rd("S7_combination_accuracy")
    D["acc_env"] = rd("S7e_env_combination_accuracy")

    # confusion matrices (SVM, time split) of the best of each kind, recomputed from the saved values
    E = D["ent"]
    y, seg, grp = E["cls"].to_numpy(), E["seg"].to_numpy(), E["group"].to_numpy()
    best_raw = D["rank"].iloc[0]["entropy"]
    D["cm"] = [(f"Entropy alone: {best_raw}", S.evaluate(E[[best_raw]].to_numpy(), y, seg, grp)[1]),
               ("Entropy alone: all 7", S.evaluate(E[S.ENT_KEYS].to_numpy(), y, seg, grp)[1])]
    for title, acc, pre in (("VMD + entropy", D["acc"], "B_vmd"), ("VMD + envelope + entropy", D["acc_env"], "B_vmdenv")):
        w = acc.iloc[0]
        Kw, aw, ew = int(w["K"]), float(w["alpha"]), w["entropy"]
        path = os.path.join(S.OUT, "cache", f"{pre}_K{Kw}_a{aw:g}_{tag}.csv")
        V = pd.read_csv(path).sort_values(["cls", "group", "seg", "mode"])
        keyv = V[V["mode"] == 1]
        X = V[ew].to_numpy().reshape(len(keyv), Kw)
        D["cm"].append((f"{title}: K={Kw}, a={aw:g}, {ew}",
                        S.evaluate(X, keyv["cls"].to_numpy(), keyv["seg"].to_numpy(), keyv["group"].to_numpy())[1]))
        if pre == "B_vmd":
            D["fingerprint"] = (Kw, aw, ew, V)
    # fingerprint of the chosen VMD setting (K, alpha) with every entropy
    fp = os.path.join(S.OUT, "cache", f"B_vmd_K{K}_a{alpha:g}_{tag}.csv")
    if os.path.exists(fp):
        D["fingerprint"] = (K, alpha, None, pd.read_csv(fp))
    return D


# ============================== helpers ==============================
def grid(fig, nr, nc, **kw):
    gs = fig.add_gridspec(nr, nc, left=0.05, right=0.98, top=0.90, bottom=0.11, hspace=0.55, wspace=0.25, **kw)
    return np.array([[fig.add_subplot(gs[i, j]) for j in range(nc)] for i in range(nr)])


def mark_lines(ax, fr, top, env=False):
    for h in range(1, 7):
        ax.axvline(h * fr, color="grey", ls=":", lw=0.6)
    for n, fac in S.FACTORS.items():
        f0 = fac * fr * (2 if (env and n == "BSF") else 1)
        ax.axvline(f0, color=S.LINE_COL[n], lw=1.1, alpha=0.8)
        ax.text(f0, top, ("2xBSF" if (env and n == "BSF") else n), color=S.LINE_COL[n], fontsize=7,
                ha="center", va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.5))


def explain(fig, text):
    fig.text(0.5, 0.945, text, ha="center", va="top", fontsize=9.5, style="italic", color="#444")


# ============================== pages ==============================
def p_time(fig, D, a):
    ax = grid(fig, 4, len(D["groups"]))
    for j, g in enumerate(D["groups"]):
        lim = max(np.abs(D["sig"][(c, g)]["x"][:S.FS // 2]).max() for c in S.CLASSES)
        for i, c in enumerate(S.CLASSES):
            s = D["sig"][(c, g)]
            x = s["x"][:S.FS // 2]
            ax[i, j].plot(np.arange(len(x)) / S.FS, x, color=S.COLOR[c], lw=0.5)
            ax[i, j].set_ylim(-lim, lim)
            ax[i, j].set_title(f"{S.LABEL[c]} - {s['hz']:g} Hz  (RMS {np.sqrt(np.mean(s['x'] ** 2)):.3f}, "
                               f"kurtosis {kurtosis(s['x'], fisher=False):.1f})", fontsize=9, fontweight="bold")
            ax[i, j].grid(True, alpha=0.3)
        ax[-1, j].set_xlabel("Time (s) - first 0.5 s")
    explain(fig, "Raw vibration of each class at three shaft speeds; same scale within each column.")


def p_fft(fig, D, a):
    ax = grid(fig, 4, len(D["groups"]))
    for j, g in enumerate(D["groups"]):
        for i, c in enumerate(S.CLASSES):
            s = D["sig"][(c, g)]
            fmax = 6.5 * s["fr"]
            m = (s["f"] > 0.5) & (s["f"] <= fmax)
            ax[i, j].plot(s["f"][m], s["amp"][m], color=S.COLOR[c], lw=0.7)
            mark_lines(ax[i, j], s["fr"], s["amp"][m].max())
            ax[i, j].set_xlim(0, fmax)
            ax[i, j].set_title(f"{S.LABEL[c]} - {s['hz']:g} Hz (shaft {s['fr']:.2f} Hz)", fontsize=9, fontweight="bold")
            ax[i, j].grid(True, alpha=0.3)
        ax[-1, j].set_xlabel("Frequency (Hz)  (grey dotted = 1x..6x shaft)")
    explain(fig, "FFT of the raw vibration. Coloured lines: bearing fault frequencies. "
                 "BPFO (3.0x) and BPFI (5.0x) fall on shaft harmonics.")


def _modes_page(fig, D, a, spectrum):
    K = a.vmd_k
    ax = grid(fig, K, 4)
    for j, c in enumerate(S.CLASSES):
        s = D["sig"][(c, D["mid"])]
        for k in range(K):
            u = s["modes"][k]
            if spectrum:
                f, amp = S.fft_amplitude(u, S.FS)
                ax[k, j].plot(f, amp, color=S.COLOR[c], lw=0.5)
                ax[k, j].set_xlim(0, S.FS / 2)
            else:
                n = int(0.1 * S.FS)
                ax[k, j].plot(np.arange(n) / S.FS, u[:n], color=S.COLOR[c], lw=0.6)
            ax[k, j].set_title(f"{S.LABEL[c]} - mode {k + 1} ({s['om'][k]:.0f} Hz)", fontsize=8.5, fontweight="bold")
            ax[k, j].grid(True, alpha=0.3)
            ax[k, j].tick_params(labelsize=7)
        ax[-1, j].set_xlabel("Frequency (Hz)" if spectrum else "Time (s) - first 0.1 s")
    explain(fig, f"VMD (K={K}, alpha={a.vmd_alpha:g}) of 1 s at about {D['mid']:g} Hz: each mode is one "
                 f"frequency band; the modes added together give the original signal.")


def p_modes_time(fig, D, a):
    _modes_page(fig, D, a, spectrum=False)


def p_modes_fft(fig, D, a):
    _modes_page(fig, D, a, spectrum=True)


def p_envelope(fig, D, a):
    ax = grid(fig, 4, len(D["groups"]))
    for j, g in enumerate(D["groups"]):
        for i, c in enumerate(S.CLASSES):
            s = D["sig"][(c, g)]
            fmax = 6.5 * s["fr"]
            m = (s["env_f"] > 1) & (s["env_f"] <= fmax)
            ax[i, j].plot(s["env_f"][m], s["env_a"][m], color=S.COLOR[c], lw=0.8)
            mark_lines(ax[i, j], s["fr"], s["env_a"][m].max(), env=True)
            ax[i, j].set_xlim(0, fmax)
            ax[i, j].set_title(f"{S.LABEL[c]} - {s['hz']:g} Hz - mode {s['env_mode'] + 1} ({s['env_cf']:.0f} Hz)",
                               fontsize=9, fontweight="bold")
            ax[i, j].grid(True, alpha=0.3)
        ax[-1, j].set_xlabel("Frequency (Hz)")
    explain(fig, "Envelope spectrum of the VMD mode with the highest envelope kurtosis (most impulsive). "
                 "A bearing fault should show a peak at its line.")


def p_env_result(fig, D, a):
    """VMD + envelope as a method on its own: envelope signal, fault-line strength, fault named per weight."""
    gs = fig.add_gridspec(2, 4, left=0.09, right=0.98, top=0.88, bottom=0.10, hspace=0.45, wspace=0.45,
                          height_ratios=[1, 1.5])
    for j, c in enumerate(S.CLASSES):                                     # envelope in the time domain
        s = D["sig"][(c, D["mid"])]
        ax = fig.add_subplot(gs[0, j])
        t = np.arange(len(s["env_u"])) / S.FS
        ax.plot(t, s["env_u"], color=S.COLOR[c], lw=0.4, alpha=0.45, label="VMD mode")
        ax.plot(t, s["env_e"], color="k", lw=0.8, label="envelope")
        for k in range(1, 4):                                              # expected spacing of the fault hits
            exp = S.EXPECTED[c]
            if exp:
                f0 = S.FACTORS[exp] * s["fr"] * (2 if exp == "BSF" else 1)
                ax.axvline(k / f0, color=S.LINE_COL[exp], ls="--", lw=0.8)
        ax.set_xlim(0, 0.5 if c == "normal" else min(0.5, 4 / (S.FACTORS[S.EXPECTED[c]] * s["fr"]
                                                                 * (2 if S.EXPECTED[c] == "BSF" else 1))))
        ax.set_title(f"{S.LABEL[c]} {s['hz']:g} Hz - mode {s['env_mode'] + 1} ({s['env_cf']:.0f} Hz)",
                     fontsize=9, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=8); ax.grid(True, alpha=0.3); ax.tick_params(labelsize=7)
        if j == 0:
            ax.legend(fontsize=7, loc="upper right")

    L = pd.read_csv(os.path.join(S.OUT, f"S5_envelope_lines_{D['tag']}.csv"))   # line strength, this weight
    cols = ["FTF_dB", "BSF_dB", "BPFO_dB", "BPFI_dB"]
    names = ["FTF", "2xBSF", "BPFO", "BPFI"]
    ax = fig.add_subplot(gs[1, 0:2])
    M = L[cols].to_numpy(float)
    im = ax.imshow(M, cmap="magma", vmin=0, vmax=max(15, np.nanmax(M)), aspect="auto")
    for i, r in L.iterrows():
        for j, col in enumerate(cols):
            star = " *" if r["strongest"] == col[:-3] else ""
            ax.text(j, i, f"{M[i, j]:.1f}{star}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] < 9 else "black")
        exp = r["expected_from_folder"]
        if exp in S.FACTORS:
            j = [c[:-3] for c in cols].index(exp)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#00e5ff", lw=2))
    ax.set_xticks(range(4), names)
    ax.set_yticks(range(len(L)), [f"{S.LABEL[c]} {h:g} Hz" for c, h in zip(L["class"], L["file_hz"])], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("dB", fontsize=8)
    fx = L[L["expected_from_folder"] != "-"]
    nm = int((fx["strongest"] == fx["expected_from_folder"]).sum())
    ax.set_title(f"Line strength (dB). * = strongest line, cyan box = line expected from the folder name\n"
                 f"fault named as expected in {nm} of {len(fx)} fault files", fontsize=9.5, fontweight="bold")

    ax = fig.add_subplot(gs[1, 2:4])                                          # every weight
    rows = []
    for w in WEIGHTS:
        p = os.path.join(S.OUT, f"S5_envelope_lines_{a.sensor}_{w}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[d["expected_from_folder"] != "-"]
        for c in S.CLASSES[1:]:
            dc = d[d["class"] == c]
            rows.append({"w": w, "c": c, "v": 100 * np.mean(dc["strongest"] == dc["expected_from_folder"])})
        rows.append({"w": w, "c": "all", "v": 100 * np.mean(d["strongest"] == d["expected_from_folder"])})
    R = pd.DataFrame(rows)
    ws = list(dict.fromkeys(R["w"]))
    xi = np.arange(len(ws))
    for k, (c, col) in enumerate([(c, S.COLOR[c]) for c in S.CLASSES[1:]] + [("all", "#455a64")]):
        v = [R[(R["w"] == w) & (R["c"] == c)]["v"].iloc[0] for w in ws]
        b = ax.bar(xi + (k - 1.5) * 0.2, v, 0.2, color=col,
                   label=("all fault files" if c == "all" else f"{S.LABEL[c]} (expect {S.EXPECTED[c]})"))
        ax.bar_label(b, fmt="%.0f", fontsize=7)
    ax.set_xticks(xi, ws); ax.set_ylim(0, 108); ax.set_ylabel("Fault named as expected (%)")
    ax.set_xlabel("Imbalance mass"); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("VMD + envelope: strongest line = line expected from the folder name", fontsize=9.5,
                 fontweight="bold")
    explain(fig, "VMD + envelope as a method on its own (no classifier): it names the fault by the strongest "
                 "fault line. Dashed lines in the top row = expected time between fault hits.")


def p_ent_box(fig, D, a):
    E, R = D["ent"], D["rank"]
    ax = grid(fig, 2, 4).ravel()
    for k_, e in enumerate(S.ENT_KEYS):
        data = [E.loc[E["cls"] == c, e].dropna() for c in S.CLASSES]
        bp = ax[k_].boxplot(data, patch_artist=True, widths=0.6)
        for p, c in zip(bp["boxes"], S.CLASSES):
            p.set_facecolor(S.COLOR[c]); p.set_alpha(0.55)
        r = R[R["entropy"] == e].iloc[0]
        ax[k_].set_title(f"{e}  (Fisher {r['Fisher']:.2f}, SVM {r['SVM_time']:.0f} %)", fontsize=9.5, fontweight="bold")
        ax[k_].set_xticks(range(1, 5), [S.LABEL[c] for c in S.CLASSES], fontsize=8)
        ax[k_].grid(True, alpha=0.3)
    ax[-1].axis("off")
    ax[-1].text(0.0, 0.5, "Each box = 75 segments of 0.2 s\n(3 speeds x 25).\n\nFisher score = between-class /\n"
                "within-class variance:\nhigher = classes further apart.", fontsize=9.5, va="center")
    explain(fig, "The 7 entropies of the raw signal for each class.")


def p_ent_rank(fig, D, a):
    R = D["rank"]
    r7 = R[R["entropy"] != "all 7"]
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.98, top=0.88, bottom=0.14, wspace=0.25, width_ratios=[2, 1])
    ax = fig.add_subplot(gs[0, 0])
    xi = np.arange(len(r7))
    for j, (col, lab) in enumerate([("SVM_time", "SVM, unseen data"), ("kNN_time", "k-NN, unseen data"),
                                    ("SVM_speed", "SVM, unseen speed")]):
        b = ax.bar(xi + (j - 1) * 0.27, r7[col], 0.27, label=lab)
        ax.bar_label(b, fmt="%.0f", fontsize=7)
    ax.axhline(25, color="grey", ls=":", lw=1)
    ax.set_xticks(xi, r7["entropy"]); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 108)
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    ax.set_title("Accuracy of each entropy alone (4 classes, chance = 25 %)", fontsize=11, fontweight="bold")
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh(r7["entropy"][::-1], r7["ms_per_segment"][::-1], color="#888")
    ax2.set_xlabel("Computing time per 0.2 s segment (ms)")
    ax2.set_title("Computing time", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.3)
    allr = R[R["entropy"] == "all 7"].iloc[0]
    explain(fig, f"Ranking of the entropies (best first). All 7 together: SVM {allr['SVM_time']:.0f} % "
                 f"(unseen data), {allr['SVM_speed']:.0f} % (unseen speed).")


def p_fingerprint(fig, D, a):
    K, alpha, _, V = D["fingerprint"]
    ax = grid(fig, 2, 4).ravel()
    for k_, e in enumerate(S.ENT_KEYS):
        for c in S.CLASSES:
            d = V[V["cls"] == c].groupby("mode")[e]
            mu, sd = d.mean(), d.std()
            ax[k_].errorbar(mu.index, mu, yerr=sd, color=S.COLOR[c], marker="o", ms=4, capsize=2, lw=1.2,
                            label=S.LABEL[c])
        ax[k_].set_title(e, fontsize=10, fontweight="bold")
        ax[k_].set_xticks(range(1, K + 1))
        ax[k_].set_xlabel("VMD mode (low -> high frequency)", fontsize=8)
        ax[k_].grid(True, alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[-1].axis("off")
    ax[-1].text(0.0, 0.5, "Mean +/- 1 std over all segments.\n\nEach class has its own pattern\n"
                "across the modes: the classifier\nlearns these patterns.", fontsize=9.5, va="center")
    explain(fig, f"VMD + entropy: the entropy of every VMD mode (K={K}, alpha={alpha:g}) for each class.")


def _heat(fig, acc, title, note):
    piv = acc.pivot_table(index=["K", "alpha"], columns="entropy", values="SVM_time")[S.ENT_KEYS]
    pis = acc.pivot_table(index=["K", "alpha"], columns="entropy", values="SVM_speed")[S.ENT_KEYS]
    gs = fig.add_gridspec(1, 2, left=0.08, right=0.97, top=0.86, bottom=0.12, wspace=0.3)
    for j, (P, sub) in enumerate(((piv, "unseen data (time split)"), (pis, "unseen speed"))):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(P.to_numpy(), cmap="viridis", vmin=25, vmax=100, aspect="auto")
        for i in range(P.shape[0]):
            for k in range(P.shape[1]):
                v = P.iloc[i, k]
                ax.text(k, i, f"{v:.0f}", ha="center", va="center", color="white" if v < 70 else "black", fontsize=8.5)
        ax.set_xticks(range(len(S.ENT_KEYS)), S.ENT_KEYS, fontsize=8)
        ax.set_yticks(range(len(P)), [f"K={k}, a={al:g}" for k, al in P.index], fontsize=8)
        ax.set_title(f"SVM accuracy (%), {sub}", fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.04)
    w = acc.iloc[0]
    explain(fig, f"{title}. Best: K={w['K']}, alpha={w['alpha']:g} + {w['entropy']} "
                 f"({w['SVM_time']:.0f} % / {w['SVM_speed']:.0f} %). {note}")


def p_heat_vmd(fig, D, a):
    _heat(fig, D["acc"], "VMD + entropy", "Feature = one entropy of every mode.")


def p_heat_env(fig, D, a):
    _heat(fig, D["acc_env"], "VMD + envelope + entropy", "Feature = one entropy of the envelope of every mode.")


def p_confusion(fig, D, a):
    ax = grid(fig, 1, 4).ravel()
    for axi, (title, (yt, yp)) in zip(ax, D["cm"]):
        cm = confusion_matrix(yt, yp, labels=S.CLASSES)
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        axi.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                axi.text(j, i, f"{pct[i, j]:.0f}%", ha="center", va="center",
                         color="white" if pct[i, j] > 55 else "black", fontsize=9)
        axi.set_xticks(range(4), [S.LABEL[c] for c in S.CLASSES], fontsize=8, rotation=30)
        axi.set_yticks(range(4), [S.LABEL[c] for c in S.CLASSES], fontsize=8)
        axi.set_xlabel("Predicted"); axi.set_ylabel("True")
        axi.set_title(f"{title}\noverall {100 * np.mean(yt == yp):.0f} %", fontsize=9, fontweight="bold")
    explain(fig, "Confusion matrices (SVM, unseen data): rows = true class, columns = what the classifier said.")


def _all_weights(a):
    out = {}
    for w in WEIGHTS:
        p = os.path.join(S.OUT, f"S8_comparison_{a.sensor}_{w}.csv")
        if os.path.exists(p):
            out[w] = pd.read_csv(p)
    return out


def _kind(method):
    if "envelope" in method:
        return "VMD + envelope + entropy"
    if method.startswith("Part B"):
        return "VMD + entropy"
    if "all 7" in method:
        return "All 7 entropies (raw)"
    return "Best single entropy (raw)"


def p_weights(fig, D, a):
    W = _all_weights(a)
    kinds = ["Best single entropy (raw)", "All 7 entropies (raw)", "VMD + entropy", "VMD + envelope + entropy"]
    cols = ["#9e9e9e", "#5c6bc0", "#2e7d32", "#ef6c00"]
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.98, top=0.86, bottom=0.14, wspace=0.18)
    for j, (col, sub) in enumerate((("SVM_time", "unseen data (time split)"), ("SVM_speed", "unseen speed"))):
        ax = fig.add_subplot(gs[0, j])
        xi = np.arange(len(W))
        for k, (kd, cc) in enumerate(zip(kinds, cols)):
            vals = []
            for w, df in W.items():
                r = df[df["method"].map(_kind) == kd]
                vals.append(r[col].iloc[0] if len(r) else np.nan)
            b = ax.bar(xi + (k - 1.5) * 0.2, vals, 0.2, color=cc, label=kd)
            ax.bar_label(b, fmt="%.0f", fontsize=7)
        ax.set_xticks(xi, list(W)); ax.set_xlabel("Imbalance mass (healthy class: normal for 0g, imbalance for others)")
        ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)"); ax.grid(True, axis="y", alpha=0.3)
        ax.set_title(f"SVM accuracy, {sub}", fontsize=10, fontweight="bold")
        if j == 0:
            ax.legend(fontsize=8, loc="lower left")
    explain(fig, "Best method of each kind at every weight that has been run.")


def p_weights_class(fig, D, a):
    ax = grid(fig, 1, 2).ravel()
    rows = []
    for w in WEIGHTS:
        tag = f"{a.sensor}_{w}"
        p = os.path.join(S.OUT, f"S7_combination_accuracy_{tag}.csv")
        if not os.path.exists(p):
            continue
        for which, setting in (("best", None), ("fixed", (a.vmd_k, a.vmd_alpha, "DispEn"))):
            acc = pd.read_csv(p)
            r = acc.iloc[0] if setting is None else acc[(acc["K"] == setting[0]) & (acc["alpha"] == setting[1]) &
                                                         (acc["entropy"] == setting[2])].iloc[0]
            Kw, aw, ew = int(r["K"]), float(r["alpha"]), r["entropy"]
            V = pd.read_csv(os.path.join(S.OUT, "cache", f"B_vmd_K{Kw}_a{aw:g}_{tag}.csv")).sort_values(
                ["cls", "group", "seg", "mode"])
            kv = V[V["mode"] == 1]
            yt, yp = S.evaluate(V[ew].to_numpy().reshape(len(kv), Kw), kv["cls"].to_numpy(), kv["seg"].to_numpy(),
                                kv["group"].to_numpy())[1]
            rows.append({"w": w, "which": which, "name": f"K={Kw}, a={aw:g}, {ew}",
                         **{c: 100 * np.mean(yp[yt == c] == c) for c in S.CLASSES}})
    R = pd.DataFrame(rows)
    for axi, which, title in ((ax[0], "best", "best VMD + entropy combination of each weight"),
                              (ax[1], "fixed", f"fixed: VMD K={a.vmd_k}, alpha={a.vmd_alpha:g} + DispEn")):
        d = R[R["which"] == which]
        xi = np.arange(len(d))
        for k, c in enumerate(S.CLASSES):
            b = axi.bar(xi + (k - 1.5) * 0.2, d[c], 0.2, color=S.COLOR[c],
                        label="Healthy" if c == "normal" else S.LABEL[c])
            axi.bar_label(b, fmt="%.0f", fontsize=7)
        axi.set_xticks(xi, [f"{w}\n{n}" for w, n in zip(d["w"], d["name"])], fontsize=8)
        axi.set_ylim(0, 108); axi.set_ylabel("Correctly identified (%)"); axi.grid(True, axis="y", alpha=0.3)
        axi.set_title(title, fontsize=10, fontweight="bold")
    ax[0].legend(fontsize=8, loc="lower left")
    explain(fig, "Per-class accuracy of VMD + entropy (SVM, unseen data) for every weight.")


PAGES = [("1. Time domain", p_time), ("2. Frequency domain (FFT)", p_fft),
         ("3. VMD modes - time domain", p_modes_time), ("4. VMD modes - FFT", p_modes_fft),
         ("5. VMD + envelope: envelope spectrum", p_envelope), ("6. VMD + envelope: result", p_env_result),
         ("7. Entropy of the raw signal", p_ent_box),
         ("8. Entropy ranking", p_ent_rank), ("9. VMD + entropy: pattern per class", p_fingerprint),
         ("10. VMD + entropy: accuracy", p_heat_vmd), ("11. VMD + envelope + entropy: accuracy", p_heat_env),
         ("12. Confusion matrices", p_confusion), ("13. Methods for every weight", p_weights),
         ("14. Per-class accuracy for every weight", p_weights_class)]


def draw(fig, i, D, a):
    fig.clf()
    title, fn = PAGES[i]
    fig.suptitle(f"{title}   |   MaFaulDa {a.sensor.replace('_', ' ')}, {a.weight}   |   page {i + 1}/{len(PAGES)}",
                 fontsize=13, fontweight="bold", y=0.985)
    fn(fig, D, a)


def main():
    ap = argparse.ArgumentParser(description="All graphs of the VMD + entropy study, page by page.")
    ap.add_argument("--root", default="test")
    ap.add_argument("--weight", default="0g", choices=WEIGHTS)
    ap.add_argument("--sensor", default="UH_radial", choices=list(S.SENSORS))
    ap.add_argument("--speeds", type=float, nargs="+", default=[13, 25, 51])
    ap.add_argument("--vmd-k", type=int, default=6)
    ap.add_argument("--vmd-alpha", type=float, default=1000)
    ap.add_argument("--pdf", action="store_true", help="save every page into one PDF")
    ap.add_argument("--no-show", action="store_true", help="do not open the window")
    a = ap.parse_args()

    D = prepare(a)
    if a.pdf:
        path = os.path.join(S.OUT, f"FYP_visual_report_{D['tag']}.pdf")
        with PdfPages(path) as pdf:
            for i in range(len(PAGES)):
                fig = plt.figure(figsize=(18, 10.5))
                draw(fig, i, D, a)
                pdf.savefig(fig)
                plt.close(fig)
        print(f"Saved {path}")
    if a.no_show:
        return

    fig = plt.figure(figsize=(17, 10))
    state = {"i": 0}

    def show(i):
        state["i"] = i % len(PAGES)
        draw(fig, state["i"], D, a)
        add_buttons()
        fig.canvas.draw_idle()

    def add_buttons():
        bp = Button(fig.add_axes([0.40, 0.015, 0.09, 0.04]), "< Previous")
        bn = Button(fig.add_axes([0.51, 0.015, 0.09, 0.04]), "Next >")
        bp.on_clicked(lambda _: show(state["i"] - 1))
        bn.on_clicked(lambda _: show(state["i"] + 1))
        fig._buttons = (bp, bn)                       # keep references alive

    def key(ev):
        if ev.key in ("right", "pagedown", " "):
            show(state["i"] + 1)
        elif ev.key in ("left", "pageup"):
            show(state["i"] - 1)

    fig.canvas.mpl_connect("key_press_event", key)
    show(0)
    plt.show()


if __name__ == "__main__":
    main()
