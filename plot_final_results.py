import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = "."

states = [
    "Overall\n(All MNAR)",
    "Text + Audio\n(Intact)",
    "Text Only\n(Audio Drop)",
    "Audio Only\n(ASR Drop)",
]

late_fusion_acc = [62.94, 78.42, 78.65, 31.02]
mask_aware_acc = [63.48, 79.25, 81.23, 30.36]
proposed_acc = [81.06, 86.39, 84.92, 71.82]

late_r = [0.5842, 0.7065, 0.7012, 0.2910]
mask_r = [0.5917, 0.7184, 0.7410, 0.2841]
proposed_r = [0.6393, 0.7546, 0.7353, 0.3728]

# Wider group spacing so bar labels never collide
x = np.arange(len(states)) * 1.35
width = 0.34
gap = 0.36

plt.rcParams["font.family"] = "DejaVu Sans"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), dpi=300)
fig.subplots_adjust(top=0.82, bottom=0.14, left=0.06, right=0.98, wspace=0.20)

c_base = "#64748b"   # Slate Gray (Baseline)
c_abl = "#3b82f6"    # Blue (Ablation 1)
c_prop = "#10b981"   # Emerald Green (Proposed)


def style_axis(ax, title, ylabel, ylim):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#1e293b")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylim(0, ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")


def add_labels(ax, bars, fmt, fontsize=8.5):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#1e293b",
        )


# --- Left Panel: Binary Accuracy (%) ---
b1 = ax1.bar(x - gap, late_fusion_acc, width, label="LateFusion Baseline", color=c_base, zorder=3)
b2 = ax1.bar(x, mask_aware_acc, width, label="MaskAwareGatedFusion (Ablation 1)", color=c_abl, zorder=3)
b3 = ax1.bar(x + gap, proposed_acc, width, label="TeacherGuidedPromptFusion (Proposed)", color=c_prop, zorder=3)

style_axis(ax1, "MNAR Modality Ablation: Binary Accuracy (%)", "Binary Accuracy (%)", 102)
add_labels(ax1, b1, "{:.1f}%")
add_labels(ax1, b2, "{:.1f}%")
add_labels(ax1, b3, "{:.1f}%")

# --- Right Panel: Pearson Correlation (r) ---
r1 = ax2.bar(x - gap, late_r, width, color=c_base, zorder=3)
r2 = ax2.bar(x, mask_r, width, color=c_abl, zorder=3)
r3 = ax2.bar(x + gap, proposed_r, width, color=c_prop, zorder=3)

style_axis(ax2, "Bias-Invariant Signal Quality: Pearson Correlation (r)", "Pearson Correlation (r)", 0.90)
add_labels(ax2, r1, "{:.2f}", fontsize=9)
add_labels(ax2, r2, "{:.2f}", fontsize=9)
add_labels(ax2, r3, "{:.2f}", fontsize=9)

# Single clean shared legend at the top (never overlaps any bars)
handles, labels = ax1.get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.96),
    ncol=3,
    frameon=True,
    facecolor="#f8fafc",
    edgecolor="#cbd5e1",
    fontsize=10.5,
)

out_path = os.path.join(OUT_DIR, "final_mnar_comparison_charts.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print("Saved clean chart to:", out_path)
plt.show()
