"""Figure 1 of the report: grey for context, one blue accent."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import config as C  # noqa: E402

EUR = FuncFormatter(lambda v, _: f"{v:,.0f}")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(C.GREY)
    ax.spines["bottom"].set_color(C.GREY)
    ax.tick_params(colors=C.DARK, labelsize=6.5)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def fig_cost_curve(curve, no_model, default_total, band, path):
    """curve: dict with t, missed, review_friction, total (arrays)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.45))   # one IEEE column
    _style(ax)
    t = curve["t"]
    ax.axvspan(band[0], band[1], color=C.ACCENT, alpha=0.10, lw=0)
    ax.text(np.sqrt(band[0] * band[1]), 0.97, "thresholds chosen\non validation",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.8, color=C.ACCENT)
    ax.plot(t, curve["missed"], color=C.GREY, lw=1.2, drawstyle="steps-post", label="Missed fraud")
    ax.plot(t, curve["review_friction"], color=C.GREY, lw=1.2, ls="--", drawstyle="steps-post",
            label="Review + customer friction")
    ax.plot(t, curve["total"], color=C.ACCENT, lw=2.2, drawstyle="steps-post", label="Total cost")
    ax.axhline(no_model, color=C.DARK, lw=0.8, ls=":")
    ax.text(0.6, no_model, f"No model: EUR {no_model:,.0f}", fontsize=5.8, color=C.DARK,
            ha="right", va="bottom")
    ax.plot([C.DEFAULT_THRESHOLD], [default_total], "o", color=C.DARK, ms=5, zorder=5)
    ax.annotate(f"Default 0.5: EUR {default_total:,.0f}", (C.DEFAULT_THRESHOLD, default_total),
                xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=5.8, color=C.DARK)
    i = int(np.argmin(curve["total"]))
    ax.plot([t[i]], [curve["total"][i]], "o", color=C.ACCENT, ms=5, zorder=5)
    ax.annotate(f"Minimum: EUR {curve['total'][i]:,.0f} at {t[i]:.2f}", (t[i], curve["total"][i]),
                xytext=(0, -13), textcoords="offset points", ha="center", fontsize=5.8, color=C.ACCENT)
    ax.set_xscale("log")
    ax.set_xlim(*C.FIG1_XLIM)
    ax.set_ylim(0, no_model * 1.35)
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 0.5, 1])
    ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "0.5", "1"])
    ax.yaxis.set_major_formatter(EUR)
    ax.set_xlabel("Decision threshold on model score (log scale)", fontsize=7)
    ax.set_ylabel("Cost, EUR (4 test windows)", fontsize=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=5.8,
              handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
