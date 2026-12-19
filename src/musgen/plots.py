"""Training curves as a static image (matplotlib), following a fixed, colour-blind-checked palette."""

from __future__ import annotations

SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
INK, INK_SECONDARY = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"


def _spread(values, min_gap):
    """Shift label positions apart (in data units) so that they keep at least ``min_gap``."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for prev, cur in zip(order, order[1:]):
        placed[cur] = max(placed[cur], placed[prev] + min_gap)
    return placed


def plot_training_log(log, conditional: bool, title: str = "Loss pro Token"):
    """Line chart of train and validation loss over training tokens.

    ``log``: DataFrame of ``log.csv``. For conditional runs the validation loss with conditions
    is shown as well; the gap to the ANY line is what the conditions contribute.
    """
    import matplotlib.pyplot as plt

    x = log["tokens"] / 1e6
    series = [("Training", log["train_loss"]), ("Validation, ANY", log["val_loss_uncond"])]
    if conditional:
        series.append(("Validation, mit Conditions", log["val_loss_cond"]))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=110)
    fig.patch.set_facecolor("white")
    for (name, y), color in zip(series, SERIES):
        ax.plot(x, y, color=color, linewidth=2, label=name, solid_capstyle="round")

    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.set_xlabel("Gesehene Tokens (Mio.)", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("Cross-Entropy", color=INK_SECONDARY, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")

    lo, hi = ax.get_ylim()
    ends = [float(y.iloc[-1]) for _, y in series]
    x_text = float(x.iloc[-1]) + 0.015 * float(x.iloc[-1] - x.iloc[0])
    for end, pos in zip(ends, _spread(ends, (hi - lo) * 0.06)):
        ax.annotate(f"{end:.3f}", xy=(x.iloc[-1], end), xytext=(x_text, pos), textcoords="data",
                    xycoords="data", color=INK_SECONDARY, fontsize=9, ha="left", va="center",
                    annotation_clip=False)
    ax.margins(x=0.08)
    legend = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    fig.tight_layout()
    return fig
