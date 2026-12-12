"""Shared Matplotlib styling, palette constants, and formatted table helpers."""

from __future__ import annotations

import matplotlib.pyplot as plt
from IPython.display import display
from matplotlib.ticker import FuncFormatter, PercentFormatter

CAT = "#a44722"
DOG = "#1b617f"
BLUE = "#1b617f"
GRAY = "#687783"
GREEN = "#287d6d"
ORANGE = CAT
PURPLE = "#73538d"


def apply_plot_style() -> None:
    """Apply consistent publication-ready Matplotlib defaults used across the notebooks."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.dpi": 125,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aebcc4",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlecolor": "#173448",
        "axes.labelcolor": "#273f50",
        "legend.frameon": False,
        "axes.axisbelow": True,
        "grid.color": "#dbe4e9",
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
    })


def chart_grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis)
    ax.tick_params(length=0)


def grid(ax, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#E1E9EE", linewidth=0.8)
    ax.tick_params(length=0)


def pct(axis, xmax: float = 1.0) -> None:
    axis.set_major_formatter(PercentFormatter(xmax, decimals=0))


def count_axis(axis) -> None:
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def format_count(value: int | float) -> str:
    return f"{value:,}"


def number(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}"


def styled_table(frame) -> None:
    display(
        frame.style.set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#EAF2F6"),
                    ("color", "#163448"),
                    ("padding", "6px 10px"),
                    ("text-align", "left"),
                ],
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "5px 10px"),
                    ("border-bottom", "1px solid #DBE5EA"),
                ],
            },
        ]).format(precision=2, thousands=",", na_rep="—")
    )
