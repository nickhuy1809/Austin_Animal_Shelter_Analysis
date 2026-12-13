"""Reusable modules for the Austin Animal Center data science workflow."""

from .data_loader import (
    CORE_CHECKSUMS,
    LATER_CHECKSUMS,
    build_clean_linked_table,
    ensure_core_csvs,
    load_source_tables,
)
from .ml_pipeline import (
    AGE_COL,
    AGE_EDGES,
    AGE_LABELS,
    CATEGORICAL_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
    age_group_series,
    build_hgb_pipeline,
    build_logreg_pipeline,
    prepare_ml_features,
    simulate_equal_budget_weekly,
)

_PLOTTING_EXPORTS = {
    "apply_plot_style",
    "chart_grid",
    "count_axis",
    "format_count",
    "grid",
    "number",
    "pct",
    "styled_table",
}


def __getattr__(name: str):
    """Lazily import plotting helpers so headless/ML consumers need neither matplotlib nor IPython."""
    if name in _PLOTTING_EXPORTS:
        from . import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AGE_COL",
    "AGE_EDGES",
    "AGE_LABELS",
    "CATEGORICAL_COLS",
    "CORE_CHECKSUMS",
    "FEATURE_COLS",
    "LATER_CHECKSUMS",
    "NUMERIC_COLS",
    "age_group_series",
    "apply_plot_style",
    "build_clean_linked_table",
    "build_hgb_pipeline",
    "build_logreg_pipeline",
    "chart_grid",
    "count_axis",
    "ensure_core_csvs",
    "format_count",
    "grid",
    "load_source_tables",
    "number",
    "pct",
    "prepare_ml_features",
    "simulate_equal_budget_weekly",
    "styled_table",
]
