"""
Static, datashaded pictures of an embedding, for exports and static figures.

Every cell goes through datashader at the pixel size of the axes it is drawn
in; matplotlib only frames the image with axes, titles and a legend or
colourbar. Drawing 80k points as a matplotlib scatter would be slow and would
hide the dense regions under the last points drawn.
"""
from __future__ import annotations

import io

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Colours of the cells not highlighted, and of cells that do not express a gene.
MUTED = "#c4c8cc"
# A sequential map that stays visible on light and dark backgrounds.
EXPRESSION_CMAP = "plasma_r"
DEFAULT_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
HIGHLIGHT_PALETTE = ["#c62828", "#6a1b9a", "#1565c0", "#ef6c00"]


@dataclass
class Theme:
    """Colours a figure is drawn in."""

    background: str
    text: str

    @classmethod
    def named(cls, name: str) -> Theme:
        if name == "dark":
            return cls(background="none", text="#d0d4d8")
        if name == "light":
            return cls(background="white", text="#263238")
        # Readable on both light and dark pages.
        return cls(background="none", text="#78868f")


def reduction_label(reduction: str) -> str:
    return reduction.split("_", 1)[1].upper() if "_" in reduction else reduction.upper()


def coordinates(adata: Any, reduction: str, dims: tuple[int, int] = (0, 1)) -> tuple[np.ndarray, np.ndarray]:
    if reduction not in adata.obsm:
        raise ValueError(f"No embedding {reduction!r}; the cells have {', '.join(adata.obsm)}.")
    coords = np.asarray(adata.obsm[reduction])
    return coords[:, dims[0]].astype(float), coords[:, dims[1]].astype(float)


def _symbol(name: Any) -> str:
    return str(name).split("_ENSG")[0]


def gene_values(adata: Any, gene: str) -> np.ndarray:
    """
    The expression of ``gene``, a var name or a symbol, in every cell. A gene
    of an opened file is read once and shared by every session and view of it.
    """
    return genes_values(adata, [gene])[0]


def genes_values(adata: Any, genes: list[str]) -> list[np.ndarray]:
    """The expression of each of ``genes`` in every cell, read together, as :func:`gene_values`."""
    from ..cache import gene_columns

    return gene_columns(adata, [_gene_index(adata, gene) for gene in genes])


def _gene_index(adata: Any, gene: str) -> int:
    if gene in adata.var_names:
        return adata.var_names.get_loc(gene)
    from .nodes import _symbol_column

    column = _symbol_column(adata)
    symbols = adata.var[column].map(_symbol) if column else pd.Series([], dtype=str)
    matches = np.flatnonzero(np.asarray(symbols == gene))
    if not len(matches):
        raise ValueError(f"No gene {gene!r} in the cells' var names or symbols.")
    return int(matches[0])


def _frame(x: np.ndarray, y: np.ndarray, **columns: Any) -> pd.DataFrame:
    return pd.DataFrame({"x": x, "y": y, **columns})


def _ranges(x: np.ndarray, y: np.ndarray, pad: float = 0.03) -> tuple[tuple[float, float], tuple[float, float]]:
    def span(v):
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        d = (hi - lo) * pad or 1.0
        return lo - d, hi + d

    return span(x), span(y)


def _pixels(ax: Any) -> tuple[int, int]:
    box = ax.get_window_extent()
    return max(int(box.width), 16), max(int(box.height), 16)


def _style(ax: Any, theme: Theme, reduction: str, ranges: tuple) -> None:
    label = reduction_label(reduction)
    ax.set_xlim(*ranges[0])
    ax.set_ylim(*ranges[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"{label}1", color=theme.text, fontsize=8)
    ax.set_ylabel(f"{label}2", color=theme.text, fontsize=8)
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_color(theme.text)
        spine.set_alpha(0.4)


def _shade_categories(ax, frame, ranges, colors: dict[str, str], how: str = "eq_hist"):
    import datashader as ds
    import datashader.transfer_functions as tf

    width, height = _pixels(ax)
    canvas = ds.Canvas(plot_width=width, plot_height=height, x_range=ranges[0], y_range=ranges[1])
    agg = canvas.points(frame, "x", "y", agg=ds.by("category", ds.count()))
    image = tf.spread(tf.shade(agg, color_key=colors, how=how, min_alpha=90), px=1)
    rgba = image.to_numpy().view(np.uint8).reshape(height, width, 4)
    ax.imshow(rgba, origin="lower", extent=(*ranges[0], *ranges[1]), aspect="auto", interpolation="nearest")


def _shade_values(ax, frame, ranges, vmin, vmax, cmap):
    import datashader as ds

    width, height = _pixels(ax)
    canvas = ds.Canvas(plot_width=width, plot_height=height, x_range=ranges[0], y_range=ranges[1])
    cells = canvas.points(frame, "x", "y", agg=ds.count()).to_numpy()
    background = np.zeros((height, width, 4))
    background[cells > 0] = (*_rgb(MUTED), 1.0)
    ax.imshow(background, origin="lower", extent=(*ranges[0], *ranges[1]), aspect="auto", interpolation="nearest")
    expressing = frame[frame["value"] > 0]
    peak = canvas.points(expressing, "x", "y", agg=ds.max("value")).to_numpy()
    return ax.imshow(
        np.ma.masked_invalid(peak), origin="lower", extent=(*ranges[0], *ranges[1]), aspect="auto",
        interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax,
    )


def _rgb(color: str) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    return to_rgb(color)


def category_colors(categories: list[str], palette: Any = None, highlight: list[str] | None = None) -> dict[str, str]:
    """
    A colour per category: the ``palette`` in order, or with ``highlight``
    strong colours for the highlighted categories and a muted grey for the rest.
    """
    if highlight:
        strong = iter(HIGHLIGHT_PALETTE * (len(highlight) // len(HIGHLIGHT_PALETTE) + 1))
        return {c: next(strong) if c in highlight else MUTED for c in categories}
    palette = list(palette or DEFAULT_PALETTE)
    palette = palette * (len(categories) // len(palette) + 1)
    return dict(zip(categories, palette))


def categorical(values: Any) -> bool:
    series = pd.Series(values)
    return isinstance(series.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(series)


def category_figure(
    adata: Any, reduction: str, color_by: str, *, highlight: list[str] | None = None,
    palette: Any = None, dims: tuple[int, int] = (0, 1), title: str = "",
    size: tuple[float, float] = (7.5, 5.0), dpi: int = 144, theme: str = "auto",
) -> Any:
    """A matplotlib figure of the cells on ``reduction``, coloured by the obs column ``color_by``."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    if color_by not in adata.obs.columns:
        raise ValueError(f"No obs column {color_by!r}.")
    style = Theme.named(theme)
    x, y = coordinates(adata, reduction, dims)
    values = adata.obs[color_by]
    if not categorical(values):
        return values_figure(adata, reduction, [color_by], dims=dims, title=title, size=size, dpi=dpi, theme=theme)
    labels = pd.Series(values).astype(str).fillna("NaN").to_numpy()
    categories = list(pd.Series(values).astype("category").cat.categories.astype(str))
    categories += [c for c in np.unique(labels) if c not in categories]
    missing = [c for c in (highlight or []) if c not in categories]
    if missing:
        raise ValueError(f"No {color_by} {', '.join(map(repr, missing))}; it has {', '.join(categories)}.")
    colors = category_colors(categories, palette, highlight)
    figure = Figure(figsize=size, dpi=dpi, facecolor=style.background, layout="constrained")
    ax = figure.add_subplot()
    ranges = _ranges(x, y)
    _style(ax, style, reduction, ranges)
    figure.canvas.draw()
    frame = _frame(x, y, category=pd.Categorical(labels, categories=categories))
    if highlight:
        # The highlighted cells are drawn over the others, not blended with them.
        rest = frame[~frame["category"].isin(highlight)]
        _shade_categories(ax, rest, ranges, colors)
        top = frame[frame["category"].isin(highlight)]
        _shade_categories(ax, top, ranges, colors)
    else:
        _shade_categories(ax, frame, ranges, colors)
    counts = pd.Series(labels).value_counts()
    order = [*(highlight or []), *(c for c in categories if c not in (highlight or []))]
    handles = [
        Patch(facecolor=colors[c], label=f"{c} ({counts.get(c, 0):,})") for c in order if counts.get(c, 0)
    ]
    legend = ax.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8,
        title=color_by, title_fontsize=8,
    )
    for text in [*legend.get_texts(), legend.get_title()]:
        text.set_color(style.text)
    if title:
        ax.set_title(title, color=style.text, fontsize=10)
    return figure


def values_figure(
    adata: Any, reduction: str, names: list[str], *, dims: tuple[int, int] = (0, 1), title: str = "",
    size: tuple[float, float | None] = (7.5, None), dpi: int = 144, theme: str = "auto",
    columns: int | None = None, cmap: str = EXPRESSION_CMAP, label: str = "",
) -> Any:
    """
    Small multiples of the cells on ``reduction``, one per gene or numeric obs
    column in ``names``, all on one colour scale with one colourbar. Without a
    height in ``size`` the panels are about square.
    """
    from matplotlib.figure import Figure

    if not names:
        raise ValueError("No genes to show.")
    style = Theme.named(theme)
    x, y = coordinates(adata, reduction, dims)
    genes = [n for n in names if n not in adata.obs.columns]
    expression = dict(zip(genes, genes_values(adata, genes)))
    values = [
        np.asarray(adata.obs[n], dtype=float) if n in adata.obs.columns else expression[n]
        for n in names
    ]
    vmax = max(float(np.nanpercentile(v[v > 0], 99)) if (v > 0).any() else 1.0 for v in values)
    columns = columns or (len(names) if len(names) <= 3 else 2 if len(names) == 4 else 3)
    rows = -(-len(names) // columns)
    if size[1] is None:
        size = (size[0], min(rows * size[0] * 0.85 / columns + 0.4, size[0] * 1.2))
    figure = Figure(figsize=size, dpi=dpi, facecolor=style.background, layout="constrained")
    axes = np.atleast_1d(figure.subplots(rows, columns, squeeze=False)).ravel()
    ranges = _ranges(x, y)
    for ax in axes:
        _style(ax, style, reduction, ranges)
    for ax in axes[len(names):]:
        ax.set_visible(False)
    figure.canvas.draw()
    mappable = None
    for ax, name, v in zip(axes, names, values):
        mappable = _shade_values(ax, _frame(x, y, value=np.nan_to_num(v)), ranges, 0.0, vmax, cmap)
        share = (v > 0).mean() * 100
        ax.set_title(f"{name}  ({share:.0f}% of cells)", color=style.text, fontsize=9)
    bar = figure.colorbar(mappable, ax=axes[: len(names)].tolist(), shrink=0.8, extend="max")
    bar.set_label(label or "Expression (max per pixel)", color=style.text, fontsize=8)
    bar.ax.tick_params(colors=style.text, labelsize=7)
    bar.outline.set_edgecolor(style.text)
    bar.outline.set_alpha(0.4)
    if title:
        figure.suptitle(title, color=style.text, fontsize=10)
    return figure


def png(figure: Any, dpi: int | None = None, tight: bool = False) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(
        buffer, format="png", dpi=dpi or figure.dpi, facecolor=figure.get_facecolor(),
        bbox_inches="tight" if tight else None,
    )
    return buffer.getvalue()


def cached_png(
    adata: Any, params: tuple, render: Callable[[], Any], dpi: int | None = None, tight: bool = False,
) -> bytes:
    """
    The PNG of the figure ``render`` draws of ``adata``, drawn once per opened
    file, cells and ``params`` (everything else the figure depends on) and
    shared by every session.
    """
    from ..cache import FIGURES, cells_key, resolve

    def draw():
        return png(render(), dpi=dpi, tight=tight)

    key, _, positions = resolve(adata)
    if key is None:
        return draw()
    return FIGURES.get_or_compute((key, "figure", cells_key(positions), params, dpi, tight), draw)
