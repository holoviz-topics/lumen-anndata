"""Static, datashaded pictures of embeddings, and how the nodes give them to exports."""

import io

import numpy as np
import pytest

pytest.importorskip("lumen.flowdash")
pytest.importorskip("panel_flowdash")
pytest.importorskip("matplotlib")

import scanpy as sc

from lumen.flowdash.nodes import filtered_pipeline, table_pipeline
from panel_flowdash.export import Chart, ExportContext

from lumen_anndata.flowdash import EmbeddingFigureNode, ManifoldMapNode, static
from lumen_anndata.source import AnnDataSource


@pytest.fixture(scope="module")
def adata():
    return sc.datasets.pbmc68k_reduced()


@pytest.fixture
def cells(adata):
    return table_pipeline(AnnDataSource(adata=adata.copy(), sticky_selection=False), "obs", 100_000)


def _image(data: bytes) -> np.ndarray:
    from matplotlib.image import imread

    assert data.startswith(b"\x89PNG")
    return imread(io.BytesIO(data), format="png")


def _has_colour(image: np.ndarray, hex_colour: str) -> bool:
    from matplotlib.colors import to_rgb

    rgb = np.array(to_rgb(hex_colour))
    return bool((np.abs(image[..., :3] - rgb).max(axis=-1) < 0.04).any())


def test_manifold_map_exports_a_datashaded_png(cells):
    node = ManifoldMapNode(pipeline=cells, color_by="bulk_labels")
    blocks = node.__export__(ExportContext(format="html", node="cell_map"))
    assert isinstance(blocks, Chart) and blocks.node == "cell_map"
    image = _image(blocks.png)
    assert image.shape[1] == int(7.5 * 200)
    # White page with the map's first category colour on it.
    assert _has_colour(image, "#ffffff")
    palette = node._object.colormap
    assert _has_colour(image, palette[0])


def test_manifold_map_without_cells_falls_back():
    assert ManifoldMapNode().__export__(ExportContext()) is None


def test_embedding_figure_highlights_categories(cells):
    node = EmbeddingFigureNode(pipeline=cells, color_by="bulk_labels", highlight=["Dendritic"])
    assert node._error is None
    assert node.__flowdash_preview__() == "700 cells on X_umap, coloured by bulk_labels"
    image = _image(node.__export__(ExportContext(node="lineage")).png)
    assert _has_colour(image, static.HIGHLIGHT_PALETTE[0]) and _has_colour(image, static.MUTED)
    assert not _has_colour(image, static.DEFAULT_PALETTE[0])


def test_embedding_figure_names_a_missing_highlight(cells):
    node = EmbeddingFigureNode(pipeline=cells, color_by="bulk_labels", highlight=["Nope"])
    assert "No bulk_labels 'Nope'" in node._error


def test_embedding_figure_draws_genes_on_one_scale(cells):
    node = EmbeddingFigureNode(pipeline=cells, genes=["CD79A", "NKG7", "LYZ", "CST3", "MS4A1"], max_genes=4)
    assert node._error is None
    assert node._gene_list() == ["CD79A", "NKG7", "LYZ", "CST3"]
    figure = node._figure((7.5, 4.5), 72, "light")
    maps = [ax for ax in figure.axes if ax.get_title()]
    assert len(maps) == 4
    # One colourbar for all four maps, so they share a scale.
    scales = {im.get_clim() for ax in maps for im in ax.get_images() if im.get_array().ndim == 2}
    assert len(scales) == 1


def test_embedding_figure_fits_the_height_it_is_given(cells):
    node = EmbeddingFigureNode(pipeline=cells, genes=["CD79A", "NKG7", "LYZ", "CST3"], max_genes=4)
    view = node._object
    # A 2x2 grid is taller than a 760x520 tile at its width, so it fills the
    # tile both ways and the pane fits the picture inside at its aspect.
    assert view.sizing_mode == "stretch_both"
    assert view.fixed_aspect
    assert 'object-fit: contain' in view._transform_object(view.object)["object"]


def test_embedding_figure_follows_the_cells_it_is_given(cells):
    dendritic = filtered_pipeline(cells, "bulk_labels", ["Dendritic"])
    node = EmbeddingFigureNode(pipeline=dendritic, genes="CST3")
    assert node.__flowdash_preview__() == "240 cells on X_umap, expression of CST3"


def test_embedding_figure_needs_genes_or_a_column(cells):
    assert "Connect genes, or set color_by" in EmbeddingFigureNode(pipeline=cells)._error


def test_gene_values_reads_cellxgene_symbols(adata):
    sub = adata[:, :3].copy()
    sub.var["feature_name"] = [f"G{i}_ENSG0000{i}" for i in range(3)]
    sub.var_names = [f"ENSG0000{i}" for i in range(3)]
    assert np.allclose(static.gene_values(sub, "G1"), np.asarray(sub.X[:, 1]).ravel())
    with pytest.raises(ValueError, match="No gene 'G9'"):
        static.gene_values(sub, "G9")
