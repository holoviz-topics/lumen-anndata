"""The embedding figure node's view in a FlowDash report block of a given height."""

import pytest

pytest.importorskip("playwright")
pytest.importorskip("lumen.flowdash")
pytest.importorskip("matplotlib")

import panel as pn
import panel_material_ui as pmui
import scanpy as sc

from lumen.flowdash.nodes import table_pipeline
from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from lumen_anndata.flowdash import EmbeddingFigureNode
from lumen_anndata.source import AnnDataSource

pytestmark = pytest.mark.ui


@pytest.fixture(scope="module")
def cells():
    source = AnnDataSource(adata=sc.datasets.pbmc68k_reduced(), sticky_selection=False)
    return table_pipeline(source, "obs", 100_000)


def _serve(page, view, width, height):
    # A report block: a fixed height that scrolls what does not fit (panel-flowdash#535), on a
    # Material UI paper, whose line height an inline image would overflow.
    host = pn.Column(view, width=width, height=height, scroll="y-auto", margin=0, css_classes=["host"])
    serve_component(page, pmui.Paper(host))
    image = page.locator(".host img").first
    expect(image).to_be_visible(timeout=20_000)
    wait_until(lambda: image.evaluate("img => img.complete && img.naturalWidth > 0"), page)
    return page.locator(".host").first, image


def _rendered(image):
    """The box of the picture drawn inside the img element, which letterboxes it."""
    return image.evaluate("""img => {
        const r = img.getBoundingClientRect();
        const scale = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
        const w = img.naturalWidth * scale, h = img.naturalHeight * scale;
        return {x: r.x + (r.width - w) / 2, y: r.y + (r.height - h) / 2, width: w, height: h};
    }""")


def _inside(inner, outer):
    return (
        inner["x"] >= outer["x"] - 1 and inner["y"] >= outer["y"] - 1
        and inner["x"] + inner["width"] <= outer["x"] + outer["width"] + 1
        and inner["y"] + inner["height"] <= outer["y"] + outer["height"] + 1
    )


@pytest.mark.parametrize("width,height", [(1000, 620), (1000, 360), (480, 620)])
def test_the_gene_maps_fit_their_block(page, cells, width, height):
    node = EmbeddingFigureNode(pipeline=cells, genes=["CD79A", "NKG7", "LYZ", "CST3"], max_genes=4)
    host, image = _serve(page, node._object, width, height)

    wait_until(lambda: _inside(_rendered(image), host.bounding_box()), page)
    assert not host.evaluate("el => el.scrollHeight > el.clientHeight + 1")
    # Undistorted, and as large as the block allows in one direction.
    picture = _rendered(image)
    natural = image.evaluate("img => img.naturalWidth / img.naturalHeight")
    assert picture["width"] / picture["height"] == pytest.approx(natural, rel=0.01)
    box = host.bounding_box()
    assert max(picture["width"] / box["width"], picture["height"] / box["height"]) > 0.94


def test_a_category_map_fills_the_width_of_a_tall_block(page, cells):
    node = EmbeddingFigureNode(pipeline=cells, color_by="bulk_labels", highlight=["Dendritic"])
    host, image = _serve(page, node._object, 800, 900)

    wait_until(lambda: _inside(_rendered(image), host.bounding_box()), page)
    side_margins = 2 * node._object.margin[1]
    assert _rendered(image)["width"] == pytest.approx(host.bounding_box()["width"] - side_margins, abs=2)
