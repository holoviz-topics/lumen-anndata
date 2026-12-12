"""The manifold map node's view in a FlowDash-sized container."""

import pytest

pytest.importorskip("playwright")
pytest.importorskip("lumen.flowdash")

import panel as pn
import scanpy as sc

from lumen.flowdash.nodes import table_pipeline
from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from lumen_anndata.flowdash import ManifoldMapNode
from lumen_anndata.source import AnnDataSource

pytestmark = pytest.mark.ui

HEIGHT = 420


@pytest.fixture
def view():
    source = AnnDataSource(adata=sc.datasets.pbmc68k_reduced(), sticky_selection=False)
    return ManifoldMapNode(pipeline=table_pipeline(source, "obs", 100_000))._object


def _serve(page, view, width):
    host = pn.Column(view, width=width, height=HEIGHT, css_classes=["host"])
    serve_component(page, host)
    canvas = page.locator(".bk-Canvas").first
    expect(canvas).to_be_visible(timeout=20_000)
    return page.locator(".host").first, canvas


def _inside(inner, outer):
    return (
        inner["x"] >= outer["x"] - 1 and inner["y"] >= outer["y"] - 1
        and inner["x"] + inner["width"] <= outer["x"] + outer["width"] + 1
        and inner["y"] + inner["height"] <= outer["y"] + outer["height"] + 1
    )


@pytest.mark.parametrize("width", [1000, 480])
def test_the_map_fits_its_container(page, view, width):
    host, canvas = _serve(page, view, width)
    wait_until(lambda: canvas.bounding_box()["height"] > HEIGHT / 2, page)
    wait_until(lambda: _inside(canvas.bounding_box(), host.bounding_box()), page)


@pytest.mark.parametrize("width", [1000, 480])
def test_the_controls_open_over_the_map(page, view, width):
    _, canvas = _serve(page, view, width)
    wait_until(lambda: canvas.bounding_box()["height"] > HEIGHT / 2, page)
    size = canvas.bounding_box()
    controls = page.get_by_text("Show Labels")
    expect(controls).to_be_hidden()

    page.get_by_label("Show or hide the controls").click()
    expect(controls).to_be_visible()
    # The drawer covers the plot rather than squeezing it.
    assert canvas.bounding_box() == size

    page.keyboard.press("Escape")
    expect(controls).to_be_hidden()
