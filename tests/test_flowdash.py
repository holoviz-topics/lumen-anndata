"""lumen-anndata's FlowDash nodes, agent tools and starter dashboard."""

import hashlib

from types import SimpleNamespace

import pytest

pytest.importorskip("lumen.flowdash")
pytest.importorskip("panel_flowdash")

import holoviews as hv
import scanpy as sc
import scipy.sparse as sp

from bokeh.models import Legend
from lumen.agent import _graph
from lumen.flowdash import COMPONENTS as LUMEN_COMPONENTS, SOURCE_ID, TABLE_ID
from lumen.flowdash.nodes import bind_source, filtered_pipeline, table_pipeline
from lumen.sources.duckdb import DuckDBSource
from panel_flowdash import DashboardModel, FlowDash
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.views import VEGALITE_ID, VIEW_COMPONENTS
from pydantic_ai import ModelRetry

from lumen_anndata.flowdash import (
    CLUSTERMAP_ID, COMPONENTS, LEIDEN_ID, MANIFOLD_MAP_ID, TRACKSPLOT_ID,
    ClustermapNode, LeidenNode, ManifoldMapNode, TracksplotNode,
    app as app_module, nodes as nodes_module, pipeline_adata,
)
from lumen_anndata.flowdash.agent import (
    add_clustermap, add_leiden, add_manifold_map, add_selection_sql,
    add_tracksplot, describe_cells,
)
from lumen_anndata.flowdash.app import anndata_sources, starter_dashboard
from lumen_anndata.source import AnnDataSource


@pytest.fixture(scope="module")
def adata():
    return sc.datasets.pbmc68k_reduced()


@pytest.fixture(params=["in_memory", "backed"])
def source(request, adata, tmp_path):
    """The cells in memory, or opened backed from a file that nothing may write to."""
    if request.param == "in_memory":
        yield AnnDataSource(adata=adata.copy(), sticky_selection=False)
        return
    path = tmp_path / "pbmc68k_reduced.h5ad"
    adata.write_h5ad(path)
    written = hashlib.sha256(path.read_bytes()).hexdigest()
    source = AnnDataSource(adata=str(path), backed=True, sticky_selection=False)
    assert source._adata_store.isbacked
    yield source
    assert hashlib.sha256(path.read_bytes()).hexdigest() == written


@pytest.fixture
def cells(source):
    return table_pipeline(source, "obs", 100_000)


@pytest.fixture
def dendritic(cells):
    return filtered_pipeline(cells, "bulk_labels", ["Dendritic"])


def test_pipeline_adata_keeps_the_cells_a_filter_keeps(cells, dendritic):
    assert pipeline_adata(cells).n_obs == 700
    subset = pipeline_adata(dendritic)
    assert subset.n_obs == 240 and set(subset.obs["bulk_labels"]) == {"Dendritic"}


def test_pipeline_adata_ignores_the_row_limit(source):
    assert pipeline_adata(table_pipeline(source, "obs", 10)).n_obs == 700


def test_pipeline_adata_needs_an_anndata_source():
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a"})
    with pytest.raises(ValueError, match="over an AnnData source"):
        pipeline_adata(table_pipeline(source, "t"))


@pytest.mark.parametrize("sticky", [True, False])
def test_a_filtered_query_narrows_later_ones_only_when_sticky(adata, sticky):
    source = AnnDataSource(adata=adata.copy(), sticky_selection=sticky)
    source.get("obs", bulk_labels=["Dendritic"])
    assert len(source.get("obs")) == (240 if sticky else 700)


def test_manifold_map_passes_every_cell_until_a_selection(cells):
    import holoviews as hv

    node = ManifoldMapNode(pipeline=cells, color_by="bulk_labels")
    assert node._error is None and node.selected() is cells
    view = node._object
    node._select(view, hv.dim(str(view.current_kdims()[0])) > 0)
    selected = node.selected()
    expected = int((pipeline_adata(cells).obsm["X_umap"][:, 0] > 0).sum())
    assert pipeline_adata(selected).n_obs == len(selected.data) == expected
    node._select(view, None)
    assert node.selected() is cells


def _counted(source):
    return int(source.execute("SELECT COUNT(*) AS n FROM selected_cells")["n"].iloc[0])


def test_manifold_map_selected_source_follows_the_selection(cells, dendritic):
    import holoviews as hv

    node = ManifoldMapNode(pipeline=cells)
    assert _counted(node.selected_source()) == 700
    view = node._object
    node._select(view, hv.dim(str(view.current_kdims()[0])) > 0)
    assert _counted(node.selected_source()) == len(node.selected().data) < 700
    node._select(view, None)
    assert _counted(node.selected_source()) == 700
    assert _counted(ManifoldMapNode(pipeline=dendritic).selected_source()) == 240


def test_concurrent_readers_of_two_selections_share_one_copy_of_the_cells(source, cells, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from lumen.flowdash.nodes import compile_sql

    names = [str(obs_id) for obs_id in pipeline_adata(cells).obs_names]
    first, second = ManifoldMapNode(pipeline=cells), ManifoldMapNode(pipeline=cells)
    copies = []
    monkeypatch.setattr(AnnDataSource, "_register_tables", lambda self, tables: copies.extend(tables))

    def count(i):
        k = (100, 600)[i % 2]
        selection = (first, second)[i % 2]._cells_source(names[:k])
        result = compile_sql(selection, "SELECT COUNT(*) AS n FROM selected_cells", f"count_{i}")
        return k, int(result.data["n"].iloc[0])

    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(count, range(32)))

    assert all(k == n for k, n in counts)
    assert copies == []
    # Each set of cell ids is registered once, however many sources read it.
    assert sum(name.startswith("_obs_ids_") for name in source._registrations[1]) == 2


def test_only_the_latest_id_tables_stay_registered(source, monkeypatch):
    from lumen_anndata import source as source_module

    monkeypatch.setattr(source_module, "MAX_ID_TABLES", 2)
    first = source.ids_table(["a"])
    assert source.ids_table(["a"]) == first
    source.ids_table(["b"])
    source.ids_table(["c"])
    tables = set(source.execute("SELECT view_name FROM duckdb_views()")["view_name"])
    assert first not in tables and first not in source._registrations[1]
    assert source.execute(f'SELECT * FROM "{source.ids_table(["c"])}"')["obs_id"].tolist() == ["c"]


def test_manifold_map_fills_its_tile_and_sits_flat_on_it(cells):
    view = ManifoldMapNode(pipeline=cells)._object
    assert view.__panel__().sizing_mode == "stretch_both"
    figure = hv.render(view._plot_view())
    assert figure.background_fill_alpha == 0 and figure.border_fill_alpha == 0
    assert figure.min_width == figure.min_height == nodes_module.MAP_MIN_SIZE


def test_manifold_map_opens_its_controls_over_the_plot(cells):
    view = ManifoldMapNode(pipeline=cells)._object
    assert view.controls == "drawer"
    assert not view.drawer_open


def test_manifold_map_legend_sits_below_the_cells(cells):
    view = ManifoldMapNode(pipeline=cells, color_by="bulk_labels")._object
    figure = hv.render(view._plot_view())
    assert any(isinstance(item, Legend) for item in figure.below)
    assert not any(isinstance(item, Legend) for item in figure.center)


def test_manifold_map_reports_an_unknown_colour(cells):
    node = ManifoldMapNode(pipeline=cells, color_by="nope")
    assert node._error.startswith("No color by 'nope'")


def test_leiden_clusters_the_filtered_cells(dendritic):
    node = LeidenNode(pipeline=dendritic, resolution=0.5)
    assert node._error is None
    clustered = node.clustered()
    assert "leiden_0.5" in clustered.data.columns and len(clustered.data) == 240
    assert node.__flowdash_preview__().endswith("of 240 cells in column leiden_0.5")


def test_leiden_on_every_cell_of_a_backed_file_reads_no_x(adata, tmp_path, no_x_reads):
    pytest.importorskip("leidenalg")
    path = tmp_path / "pbmc68k_reduced.h5ad"
    # Stored as CSR, as no_x_reads guards only sparse reads of a backed X.
    stored = adata.copy()
    stored.X = sp.csr_matrix(stored.X)
    raw = stored.raw.to_adata()
    raw.X = sp.csr_matrix(raw.X)
    stored.raw = raw
    stored.write_h5ad(path)
    expected = LeidenNode(pipeline=table_pipeline(AnnDataSource(adata=adata.copy()), "obs", 100_000)).clustered()
    source = AnnDataSource(adata=str(path), backed=True)
    with no_x_reads():
        node = LeidenNode(pipeline=table_pipeline(source, "obs", 100_000))
        clustered = node.clustered()
        assert node._error is None and len(clustered.data) == adata.n_obs
    # The clustered source reads X from the same file, rather than from a copy it wrote.
    assert clustered.source._lumen_filename == str(path) and clustered.source._adata_store.isbacked
    assert (clustered.data["leiden_1.0"] == expected.data["leiden_1.0"]).all()


def test_tracksplot_ranks_the_groups_it_is_given(dendritic):
    clustered = LeidenNode(pipeline=dendritic, resolution=0.5).clustered()
    node = TracksplotNode(pipeline=clustered, groupby="leiden_0.5", n_genes=2)
    assert node._error is None
    assert node.__flowdash_preview__().startswith("Top 2 genes of each of")
    missing = TracksplotNode(pipeline=clustered, groupby="nope")
    assert missing._error.startswith("No obs column 'nope'")


def test_clustermap_refuses_too_many_cells(cells, dendritic, monkeypatch):
    monkeypatch.setattr(nodes_module, "CLUSTERMAP_MAX_CELLS", 300)
    assert "too many to cluster" in ClustermapNode(pipeline=cells)._error
    assert ClustermapNode(pipeline=dendritic)._error is None


def test_expression_matrices_are_told_apart(adata):
    assert nodes_module._matrix_kind(adata.X) == "scaled"
    assert nodes_module._matrix_kind(adata.raw.X) == "log"
    assert nodes_module._matrix_kind((abs(adata.X) * 100).round()) == "counts"


def test_starter_dashboard_colours_by_annotations_and_hides_the_plumbing(source):
    dashboard = starter_dashboard(source)
    items = {item["instance_id"]: item for item in dashboard["items"]}
    assert items["cell_map"]["config"] == {"reduction": "X_umap", "color_by": "bulk_labels"}
    # The counts follow what is selected on the map.
    assert "FROM selected_cells" in items["cells_per_group"]["config"]["sql"]
    assert {
        "source": "cell_map", "source_port": "selected_source",
        "target": "cells_per_group", "target_port": "source",
    } in dashboard["edges"]
    assert {
        "source": "cells_per_group", "source_port": "result",
        "target": "cells_per_group_chart", "target_port": "data",
    } in dashboard["edges"]
    assert {
        "source": "cells", "source_port": "pipeline",
        "target": "cell_map", "target_port": "pipeline",
    } in dashboard["edges"]
    shown ={t["instance_id"] for t in dashboard["tile_layout"] if t["visible"]}
    assert shown == {"cell_map", "cells_per_group_chart"}
    assert items["cells_per_group_chart"]["component_id"] == VEGALITE_ID


def test_the_starter_dashboard_loads_with_the_map_fed_and_the_chart_holding_the_counts(source):
    editor = FlowDash(components={**LUMEN_COMPONENTS, **COMPONENTS, **VIEW_COMPONENTS})
    bind_source(editor, source, "data")
    editor.load_model(DashboardModel.from_dict({**starter_dashboard(source), "dashboard_id": "s", "user_id": "u"}))
    nodes = editor._component_instances
    assert not editor._unresolved_edges
    assert nodes["cell_map"].pipeline is not None
    assert len(nodes["cells_per_group_chart"].data.data) > 0


@pytest.fixture
def ctx(source):
    editor = FlowDash(components={**LUMEN_COMPONENTS, **COMPONENTS})
    ops = DashboardOps(editor)
    bind_source(editor, source, "data")
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "obs"}, name="cells")
    ops.connect("data.source", "cells.source")
    return SimpleNamespace(deps=FlowDashDeps(ops))


def _components(ctx):
    return {node["name"]: node["component"] for node in ctx.deps.ops.nodes()}


def test_describe_cells(ctx):
    text = describe_cells(ctx, "cells")
    assert "700 cells and 765 genes." in text
    assert "X_umap" in text and "bulk_labels (10 groups)" in text


def test_the_tools_place_and_wire_the_nodes(ctx):
    assert "selected" in add_manifold_map(ctx, "cells", "cell_map", color_by="bulk_labels")
    assert "clusters in the obs column 'leiden_1.0'" in add_leiden(ctx, "cell_map", "clusters")
    assert "tracksplot 'markers'" in add_tracksplot(ctx, "clusters", "markers", groupby="leiden_1.0")
    assert _components(ctx)["cell_map"] == MANIFOLD_MAP_ID
    assert _components(ctx)["clusters"] == LEIDEN_ID
    assert _components(ctx)["markers"] == TRACKSPLOT_ID


def test_the_tools_check_what_they_are_given(ctx, monkeypatch):
    with pytest.raises(ModelRetry, match="No node 'nothing'"):
        add_manifold_map(ctx, "nothing", "map")
    with pytest.raises(ModelRetry, match="outputs no cells"):
        add_leiden(ctx, "data", "clusters")
    with pytest.raises(ModelRetry, match="No obs column or gene 'nope'"):
        add_manifold_map(ctx, "cells", "map", color_by="nope")
    with pytest.raises(ModelRetry, match="No embedding 'X_tsne'"):
        add_manifold_map(ctx, "cells", "map", reduction="X_tsne")
    monkeypatch.setattr("lumen_anndata.flowdash.agent.CLUSTERMAP_MAX_CELLS", 300)
    with pytest.raises(ModelRetry, match="700 cells"):
        add_clustermap(ctx, "cells", "heatmap")
    assert "heatmap" not in _components(ctx) and CLUSTERMAP_ID not in _components(ctx).values()


async def test_a_sql_node_on_a_map_follows_its_selection(ctx):
    import holoviews as hv

    add_manifold_map(ctx, "cells", "cell_map")
    sql = "SELECT bulk_labels, COUNT(*) AS cells FROM selected_cells GROUP BY 1"
    assert "follows the selection" in await add_selection_sql(ctx, "cell_map", "per_label", sql)
    ops = ctx.deps.ops
    total = lambda: int(_graph.output(ops, "per_label", "data")["cells"].sum())  # noqa: E731
    assert total() == 700
    node = ops.editor._component_instances["cell_map"]
    node._select(node._object, hv.dim(str(node._object.current_kdims()[0])) > 0)
    assert total() == len(node.selected().data) < 700
    with pytest.raises(ModelRetry, match="No manifold map 'cells'"):
        await add_selection_sql(ctx, "cells", "nope", sql)


@pytest.mark.parametrize("sensitive, held", [
    ([], set()),
    ([LEIDEN_ID], {"add_leiden"}),
    ([CLUSTERMAP_ID, TRACKSPLOT_ID], {"add_clustermap", "add_tracksplot"}),
    (["AnnData/*"], {"add_manifold_map", "add_leiden", "add_tracksplot", "add_clustermap"}),
])
def test_a_sensitive_anndata_component_holds_back_the_tool_placing_it(adata, tmp_path, sensitive, held):
    from lumen_anndata.flowdash.app import build_routes

    app = build_routes(
        [adata.copy()], db_path=tmp_path / "dash.db", agent_model="test", seed=False,
        agent_sensitive_components=sensitive,
    )["/"]()
    session = app.agent_session
    tools = ("add_manifold_map", "add_leiden", "add_tracksplot", "add_clustermap", "add_selection_sql")
    for policy in (session.approval_policy(), *(runner.approval_policy for runner in session.runners)):
        assert {tool for tool in tools if policy.requires_approval(tool, {})} == held


async def test_both_agents_get_the_anndata_tools_without_a_factory_of_their_own(adata, tmp_path):
    from lumen_anndata.flowdash.app import _offers_agent_tools, build_routes

    if not _offers_agent_tools():
        pytest.skip("panel-flowdash without agent toolsets")

    app = build_routes([adata.copy()], db_path=tmp_path / "dash.db", agent_model="test", seed=False)["/"]()
    session = app.agent_session
    assert session.explore_runner is not None
    for runner in session.runners:
        (guarded,) = session.extensions.for_run(runner._surface, runner.agent)
        toolset = getattr(guarded, "wrapped", guarded)
        names = {name for child in toolset.toolsets for name in getattr(child, "tools", {})}
        assert {"describe_cells", "add_manifold_map", "add_selection_sql"} <= names


def test_a_node_of_other_data_is_refused_with_how_to_get_cells(ctx, monkeypatch):
    def not_cells(_pipeline):
        raise ValueError("Expected a pipeline over an AnnData source; 'cells' comes from a DuckDBSource.")

    monkeypatch.setattr("lumen_anndata.flowdash.agent.pipeline_adata", not_cells)
    with pytest.raises(ModelRetry, match=r"DuckDBSource\. .*SELECT \* FROM obs"):
        add_manifold_map(ctx, "cells", "map")


def test_anndata_sources_opens_an_h5ad_file_itself(adata, tmp_path, monkeypatch):
    monkeypatch.setattr(AnnDataSource.param.backed_threshold, "default", 0)
    loads = []
    load_adata = app_module.load_adata
    monkeypatch.setattr(app_module, "load_adata", lambda data: loads.append(data) or load_adata(data))
    path = tmp_path / "atlas.h5ad"
    adata.write_h5ad(path)
    temp_files = {key for key, (_, is_temp) in AnnDataSource._opened.items() if is_temp}

    [source] = anndata_sources([path])
    assert source._lumen_filename == str(path)
    assert source._adata_store.isbacked
    assert not source.sticky_selection
    assert {key for key, (_, is_temp) in AnnDataSource._opened.items() if is_temp} <= temp_files
    assert loads == []

    [example] = anndata_sources(["pbmc68k_reduced"])
    assert loads == ["pbmc68k_reduced"]
    assert not example._adata_store.isbacked
