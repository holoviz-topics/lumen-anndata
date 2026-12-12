"""Results computed from opened AnnData files and shared across sessions."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from lumen_anndata import cache
from lumen_anndata.cache import LRUCache
from lumen_anndata.operations import AnnDataOperation
from lumen_anndata.source import AnnDataSource

from .test_source import _SessionContext, sessions  # noqa: F401


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(AnnDataSource, "_opened", {})
    monkeypatch.setattr(AnnDataSource, "_versions", {})
    cache.clear()
    yield
    cache.clear()


@pytest.fixture
def atlas():
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(1, size=(40, 6)).astype(np.float32))
    obs = pd.DataFrame(
        {"cell_type": pd.Categorical(rng.choice(["B", "T", "NK"], size=40))},
        index=[f"cell_{i}" for i in range(40)],
    )
    var = pd.DataFrame({"feature_name": [f"G{i}" for i in range(6)]}, index=[f"ENSG{i}" for i in range(6)])
    adata = ad.AnnData(X, obs=obs, var=var)
    adata.obsm["X_umap"] = rng.normal(size=(40, 2))
    return adata


@pytest.fixture
def atlas_path(atlas, tmp_path):
    path = str(tmp_path / "atlas.h5ad")
    atlas.write_h5ad(path)
    return path


@pytest.fixture
def column_reads(monkeypatch):
    reads = []
    dense_column = cache._dense_column

    def counting(matrix, index):
        reads.append(index)
        return dense_column(matrix, index)

    monkeypatch.setattr(cache, "_dense_column", counting)
    return reads


def test_lru_cache_drops_the_least_recently_used_entry():
    lru = LRUCache(max_items=2, max_bytes=1000)
    lru.set("a", b"1")
    lru.set("b", b"2")
    lru.get("a")
    lru.set("c", b"3")
    assert list(lru._entries) == ["a", "c"]


def test_lru_cache_stays_under_its_byte_bound():
    lru = LRUCache(max_items=10, max_bytes=100)
    lru.set("a", np.zeros(8))  # 64 bytes
    lru.set("b", np.zeros(8))
    assert list(lru._entries) == ["b"] and lru._bytes == 64
    lru.set("huge", np.zeros(100))
    assert list(lru._entries) == ["b"]


def test_lru_cache_evicts_by_key():
    lru = LRUCache(max_items=10, max_bytes=1000)
    lru.set(("x", 1), b"1")
    lru.set(("y", 1), b"22")
    lru.evict(lambda key: key[0] == "x")
    assert len(lru) == 1 and lru._bytes == 2


def test_all_cells_returns_the_opened_anndata_without_slicing(atlas_path):
    source = AnnDataSource(adata=atlas_path, sticky_selection=False)
    assert source.get("obs", return_type="anndata") is source._adata_store

    # A selection that names every cell, as a manifold map's unselected output does.
    source._obs_ids_selected = list(source._adata_store.obs_names)[::-1]
    assert source.get("obs", return_type="anndata") is source._adata_store


def test_a_filter_that_keeps_every_cell_does_not_slice(atlas_path):
    source = AnnDataSource(adata=atlas_path, sticky_selection=False)
    everything = source.get("obs", return_type="anndata", cell_type=["B", "T", "NK"])
    assert everything is source._adata_store
    b_cells = source.get("obs", return_type="anndata", cell_type="B")
    assert b_cells.is_view and (b_cells.obs["cell_type"] == "B").all()


def test_operations_never_get_the_opened_anndata(atlas_path):
    class Mark(AnnDataOperation):
        def __call__(self, adata):
            adata.obs["marked"] = True
            return adata

    source = AnnDataSource(adata=atlas_path, operations=[Mark.instance()])
    marked = source.get("obs", return_type="anndata")
    assert marked is not source._adata_store
    assert "marked" not in source._adata_store.obs


def test_a_gene_is_read_once_for_every_session_and_view(atlas_path, column_reads):
    from lumen_anndata.flowdash import static

    first = AnnDataSource(adata=atlas_path)
    second = first.create_sql_expr_source({"obs": "SELECT * FROM obs"})
    full = static.gene_values(first.get("obs", return_type="anndata"), "G2")
    again = static.gene_values(second.get("obs", return_type="anndata"), "ENSG2")
    assert column_reads == [2]
    np.testing.assert_array_equal(full, again)

    adata = first._adata_store
    view = adata[adata.obs["cell_type"] == "B", ["ENSG4", "ENSG2"]]
    values = static.gene_values(view, "G2")
    assert column_reads == [2]
    np.testing.assert_array_equal(values, np.asarray(view.X[:, 1].todense()).ravel())


def test_a_copy_is_not_cached(atlas_path, column_reads):
    from lumen_anndata.flowdash import static

    source = AnnDataSource(adata=atlas_path)
    copy = source._adata_store.copy()
    static.gene_values(copy, "G1")
    static.gene_values(copy, "G1")
    assert column_reads == [1, 1]


def test_reopening_a_file_gets_a_new_version(atlas, atlas_path, column_reads):
    from lumen_anndata.flowdash import static

    source = AnnDataSource(adata=atlas_path)
    old_key = AnnDataSource.file_key(source._adata_store)
    old = static.gene_values(source._adata_store, "G0")

    # The file is replaced on disk and opened again, as a refreshed upload is.
    changed = atlas.copy()
    changed.X = changed.X * 10
    changed.write_h5ad(atlas_path)
    AnnDataSource._close(atlas_path)
    reopened = AnnDataSource(adata=atlas_path)

    new_key = AnnDataSource.file_key(reopened._adata_store)
    assert new_key[0] == old_key[0] and new_key != old_key
    np.testing.assert_array_equal(static.gene_values(reopened._adata_store, "G0"), old * 10)
    assert column_reads == [0, 0]
    assert AnnDataSource.file_key(source._adata_store) is None


def test_new_data_for_an_opened_path_evicts_the_old_entries(atlas, atlas_path):
    from lumen_anndata.flowdash import static

    source = AnnDataSource(adata=atlas_path)
    static.gene_values(source._adata_store, "G0")
    assert len(cache.GENE_COLUMNS) == 1

    AnnDataSource._open((atlas_path, False), atlas.copy(), False)
    assert len(cache.GENE_COLUMNS) == 0


def test_closing_a_session_evicts_its_temp_files_entries(sessions, atlas, atlas_path):  # noqa: F811
    from lumen_anndata.flowdash import static

    on_disk = AnnDataSource(adata=atlas_path)
    static.gene_values(on_disk._adata_store, "G0")
    with sessions.open("a"):
        uploaded = AnnDataSource(adata=atlas.copy())
    temp = uploaded._lumen_filename
    static.gene_values(uploaded._adata_store, "G0")
    assert {key[0][0] for key in cache.GENE_COLUMNS._entries} == {atlas_path, temp}

    sessions.destroy("a")

    assert {key[0][0] for key in cache.GENE_COLUMNS._entries} == {atlas_path}
    assert (temp, False) not in AnnDataSource._versions


def test_embedding_figures_are_drawn_once_for_every_session(atlas_path, monkeypatch):
    pytest.importorskip("lumen.flowdash")
    pytest.importorskip("matplotlib")
    from lumen.flowdash.nodes import filtered_pipeline, table_pipeline

    from lumen_anndata.flowdash import EmbeddingFigureNode, static

    renders = []
    png = static.png
    monkeypatch.setattr(static, "png", lambda figure, **kw: renders.append(figure) or png(figure, **kw))

    def figure(source, **params):
        node = EmbeddingFigureNode(pipeline=table_pipeline(source, "obs", 1000), **params)
        assert node._error is None, node._error
        return node._object.object

    first = AnnDataSource(adata=atlas_path, sticky_selection=False)
    second = first.create_sql_expr_source({"obs": "SELECT * FROM obs"})
    shown = figure(first, color_by="cell_type")
    assert figure(second, color_by="cell_type") == shown
    assert len(renders) == 1

    figure(second, color_by="cell_type", highlight=["B"])
    figure(second, genes=["G1"])
    assert len(renders) == 3

    b_cells = filtered_pipeline(table_pipeline(second, "obs", 1000), "cell_type", ["B"])
    node = EmbeddingFigureNode(pipeline=b_cells, color_by="cell_type")
    assert node._error is None and node._object.object != shown
    assert len(renders) == 4


def test_a_file_rewritten_on_disk_is_read_again(atlas, atlas_path, column_reads):
    from lumen_anndata.flowdash import static

    source = AnnDataSource(adata=atlas_path)
    old_key = AnnDataSource.file_key(source._adata_store)
    old = static.gene_values(source._adata_store, "G0")

    changed = atlas.copy()
    changed.X = changed.X * 10
    changed.write_h5ad(atlas_path)
    refreshed = AnnDataSource(adata=atlas_path)

    assert refreshed._adata_store is not source._adata_store
    assert AnnDataSource.file_key(refreshed._adata_store) != old_key
    np.testing.assert_array_equal(static.gene_values(refreshed._adata_store, "G0"), old * 10)
    assert column_reads == [0, 0]

    again = AnnDataSource(adata=atlas_path)
    assert again._adata_store is refreshed._adata_store


def test_a_closed_file_is_not_opened_again_by_its_key(atlas_path):
    source = AnnDataSource(adata=atlas_path)
    adata = source._adata_store
    # A session closes the file while another thread holds the AnnData.
    AnnDataSource._versions.pop((atlas_path, False))
    assert AnnDataSource.file_key(adata) is None
    assert (atlas_path, False) not in AnnDataSource._versions


@pytest.fixture
def ranked_atlas_path(atlas, tmp_path):
    sc = pytest.importorskip("scanpy")
    atlas.X = np.log1p(atlas.X.toarray())
    sc.tl.rank_genes_groups(atlas, groupby="cell_type")
    path = str(tmp_path / "ranked.h5ad")
    atlas.write_h5ad(path)
    return path


@pytest.mark.parametrize("compute_required", [False, True])
def test_the_tracksplot_panel_leaves_the_opened_anndata_alone(ranked_atlas_path, compute_required):
    from lumen.pipeline import Pipeline

    from lumen_anndata.views import RankGenesGroupsTracksplotPanel

    source = AnnDataSource(adata=ranked_atlas_path)
    shared = source._adata_store
    before = set(shared.uns)
    panel = RankGenesGroupsTracksplotPanel(
        pipeline=Pipeline(source=source, table="obs"), groupby="cell_type", n_genes=2,
        compute_required=compute_required,
    )
    assert type(panel.get_panel()).__name__ == "Matplotlib"
    assert set(shared.uns) == before
    assert set(panel.adata.uns) > before


def test_leiden_clusters_a_copy_of_the_opened_anndata(atlas_path):
    pytest.importorskip("leidenalg")
    from lumen.pipeline import Pipeline

    from lumen_anndata.analysis import LeidenComputation

    source = AnnDataSource(adata=atlas_path)
    shared = source._adata_store
    pipeline = LeidenComputation.instance(resolution=0.5)(Pipeline(source=source, table="obs"), None)
    assert "leiden_0.5" in pipeline.source._adata_store.obs
    assert "leiden_0.5" not in shared.obs and "neighbors" not in shared.uns


def test_a_map_export_is_drawn_once_per_view(atlas, tmp_path, monkeypatch):
    pytest.importorskip("lumen.flowdash")
    from lumen.flowdash.nodes import table_pipeline
    from panel_flowdash.export import ExportContext

    from lumen_anndata.flowdash import ManifoldMapNode, static

    atlas.obs["batch"] = pd.Categorical(["a", "b"] * 20)
    atlas_path = str(tmp_path / "batches.h5ad")
    atlas.write_h5ad(atlas_path)
    renders = []
    png = static.png
    monkeypatch.setattr(static, "png", lambda figure, **kw: renders.append(figure) or png(figure, **kw))

    def export(color_by):
        source = AnnDataSource(adata=atlas_path, sticky_selection=False)
        node = ManifoldMapNode(pipeline=table_pipeline(source, "obs", 1000), color_by=color_by)
        assert node._error is None, node._error
        return node.__export__(ExportContext(node="map")).png

    shown = export(color_by="cell_type")
    assert export(color_by="cell_type") == shown
    assert len(renders) == 1
    assert export(color_by="batch") != shown
    assert len(renders) == 2
