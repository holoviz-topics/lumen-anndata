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
    assert "a" in lru and "c" in lru and "b" not in lru


def test_lru_cache_stays_under_its_byte_bound():
    lru = LRUCache(max_items=10, max_bytes=100)
    lru.set("a", np.zeros(8))  # 64 bytes
    lru.set("b", np.zeros(8))
    assert "b" in lru and "a" not in lru and lru.nbytes == 64
    lru.set("huge", np.zeros(100))
    assert "huge" not in lru and "b" in lru


def test_lru_cache_evicts_by_key():
    lru = LRUCache(max_items=10, max_bytes=1000)
    lru.set(("x", 1), b"1")
    lru.set(("y", 1), b"22")
    lru.evict(lambda key: key[0] == "x")
    assert len(lru) == 1 and lru.nbytes == 2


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

    AnnDataSource._open(atlas_path, atlas.copy(), False)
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
    assert temp not in AnnDataSource._versions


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
