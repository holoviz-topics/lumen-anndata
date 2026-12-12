"""Opening .h5ad files backed: the expression matrix stays on disk until a part of it is needed."""

import hashlib
import os
import threading
import time

from collections import deque

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from lumen_anndata import cache
from lumen_anndata.source import AnnDataSource, writable_copy


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(AnnDataSource, "_opened", {})
    monkeypatch.setattr(AnnDataSource, "_refs", {})
    monkeypatch.setattr(AnnDataSource, "_released", deque())
    monkeypatch.setattr(AnnDataSource, "_versions", {})
    cache.clear()
    yield
    cache.clear()


@pytest.fixture
def atlas():
    rng = np.random.default_rng(1)
    X = sp.random(60, 30, density=0.3, format="csr", random_state=2, dtype=np.float32) * 10
    obs = pd.DataFrame(
        {"cell_type": pd.Categorical(rng.choice(["B", "T", "NK"], size=60))},
        index=[f"cell_{i}" for i in range(60)],
    )
    var = pd.DataFrame({"feature_name": [f"G{i}" for i in range(30)]}, index=[f"ENSG{i}" for i in range(30)])
    adata = ad.AnnData(X, obs=obs, var=var)
    adata.raw = adata.copy()
    adata.obsm["X_umap"] = rng.normal(size=(60, 2))
    adata.obsm["X_pca"] = rng.normal(size=(60, 10))
    return adata


@pytest.fixture
def atlas_path(atlas, tmp_path):
    path = tmp_path / "atlas.h5ad"
    atlas.write_h5ad(path)
    return str(path)


def _digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.mark.parametrize(("threshold", "backed"), [(0, True), (2**40, False)])
def test_auto_opens_a_file_backed_from_the_threshold(atlas_path, threshold, backed):
    source = AnnDataSource(adata=atlas_path, backed_threshold=threshold)
    assert source._adata_store.isbacked is backed
    assert (atlas_path, backed) in AnnDataSource._opened


def test_a_file_is_opened_once_per_mode(atlas_path):
    backed = AnnDataSource(adata=atlas_path, backed=True)
    in_memory = AnnDataSource(adata=atlas_path, backed=False)
    assert backed._adata_store.isbacked and not in_memory._adata_store.isbacked
    assert AnnDataSource(adata=atlas_path, backed=True)._adata_store is backed._adata_store
    assert AnnDataSource(adata=atlas_path, backed=False)._adata_store is in_memory._adata_store
    assert AnnDataSource.file_key(backed._adata_store) != AnnDataSource.file_key(in_memory._adata_store)


def test_a_derived_source_keeps_the_mode_its_file_was_opened_in(atlas_path):
    # Backed under 'auto' here; a derived source must not reopen the file in memory.
    source = AnnDataSource(adata=atlas_path, backed_threshold=0)
    derived = source.create_sql_expr_source(
        {"b_cells": "SELECT * FROM obs WHERE cell_type = 'B'"}, backed_threshold=2**40,
    )
    assert derived._adata_store is source._adata_store
    assert list(AnnDataSource._opened) == [(atlas_path, True)]


def test_a_backed_source_round_trips_through_its_spec(atlas_path):
    source = AnnDataSource(adata=atlas_path, backed=True)
    spec = source.to_spec()
    assert spec["backed"] is True
    assert AnnDataSource.from_spec(spec)._adata_store is source._adata_store


def test_obs_and_var_tables_do_not_read_the_matrix(atlas_path, monkeypatch):
    source = AnnDataSource(adata=atlas_path, backed=True)
    matrix = type(source._adata_store.X)
    monkeypatch.setattr(matrix, "__getitem__", lambda *args: pytest.fail("read X"))
    derived = source.create_sql_expr_source({"t_cells": "SELECT * FROM obs WHERE cell_type = 'T'"})
    assert len(derived.get("t_cells")) == (source._adata_store.obs["cell_type"] == "T").sum()
    assert len(source.execute("SELECT * FROM obsm_X_umap")) == 60
    assert len(source.get("var")) == 30


def test_writable_copy_reads_only_the_cells_it_holds(atlas, atlas_path):
    source = AnnDataSource(adata=atlas_path, backed=True)
    t_cells = source.get("obs", return_type="anndata", cell_type="T")
    assert t_cells.is_view and t_cells.isbacked
    with pytest.raises(ValueError):
        t_cells.copy()

    copy = writable_copy(t_cells)
    assert not copy.isbacked and not copy.is_view
    assert copy.n_obs == (atlas.obs["cell_type"] == "T").sum()
    np.testing.assert_array_equal(copy.X.toarray(), atlas[atlas.obs["cell_type"] == "T"].X.toarray())
    copy.X.data[:] = 0
    copy.obs["changed"] = True
    assert "changed" not in source._adata_store.obs
    assert source._adata_store.X[0:5].nnz == atlas.X[0:5].nnz


@pytest.mark.parametrize("step", [7, 2**23])
def test_gene_columns_of_a_backed_matrix_match_the_matrix_in_memory(atlas, atlas_path, step, monkeypatch):
    monkeypatch.setattr(cache, "SCAN_ENTRIES", step)
    source = AnnDataSource(adata=atlas_path, backed=True)
    columns = cache.gene_columns(source._adata_store, [17, 3, 17, 29, 0])
    for index, column in zip([17, 3, 17, 29, 0], columns):
        np.testing.assert_array_equal(column, atlas.X[:, index].toarray().ravel())


def test_multiple_genes_are_read_in_one_pass_and_cached_for_views(atlas, atlas_path, monkeypatch):
    scans = []
    scan = cache._scan_csr_columns
    monkeypatch.setattr(cache, "_scan_csr_columns", lambda group, indices: scans.append(list(indices)) or scan(group, indices))
    source = AnnDataSource(adata=atlas_path, backed=True)
    adata = source._adata_store

    cache.gene_columns(adata, [4, 9, 2])
    assert scans == [[2, 4, 9]]
    t_cells = source.get("obs", return_type="anndata", cell_type="T")
    values = cache.gene_column(t_cells, 9)
    assert scans == [[2, 4, 9]]
    np.testing.assert_array_equal(values, atlas[atlas.obs["cell_type"] == "T"].X[:, 9].toarray().ravel())


def test_chat_analyses_work_on_a_backed_file_without_writing_it(atlas, tmp_path):
    pytest.importorskip("leidenalg")
    from lumen.pipeline import Pipeline

    from lumen_anndata.analysis import LeidenComputation
    from lumen_anndata.views import RankGenesGroupsTracksplotPanel

    # Dense, as scanpy's tracksplot fails on a sparse X in memory too.
    atlas.X = np.log1p(atlas.X.toarray())
    atlas_path = str(tmp_path / "dense.h5ad")
    atlas.write_h5ad(atlas_path)
    written = _digest(atlas_path)
    source = AnnDataSource(adata=atlas_path, backed=True)
    shared = source._adata_store
    source.get("obs", cell_type=["B", "T"])

    pipeline = LeidenComputation.instance(resolution=0.5)(Pipeline(source=source, table="obs"), None)
    clustered = pipeline.source._adata_store
    assert not clustered.isbacked and "leiden_0.5" in clustered.obs
    assert set(clustered.obs["cell_type"]) <= {"B", "T"}

    panel = RankGenesGroupsTracksplotPanel(
        pipeline=Pipeline(source=source, table="obs"), groupby="cell_type", n_genes=2, compute_required=True,
    )
    assert type(panel.get_panel()).__name__ == "Matplotlib"
    assert "rank_genes_groups" in panel.adata.uns

    assert "leiden_0.5" not in shared.obs and "rank_genes_groups" not in shared.uns
    assert _digest(atlas_path) == written


def test_operations_get_the_selected_cells_in_memory(atlas_path):
    from lumen_anndata.operations import AnnDataOperation

    class Mark(AnnDataOperation):
        def __call__(self, adata):
            assert not adata.isbacked
            adata.obs["marked"] = True
            return adata

    source = AnnDataSource(adata=atlas_path, backed=True, operations=[Mark.instance()])
    marked = source.get("obs", return_type="anndata", cell_type="NK")
    assert marked.obs["marked"].all() and set(marked.obs["cell_type"]) == {"NK"}
    assert "marked" not in source._adata_store.obs


def test_a_map_of_a_backed_file_reads_each_gene_once(atlas, atlas_path, monkeypatch):
    pytest.importorskip("dask")
    import holoviews as hv

    from hv_anndata import A, register

    register()
    scans = []
    scan = cache._scan_csr_columns
    monkeypatch.setattr(cache, "_scan_csr_columns", lambda group, indices: scans.append(list(indices)) or scan(group, indices))
    source = AnnDataSource(adata=atlas_path, backed=True)
    t_cells = source.get("obs", return_type="anndata", cell_type="T")
    expected = atlas[atlas.obs["cell_type"] == "T"].X[:, 7].toarray().ravel()

    for _ in range(2):
        lazy = cache.with_cached_genes(t_cells)
        assert not lazy.isbacked and lazy.n_obs == t_cells.n_obs
        dataset = hv.Dataset(lazy, [A.obsm["X_umap"][:, 0], A.obsm["X_umap"][:, 1]], [A.X[:, "ENSG7"]])
        np.testing.assert_array_equal(dataset.dimension_values(2), expected)
        dataset.range(2)
    assert scans == [[7]]
    assert cache.with_cached_genes(atlas) is atlas


def test_a_manifold_map_node_colours_a_backed_file_by_a_gene(atlas_path):
    pytest.importorskip("lumen.flowdash")
    import panel as pn

    from lumen.flowdash.nodes import table_pipeline

    from lumen_anndata.flowdash import ManifoldMapNode

    source = AnnDataSource(adata=atlas_path, backed=True, sticky_selection=False)
    node = ManifoldMapNode(pipeline=table_pipeline(source, "obs", 1000))
    assert node._error is None, node._error
    view = node._object
    assert not view.adata.isbacked and node._adata_shown is source._adata_store
    view.param.update(color_by_dim="cols", color_by="ENSG3")
    pn.panel(view).get_root()
    assert len(cache.GENE_COLUMNS) == 1


def test_a_backed_file_replaced_on_disk_is_opened_again(atlas, atlas_path, tmp_path):
    source = AnnDataSource(adata=atlas_path, backed=True)
    old = source._adata_store
    old_key = AnnDataSource.file_key(old)
    before = cache.gene_column(old, 5)

    # Written next to the file and moved over it, as the file is held open while it is served.
    changed = atlas.copy()
    changed.X = changed.X * 10
    replacement = tmp_path / "atlas.h5ad.tmp"
    changed.write_h5ad(replacement)
    os.replace(replacement, atlas_path)
    refreshed = AnnDataSource(adata=atlas_path, backed=True)

    assert refreshed._adata_store is not old and refreshed._adata_store.isbacked
    assert AnnDataSource.file_key(refreshed._adata_store) != old_key
    np.testing.assert_allclose(cache.gene_column(refreshed._adata_store, 5), before * 10, rtol=1e-6)
    assert AnnDataSource(adata=atlas_path, backed=True)._adata_store is refreshed._adata_store
    # Sessions opened before the replacement keep reading the old file.
    np.testing.assert_array_equal(old.X[:, 5].toarray().ravel(), before)
    assert old[old.obs["cell_type"] == "T"].to_memory().n_obs == (atlas.obs["cell_type"] == "T").sum()


def test_a_gene_two_sessions_ask_for_at_once_is_read_once(atlas_path, monkeypatch):
    reads = []
    read_columns = cache._read_columns

    def slow_read(matrix, indices):
        reads.append(list(indices))
        time.sleep(0.2)
        return read_columns(matrix, indices)

    monkeypatch.setattr(cache, "_read_columns", slow_read)
    adata = AnnDataSource(adata=atlas_path, backed=True)._adata_store
    results = []
    first = threading.Thread(target=lambda: results.append(cache.gene_column(adata, 4)))
    second = threading.Thread(target=lambda: results.append(cache.gene_column(adata, 4)))
    first.start()
    while not reads:
        time.sleep(0.01)
    second.start()
    first.join()
    second.join()

    assert reads == [[4]]
    assert results[0] is results[1]


def test_the_lazy_anndata_of_a_map_does_not_share_uns(atlas, tmp_path):
    pytest.importorskip("dask")
    atlas.uns["colors"] = {"cell_type": ["red", "blue", "green"]}
    path = tmp_path / "atlas.h5ad"
    atlas.write_h5ad(path)
    adata = AnnDataSource(adata=str(path), backed=True)._adata_store

    lazy = cache.with_cached_genes(adata)
    lazy.uns["colors"]["cell_type"][0] = "black"
    lazy.obs["added"] = 1
    assert adata.uns["colors"]["cell_type"][0] == "red"
    assert "added" not in adata.obs


@pytest.fixture
def graph_path(atlas, tmp_path):
    """An atlas whose neighbors graph is already computed."""
    import scanpy as sc

    sc.pp.neighbors(atlas, use_rep="X_pca", n_neighbors=8, random_state=0)
    path = tmp_path / "graph.h5ad"
    atlas.write_h5ad(path)
    return str(path)


def _leiden_in_memory(path, **query):
    from lumen_anndata.operations import LeidenOperation

    cells = AnnDataSource(adata=ad.read_h5ad(path)).get("obs", return_type="anndata", **query)
    return LeidenOperation.instance(resolution=0.5)(cells.copy())


@pytest.mark.parametrize("query", [{}, {"cell_type": ["B", "T"]}], ids=["all_cells", "some_cells"])
def test_leiden_on_a_backed_file_with_a_neighbors_graph_reads_no_x(graph_path, query, no_x_reads):
    pytest.importorskip("leidenalg")
    from lumen_anndata.operations import LeidenOperation

    expected = _leiden_in_memory(graph_path, **query)
    written = _digest(graph_path)
    source = AnnDataSource(adata=graph_path, backed=True)
    shared = source._adata_store
    cells = source.get("obs", return_type="anndata", **query)

    with no_x_reads():
        clustered = LeidenOperation.instance(resolution=0.5).apply_to_copy(cells)
    assert clustered.isbacked and clustered.filename == shared.filename
    pd.testing.assert_series_equal(clustered.obs["leiden_0.5"], expected.obs["leiden_0.5"])
    assert clustered.uns["leiden_0.5"]["params"]["resolution"] == 0.5
    assert "leiden_0.5" not in shared.obs and "leiden_0.5" not in shared.uns

    np.testing.assert_array_equal(clustered.X[:, :3].toarray(), expected.X[:, :3].toarray())
    np.testing.assert_array_equal(writable_copy(clustered).raw.X.toarray(), expected.raw.X.toarray())
    assert _digest(graph_path) == written


def test_leiden_on_a_backed_file_without_a_neighbors_graph_clusters_a_copy(atlas_path):
    pytest.importorskip("leidenalg")
    from lumen_anndata.operations import LeidenOperation

    source = AnnDataSource(adata=atlas_path, backed=True)
    clustered = LeidenOperation.instance(resolution=0.5).apply_to_copy(source._adata_store)
    assert not clustered.isbacked and "neighbors" in clustered.uns
    assert "neighbors" not in source._adata_store.uns


def test_the_leiden_analysis_on_a_backed_file_with_a_neighbors_graph_reads_no_x(graph_path, no_x_reads):
    pytest.importorskip("leidenalg")
    from lumen.pipeline import Pipeline

    from lumen_anndata.analysis import LeidenComputation

    def cluster(source):
        source.get("obs", cell_type=["B", "T"])
        return LeidenComputation.instance(resolution=0.5)(Pipeline(source=source, table="obs"), None).source

    expected = cluster(AnnDataSource(adata=ad.read_h5ad(graph_path))).get("obs", return_type="anndata")
    source = AnnDataSource(adata=graph_path, backed=True)
    with no_x_reads():
        clustered = cluster(source)
        # Reads apply the operation again, which clusters the graph again.
        cells = clustered.get("obs", return_type="anndata")
        obs = clustered.get("obs").set_index("obs_id")
    assert clustered._lumen_filename == graph_path and clustered._adata_store.isbacked
    pd.testing.assert_series_equal(cells.obs["leiden_0.5"], expected.obs["leiden_0.5"])
    pd.testing.assert_series_equal(
        obs["leiden_0.5"].astype(str), expected.obs["leiden_0.5"].astype(str), check_names=False,
    )
    assert "leiden_0.5" not in source._adata_store.obs


def test_genes_of_a_clustered_backed_file_come_from_the_files_cache(graph_path, monkeypatch):
    pytest.importorskip("leidenalg")
    from lumen_anndata.operations import LeidenOperation

    reads = []
    read_columns = cache._read_columns
    monkeypatch.setattr(cache, "_read_columns", lambda matrix, indices: reads.append(list(indices)) or read_columns(matrix, indices))
    source = AnnDataSource(adata=graph_path, backed=True)
    shared = source._adata_store
    before = cache.gene_column(shared, 5)
    assert reads == [[5]]

    clustered = LeidenOperation.instance(resolution=0.5).apply_to_copy(shared)
    some = clustered[clustered.obs["cell_type"] == "T"]
    np.testing.assert_array_equal(cache.gene_column(clustered, 5), before)
    np.testing.assert_array_equal(cache.gene_column(some, 5), before[(shared.obs["cell_type"] == "T").to_numpy()])
    assert reads == [[5]]
    # A gene read first through the clustered cells is cached for the file.
    cache.gene_column(some, 7)
    cache.gene_column(shared, 7)
    assert reads == [[5], [7]]


def test_leiden_on_a_closed_backed_file_clusters_a_copy(graph_path):
    pytest.importorskip("leidenalg")
    from lumen_anndata.operations import LeidenOperation

    expected = _leiden_in_memory(graph_path)
    adata = ad.read_h5ad(graph_path, backed="r")
    adata.file.close()
    clustered = LeidenOperation.instance(resolution=0.5).apply_to_copy(adata)
    assert not clustered.isbacked
    pd.testing.assert_series_equal(clustered.obs["leiden_0.5"], expected.obs["leiden_0.5"])
