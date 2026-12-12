"""Operations for transforming AnnData objects in Lumen."""

from __future__ import annotations

import copy

from collections.abc import Mapping

import anndata as ad
import holoviews as hv
import numpy as np
import pandas as pd
import param
import scanpy as sc

from holoviews.operation import Operation

from . import cache
from .source import writable_copy


class labeller(Operation):
    column = param.String()

    max_labels = param.Integer(10)

    min_count = param.Integer(default=100)

    streams = param.List([hv.streams.RangeXY])

    x_range = param.Tuple(
        default=None,
        length=2,
        doc="""
       The x_range as a tuple of min and max x-value. Auto-ranges
       if set to None.""",
    )

    y_range = param.Tuple(
        default=None,
        length=2,
        doc="""
       The x_range as a tuple of min and max x-value. Auto-ranges
       if set to None.""",
    )

    def _process(self, el, key=None):
        if self.p.x_range and self.p.y_range:
            el = el[slice(*self.p.x_range), slice(*self.p.y_range)]
        df = el.dframe()
        xd, yd, cd = el.dimensions()[:3]
        col = self.p.column or cd.name
        result = (
            df.groupby(col)
            .agg(
                count=(col, "size"),  # count of rows per group
                x=(xd.name, "mean"),
                y=(yd.name, "mean"),
            )
            .query(f"count > {self.p.min_count}")
            .sort_values("count", ascending=False)
            .iloc[: self.p.max_labels]
            .reset_index()
        )
        return hv.Labels(result, ["x", "y"], col)


class AnnDataOperation(param.ParameterizedFunction):
    """Base class for operations that can be applied to AnnData objects."""

    requires = param.List(default=[], doc="Tables required by this operation.")

    # Whether the operation takes a backed AnnData, or a view of one, and returns a new
    # AnnData without writing into it. Otherwise it is given an in-memory copy.
    takes_backed = False

    def __hash__(self):
        """Hash the operation based on its parameters."""
        return hash((self.__class__,) + tuple(sorted(self.param.values().items())))

    def apply_to_copy(self, adata: ad.AnnData) -> ad.AnnData:
        """Apply the operation without changing ``adata``, which every session may share."""
        if adata.isbacked and self.takes_backed:
            return self(adata)
        return self(writable_copy(adata))


class LeidenOperation(AnnDataOperation):
    """Operation that performs Leiden clustering on AnnData."""

    random_state = param.Integer(default=0, allow_None=True, doc="Random state for reproducibility.")

    resolution = param.Number(default=1.0, bounds=(0, None), doc="Resolution parameter for clustering. Higher values lead to more clusters.")

    n_iterations = param.Integer(default=2, doc="Number of iterations for the Leiden algorithm. -1 means iterate until convergence.")

    key_added = param.String(default="leiden_{resolution:.1f}", doc="Key under which to store the clustering in adata.obs.")

    takes_backed = True

    def __call__(self, adata):
        """
        Cluster the cells of ``adata``, in place for an AnnData in memory. A backed
        AnnData, or a view of one, is left unchanged: when it has a neighbors graph,
        only the graph is clustered and the result is a new AnnData reading X from
        the same file, otherwise the cells are clustered in memory.
        """
        if adata.isbacked:
            connectivities = _connectivities_key(adata)
            # A closed file is reopened by anndata when the copy reads it, by its path.
            if connectivities is None or not adata.file.is_open:
                adata = writable_copy(adata)
            else:
                return self._cluster_backed(adata, connectivities)

        if "neighbors" not in adata.uns:
            sc.pp.neighbors(adata, random_state=self.random_state, copy=False)
        self._cluster(adata)
        return adata

    def _cluster(self, adata: ad.AnnData) -> str:
        key = self.key_added.format(resolution=self.resolution)
        sc.tl.leiden(
            adata,
            resolution=self.resolution,
            n_iterations=self.n_iterations,
            random_state=self.random_state,
            key_added=key,
            copy=False,
            flavor="igraph",
        )
        return key

    def _cluster_backed(self, adata: ad.AnnData, connectivities: str) -> ad.AnnData:
        # Leiden reads only the graph; X stays on disk. _adata_ref, _oidx and _vidx are
        # private anndata API (tested against anndata 0.13), as in cache.resolve.
        graph = ad.AnnData(
            obs=pd.DataFrame(index=adata.obs_names),
            obsp={connectivities: adata.obsp[connectivities]},
            uns={"neighbors": dict(adata.uns["neighbors"])},
        )
        key = self._cluster(graph)

        root = adata._adata_ref if adata.is_view else adata
        positions = np.arange(root.n_obs)[adata._oidx] if adata.is_view else slice(None)
        labels = graph.obs[key].cat
        codes = np.full(root.n_obs, -1, dtype=labels.codes.dtype)
        codes[positions] = labels.codes.to_numpy()
        obs = root.obs.copy()
        obs[key] = pd.Categorical.from_codes(codes, categories=labels.categories)
        uns = copy.deepcopy(dict(root.uns))
        uns[key] = graph.uns[key]
        clustered = _backed_like(root, obs=obs, uns=uns)
        return clustered[adata._oidx, adata._vidx] if adata.is_view else clustered


def _connectivities_key(adata: ad.AnnData) -> str | None:
    """The obsp key of the neighbors graph Leiden clusters, or None when ``adata`` has none."""
    neighbors = adata.uns.get("neighbors")
    if not isinstance(neighbors, Mapping):
        return None
    key = neighbors.get("connectivities_key", "connectivities")
    return key if key in adata.obsp else None


def _backed_like(root: ad.AnnData, obs: pd.DataFrame, uns: dict) -> ad.AnnData:
    """
    A backed AnnData with ``obs`` and ``uns``, reading X and raw.X through the open
    file of the backed AnnData ``root``, and sharing its other in-memory elements.
    """
    adata = ad.AnnData(
        obs=obs,
        var=root.var,
        uns=uns,
        obsm=dict(root.obsm),
        varm=dict(root.varm),
        obsp=dict(root.obsp),
        varp=dict(root.varp),
        # Backed layers list X under the key None.
        layers={key: layer for key, layer in root.layers.items() if key is not None},
        raw={} if root.raw is None else {"var": root.raw.var, "varm": dict(root.raw.varm)},
        # The open h5py file rather than its path, so X is read from the same file even
        # after the path was replaced.
        filename=root.file._file,
    )
    cache.share_x(adata, root)
    return adata
