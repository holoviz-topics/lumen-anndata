"""
lumen-anndata's analyses as FlowDash nodes, for Lumen's FlowDash app.

The package is a FlowDash component library next to ``lumen.flowdash``:
``lumen-anndata --flowdash data.h5ad`` serves both, with an agent that can
place these nodes. Experimental, like Lumen's FlowDash integration it builds on.
"""
from .nodes import (
    CLUSTERMAP_ID, COMPONENTS, EMBEDDING_FIGURE_ID, LEIDEN_ID, MANIFOLD_MAP_ID,
    PIPELINE_PORTS, SELECTION_TABLE, TRACKSPLOT_ID, ClustermapNode,
    EmbeddingFigureNode, LeidenNode, ManifoldMapNode, TracksplotNode,
    pipeline_adata,
)

__flowdash_components__ = COMPONENTS


def __flowdash_agent_tools__():
    """The AnnData agent tools, imported only once an app builds its agents."""
    from .agent import agent_tools

    return agent_tools()


__all__ = [
    "CLUSTERMAP_ID",
    "COMPONENTS",
    "EMBEDDING_FIGURE_ID",
    "LEIDEN_ID",
    "MANIFOLD_MAP_ID",
    "PIPELINE_PORTS",
    "SELECTION_TABLE",
    "TRACKSPLOT_ID",
    "ClustermapNode",
    "EmbeddingFigureNode",
    "LeidenNode",
    "ManifoldMapNode",
    "TracksplotNode",
    "pipeline_adata",
]
