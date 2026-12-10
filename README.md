# ✨ lumen-anndata

[![CI](https://img.shields.io/github/actions/workflow/status/holoviz-topics/lumen-anndata/ci.yml?style=flat-square&branch=main)](https://github.com/holoviz-topics/lumen-anndata/actions/workflows/ci.yml)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/lumen-anndata?logoColor=white&logo=conda-forge&style=flat-square)](https://prefix.dev/channels/conda-forge/packages/lumen-anndata)
[![pypi-version](https://img.shields.io/pypi/v/lumen-anndata.svg?logo=pypi&logoColor=white&style=flat-square)](https://pypi.org/project/lumen-anndata)
[![python-version](https://img.shields.io/pypi/pyversions/lumen-anndata?logoColor=white&logo=python&style=flat-square)](https://pypi.org/project/lumen-anndata)

https://github.com/user-attachments/assets/466b8310-70a7-45d6-8e32-5cf60011c7b8

## Overview

lumen-anndata is an extension to enable [Lumen](https://lumen.holoviz.org/) to interact with [anndata](https://anndata.readthedocs.io/) objects, a common format for single-cell genomics data. It aims to allow researchers to use natural language to explore, analyze, and visualize complex single-cell datasets through a chat interface.

## Features
lumen-anndata supports the following capabilities:

- Natural language querying of anndata objects
- Integration with select scanpy functions for running analysis and static plotting
- Interactive visualization of single-cell data (UMAP, DotMap, HeatMap, Dendrogram, etc.) with HoloViz

## Installation

Install it via `pip`:

```bash
pip install lumen-anndata
```

## Usage

To launch the Lumen app, run:

```bash
lumen-anndata
```

### FlowDash app (experimental)

`--flowdash` serves the data in Lumen's FlowDash app instead: dashboards built from Lumen's
nodes plus four AnnData nodes (a manifold map whose lasso selects cells, Leiden clustering,
a marker-gene tracksplot and a clustermap), and an assistant that can place them.

```bash
lumen-anndata --flowdash data.h5ad --agent-model openai:gpt-6-luna
```

Without a file it serves scanpy's `pbmc68k_reduced`. A starter dashboard shows the cells on
their default embedding and the cells per annotated group; box or lasso selecting cells on the
map narrows the counts to the selection. Try asking the assistant "Take
just the T cells, cluster them with Leiden and show the marker genes of each subtype". This
needs Lumen's FlowDash integration and panel-flowdash, which are not released yet.

### Large files

An `AnnDataSource` given the path of an `.h5ad` file opens it backed when the file is at least
`backed_threshold` bytes (256 MiB by default): the expression matrix `X` stays on disk and is read
when a gene or a group of cells needs it, while everything else (obs, var, the embeddings, but also
layers, obsp and `raw` apart from `raw.X`) is read into memory. Backed mode saves the most when `X`
is the bulk of the file; a counts layer as large as `X` or a large neighbour graph stays in memory.
Pass `backed=True` or `backed=False` to choose the mode yourself.

```python
from lumen_anndata.source import AnnDataSource

atlas = AnnDataSource(adata="atlas.h5ad")                 # backed if the file is large
atlas = AnnDataSource(adata="atlas.h5ad", backed=False)   # always in memory
```

Backed files open in a fraction of the time and keep the server's memory to the metadata, but the
first read of a gene has to scan the whole matrix on disk when it is stored row by row (CSR), as
most are. Gene columns are cached and shared by every session, and the genes of one figure are read
in a single pass, so the cost is paid once per gene. Analyses that change the data, such as ranking
marker genes, work on an in-memory copy of just the cells they are given; the file itself is never
written. Leiden clustering reads no part of `X` when the file has a neighbor graph (`neighbors` in
`uns` and its connectivities in `obsp`): it clusters the graph and its genes are still read from the
file through the shared cache, and only without a graph does it copy the cells into memory. Pass an AnnData object instead of a
path and its own mode is kept.

A file opened backed stays open, and locked by HDF5, for as long as it is served. To update it,
write the new data to another file and move it over the old path, rather than writing it in place:

```python
import os

adata.write_h5ad("atlas.h5ad.tmp")
os.replace("atlas.h5ad.tmp", "atlas.h5ad")
```

New sessions then open the new file, while sessions already open keep reading the old one. Writing
in place fails while the file is served, and from another process it can leave the file empty.

---
---

## Development

```bash
git clone https://github.com/holoviz-topics/lumen-anndata
cd lumen-anndata
```

For a simple setup use [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv
source .venv/bin/activate # on linux. Similar commands for windows and osx
uv pip install -e .[dev]
uv pip install "git+https://github.com/holoviz/lumen@main#egg=lumen[ai-llama]"
pre-commit run
pytest tests
```

For the full Github Actions setup use [pixi](https://pixi.sh):

```bash
pixi run pre-commit-install
pixi run postinstall
pixi run test
```

This repository is adapted from [copier-template-panel-extension](https://github.com/panel-extensions/copier-template-panel-extension)

To update to the latest template version run:

```bash
pixi exec --spec copier --spec ruamel.yaml -- copier update --defaults --trust
```

Note: `copier` will show `Conflict` for files with manual changes during an update. This is normal. As long as there are no merge conflict markers, all patches applied cleanly.

To update the embeddings to use a new version of `scanpy`, increment the version in `scripts/embed_docs.py` and run:

```bash
python scripts/embed_docs.py
```

Ensure you have an OpenAI API key set in your environment variables. You can set it in your terminal session with:

```bash
export OPENAI_API_KEY="sk-..."
```

## ❤️ Contributing

Contributions are welcome! Please follow these steps to contribute:

1. Fork the repository.
2. Create a new branch: `git checkout -b feature/YourFeature`.
3. Make your changes and commit them: `git commit -m 'Add some feature'`.
4. Push to the branch: `git push origin feature/YourFeature`.
5. Open a pull request.

Please ensure your code adheres to the project's coding standards and passes all tests.
