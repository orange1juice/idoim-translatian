# Prototype-Guided Graph Retrieval for Chinese–English Idiom Translation

Core inference code for the P0 prototype-guided retriever described in the manuscript.

## Included

- `src/p0_retriever.py`: four-head graph-attention encoder, source-conditioned prototype routing and fusion, candidate scoring, and Top-k ranking.
- `src/optional_reference.py`: a small interface that packages the source sentence and ranked references for an external fixed translator. It does not call an API.
- `examples/inference_skeleton.py`: shows how to connect precomputed graph tensors, sentence embeddings, a trained checkpoint, and the retriever.
- `requirements.txt`: Python package requirements.

The graph, node descriptions, sentence-embedding model weights, trained checkpoint, generated contexts, translations, human-rating files, and API credentials are not included. Supply data that you are authorized to use. The implementation expects the embedding dimension and node ordering to match the checkpoint and graph.

## Method overview

For node features `X` and graph edges `edge_index`, the encoder applies one four-head GAT layer and returns normalized residual node representations. For a Chinese idiom node `i` and a source-sentence embedding `E(S)`, the query combines the normalized idiom feature with the normalized sentence embedding. A learned softmax routes the query over `K` prototypes. A shared MLP fuses the graph representation, query, and each prototype; the weighted updates form the context-conditioned representation. Candidate scores interpolate its similarity with each English node and the static idiom-to-English similarity.

The default inference coefficients match the historical P0 configuration documented in the manuscript: `K=8`, `eta=0.1`, `lambda=0.1`, `gamma=0.7`, four attention heads, and a Top-8 reference budget. They are configurable in the code. The model produces ranked references; an external translator receives them as optional text and remains responsible for generating the complete translation.

## Environment

Python 3.10 or later is recommended. Install PyTorch and the matching PyTorch Geometric build for your platform, then install the remaining packages:

```bash
pip install -r requirements.txt
```

PyTorch Geometric installation can depend on the installed PyTorch/CUDA version. Follow its official installation instructions if the command above does not install a compatible build.

## Inputs expected by the inference skeleton

The example expects a PyTorch checkpoint and an `.npz` file containing:

- `node_features`: float tensor/array of shape `[num_nodes, dimension]`;
- `edge_index`: integer tensor/array of shape `[2, num_edges]`;
- `chinese_node_ids`: integer node IDs for the marked idioms, one per source;
- `english_node_ids`: integer node IDs of all English candidate expressions;
- `source_embeddings`: frozen sentence embeddings of shape `[num_sources, dimension]`;
- `source_texts`, `idioms`, and `english_texts`: lists aligned with the corresponding IDs.

The example is a wiring template. From the repository root, run it with:

```bash
python -m examples.inference_skeleton --inputs path/to/inputs.npz --checkpoint path/to/p0_checkpoint.pth
```

This repository does not redistribute the private/project data or provide an embedding-generation pipeline.

## Checkpoint compatibility

The module names for the GAT and prototype-fusion layers follow the historical P0 checkpoint structure. PyTorch Geometric versions may use different internal GAT parameter names; the loader includes the weight-key conversion used by the project's checkpoint inspection script. A checkpoint still must have compatible tensor shapes and graph/node ordering.

## Data, model, and license

This code-only package does not grant rights to the underlying dictionaries, third-party embedding models, translation services, or evaluation data. No open-source license has been selected for this package. Add the license and data/model attribution required by the intended repository before public release.
