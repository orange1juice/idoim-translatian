"""Illustrative wiring for P0 inference with caller-provided project inputs.

Prepare the NPZ and checkpoint according to README.md. This example contains
no project data or model weights.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from src.p0_retriever import P0Retriever, load_p0_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, help="NPZ file following README.md")
    parser.add_argument("--checkpoint", required=True, help="P0 state-dictionary path")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    data = np.load(args.inputs, allow_pickle=True)
    node_features = torch.as_tensor(data["node_features"], dtype=torch.float32)
    edge_index = torch.as_tensor(data["edge_index"], dtype=torch.long)
    chinese_node_ids = torch.as_tensor(data["chinese_node_ids"], dtype=torch.long)
    english_node_ids = torch.as_tensor(data["english_node_ids"], dtype=torch.long)
    source_embeddings = torch.as_tensor(data["source_embeddings"], dtype=torch.float32)

    dim = node_features.shape[1]
    model = P0Retriever(dim=dim)
    load_p0_checkpoint(model, args.checkpoint)
    model.eval()

    result = model.rank(
        node_features,
        edge_index,
        chinese_node_ids,
        english_node_ids,
        source_embeddings,
        top_k=args.top_k,
    )
    print("Ranked candidate node IDs:")
    print(result.candidate_ids.cpu().tolist())
    print("Scores:")
    print(result.scores.cpu().tolist())


if __name__ == "__main__":
    main()
