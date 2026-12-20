#!/usr/bin/env python3
"""在 Cora 引文网络上训练 GCN 节点分类（经典 GNN 基准）."""

import argparse
import random

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from gnn import GCN


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=-1)
    correct = (pred[mask] == data.y[mask]).sum().item()
    return correct / int(mask.sum())


def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description="GCN on Cora")
    parser.add_argument("--dataset", default="Cora", choices=["Cora", "CiteSeer", "PubMed"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Planetoid(root="data", name=args.dataset)
    data = dataset[0].to(device)

    model = GCN(
        in_channels=dataset.num_features,
        hidden_channels=args.hidden,
        out_channels=dataset.num_classes,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print(f"Dataset: {args.dataset} | nodes={data.num_nodes} edges={data.num_edges}")
    print(f"Device: {device}\n")

    best_val, best_test = 0.0, 0.0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, data, optimizer)
        train_acc = evaluate(model, data, data.train_mask)
        val_acc = evaluate(model, data, data.val_mask)
        test_acc = evaluate(model, data, data.test_mask)
        if val_acc >= best_val:
            best_val = val_acc
            best_test = test_acc
        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | loss={loss:.4f} "
                f"train={train_acc:.4f} val={val_acc:.4f} test={test_acc:.4f}"
            )

    print(f"\nBest val={best_val:.4f} → test accuracy={best_test:.4f}")


if __name__ == "__main__":
    main()