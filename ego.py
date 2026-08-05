from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import scipy.sparse as sp
import torch

try:
    from .datasets import GraphData
except ImportError:
    from datasets import GraphData


@dataclass
class EgoSample:
    node_id: int
    x: torch.Tensor
    adj: torch.Tensor
    node_mask: torch.Tensor
    context: torch.Tensor
    sens: torch.Tensor
    y: torch.Tensor
    editable_x_mask: torch.Tensor
    editable_a_mask: torch.Tensor


def adjacency_neighbors(adj: sp.csr_matrix) -> List[np.ndarray]:
    out = []
    for i in range(adj.shape[0]):
        out.append(adj.indices[adj.indptr[i]:adj.indptr[i+1]])
    return out


def bfs_order(
    root: int,
    neighbors: List[np.ndarray],
    degrees: np.ndarray,
    num_hops: int,
    max_nodes: int,
    strategy: str = "degree",
    random_seed: int = 0,
) -> List[int]:
    """Build a deterministic K-hop order with an explicit within-layer policy."""
    order = [root]
    visited = {root}
    frontier = [root]
    for hop in range(num_hops):
        cand = []
        for u in frontier:
            for v in neighbors[u]:
                if int(v) not in visited:
                    cand.append(int(v))
        if not cand:
            break
        cand = sorted(set(cand))
        if strategy == "degree":
            cand.sort(key=lambda x: (-degrees[x], x))
        elif strategy == "id":
            pass
        elif strategy == "random":
            rng = np.random.RandomState(int(random_seed) + int(root) * 1009 + hop)
            rng.shuffle(cand)
        else:
            raise ValueError(f"Unsupported ego order strategy: {strategy}")
        nxt = []
        for v in cand:
            if len(order) >= max_nodes:
                break
            visited.add(v)
            order.append(v)
            nxt.append(v)
        frontier = nxt
        if len(order) >= max_nodes:
            break
    return order


def context_stats(node_id: int, order: Sequence[int], adj: sp.csr_matrix, neighbors: List[np.ndarray], degrees: np.ndarray, max_nodes: int) -> np.ndarray:
    ego_size = len(order)
    root_deg = float(degrees[node_id])
    if ego_size <= 1:
        density = 0.0
    else:
        sub = adj[order][:, order]
        edge_count = float(sub.nnz - sub.diagonal().sum()) / 2.0
        density = edge_count / max(1.0, ego_size * (ego_size - 1) / 2.0)
    neigh_deg_mean = float(np.mean(degrees[neighbors[node_id]])) if len(neighbors[node_id]) > 0 else 0.0
    inside = float(sum(int(v in set(order)) for v in neighbors[node_id])) / float(len(neighbors[node_id])) if len(neighbors[node_id]) > 0 else 0.0
    max_deg = max(1.0, float(degrees.max()))
    return np.asarray([root_deg/max_deg, ego_size/float(max_nodes), density, neigh_deg_mean/max_deg, inside], dtype=np.float32)


from typing import Tuple

def editable_masks(actual_n: int, feat_dim: int, allow_neighbor_attr_edits: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    mx = torch.zeros(actual_n if actual_n > 0 else 1, feat_dim, dtype=torch.float32)
    ma = torch.zeros(actual_n if actual_n > 0 else 1, actual_n if actual_n > 0 else 1, dtype=torch.float32)
    if actual_n > 0:
        mx[0, :] = 1.0
        ma[0, :actual_n] = 1.0
        ma[:actual_n, 0] = 1.0
    if allow_neighbor_attr_edits and actual_n > 1:
        mx[1:actual_n, :] = 1.0
    return mx, ma


class EgoBankBuilder:
    def __init__(
        self,
        graph: GraphData,
        num_hops: int,
        max_nodes: int,
        allow_neighbor_attr_edits: bool = False,
        order_strategy: str = "degree",
        order_seed: int = 0,
        padding_strategy: str = "zero",
    ):
        self.graph = graph
        self.num_hops = num_hops
        self.max_nodes = max_nodes
        self.allow_neighbor_attr_edits = allow_neighbor_attr_edits
        self.order_strategy = order_strategy
        self.order_seed = int(order_seed)
        self.padding_strategy = padding_strategy
        self.neighbors = adjacency_neighbors(graph.adj)
        self.degrees = np.asarray(graph.adj.sum(1)).reshape(-1)
        self.feature_mean = graph.x_model.float().mean(dim=0)

    def make_one(self, node_id: int) -> EgoSample:
        order = bfs_order(
            node_id,
            self.neighbors,
            self.degrees,
            self.num_hops,
            self.max_nodes,
            strategy=self.order_strategy,
            random_seed=self.order_seed,
        )
        feat_dim = self.graph.x_model.shape[1]
        x = torch.zeros(self.max_nodes, feat_dim, dtype=torch.float32)
        adj = torch.zeros(self.max_nodes, self.max_nodes, dtype=torch.float32)
        node_mask = torch.zeros(self.max_nodes, dtype=torch.float32)
        actual_n = len(order)
        if actual_n > 0:
            x[:actual_n] = self.graph.x_model[torch.tensor(order, dtype=torch.long)]
            node_mask[:actual_n] = 1.0
            dense = self.graph.adj[order][:, order].astype(np.float32).toarray()
            adj[:actual_n, :actual_n] = torch.from_numpy(dense)
        if self.padding_strategy == "feature_mean":
            if actual_n < self.max_nodes:
                x[actual_n:] = self.feature_mean
        elif self.padding_strategy != "zero":
            raise ValueError(f"Unsupported ego padding strategy: {self.padding_strategy}")
        ctx = torch.from_numpy(context_stats(node_id, order, self.graph.adj, self.neighbors, self.degrees, self.max_nodes))
        ex, ea = editable_masks(actual_n, feat_dim, self.allow_neighbor_attr_edits)
        ex_pad = torch.zeros(self.max_nodes, feat_dim, dtype=torch.float32); ex_pad[:ex.shape[0], :] = ex
        ea_pad = torch.zeros(self.max_nodes, self.max_nodes, dtype=torch.float32); ea_pad[:ea.shape[0], :ea.shape[1]] = ea
        return EgoSample(
            node_id=node_id, x=x, adj=adj, node_mask=node_mask, context=ctx,
            sens=self.graph.sens[node_id].float(), y=self.graph.y[node_id].long(),
            editable_x_mask=ex_pad, editable_a_mask=ea_pad
        )

    def build(self) -> Dict[str, torch.Tensor]:
        samples = [self.make_one(i) for i in range(self.graph.x_model.shape[0])]
        return {
            "node_id": torch.tensor([s.node_id for s in samples], dtype=torch.long),
            "x": torch.stack([s.x for s in samples]),
            "adj": torch.stack([s.adj for s in samples]),
            "node_mask": torch.stack([s.node_mask for s in samples]),
            "context": torch.stack([s.context for s in samples]),
            "sens": torch.stack([s.sens for s in samples]),
            "y": torch.stack([s.y for s in samples]),
            "editable_x_mask": torch.stack([s.editable_x_mask for s in samples]),
            "editable_a_mask": torch.stack([s.editable_a_mask for s in samples]),
            "ego_size": torch.tensor([int(s.node_mask.sum().item()) for s in samples], dtype=torch.long),
            "context_max_degree": torch.tensor(max(1.0, float(self.degrees.max())), dtype=torch.float32),
            "feature_min": self.graph.x_model.float().min(dim=0).values,
            "feature_max": self.graph.x_model.float().max(dim=0).values,
        }
