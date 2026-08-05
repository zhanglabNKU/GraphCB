import torch


def smooth_binary_adj(adj: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return adj * (1.0 - 2.0 * eps) + eps


def adj_to_logits(adj_prob: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = adj_prob.clamp(min=eps, max=1.0 - eps)
    return torch.log(x) - torch.log1p(-x)


def logits_to_adj(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)


def flatten_state(x: torch.Tensor, a_logits: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    return torch.cat([x.flatten(start_dim=1), a_logits.flatten(start_dim=1), node_mask], dim=-1)


def unflatten_state(z: torch.Tensor, max_nodes: int, feat_dim: int):
    x_dim = max_nodes * feat_dim
    a_dim = max_nodes * max_nodes
    x = z[:, :x_dim].reshape(-1, max_nodes, feat_dim)
    a = z[:, x_dim:x_dim+a_dim].reshape(-1, max_nodes, max_nodes)
    m = z[:, x_dim+a_dim:x_dim+a_dim+max_nodes]
    return x, a, m
