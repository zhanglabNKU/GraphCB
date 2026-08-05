import argparse
import copy
import json
import sys
from datetime import datetime
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

try:
    from .datasets import load_graph_data
    from .ego import EgoBankBuilder
    from .metrics import format_metric, metric_to_report_value, summarize
    from .models import ConditionalRealNVP, EgoClassifier
    from .state import adj_to_logits, flatten_state, logits_to_adj, smooth_binary_adj, unflatten_state
    from .utils import count_parameters, file_sha1, get_device, load_torch, load_yaml, save_torch, set_seed, ensure_dir
except ImportError:
    from datasets import load_graph_data
    from ego import EgoBankBuilder
    from metrics import format_metric, metric_to_report_value, summarize
    from models import ConditionalRealNVP, EgoClassifier
    from state import adj_to_logits, flatten_state, logits_to_adj, smooth_binary_adj, unflatten_state
    from utils import count_parameters, file_sha1, get_device, load_torch, load_yaml, save_torch, set_seed, ensure_dir

EGO_CACHE_KEYS = (
    "dataset_name",
    "raw_dir",
    "seed",
    "split_seed",
    "feature_project_dim",
    "standardize_model_features",
    "num_hops",
    "max_nodes",
    "allow_neighbor_attr_edits",
    "ego_order_strategy",
    "ego_order_seed",
    "ego_padding_strategy",
)
FLOW_CACHE_KEYS = (
    "seed",
    "split_seed",
    "flow_batch_size",
    "flow_lr",
    "flow_epochs",
    "flow_patience",
    "flow_hidden_dim",
    "flow_num_layers",
)
CF_CACHE_KEYS = (
    "seed",
    "split_seed",
    "cf_opt_steps",
    "cf_opt_lr",
    "lambda_u",
    "lambda_x",
    "rho_local",
    "tau_valid",
    "gamma_a",
    "disable_context_condition",
    "cf_no_edge_edits",
    "cf_generate_on",
    "cf_batch_size",
    "pfr_protocol",
    "pfr_population_rates",
    "pfr_intervention_seed",
    "cf_only_self_attr",
    "context_intervention_mode",
    "hard_edit_masks",
    "project_cf_adjacency",
    "cf_adj_threshold",
    "clip_cf_features",
)


_SESSION_CACHE = {
    "ego": {},
    "flow": {},
    "cf": {},
}


def _session_cache_key(paths: Dict[str, Path], kind: str) -> str:
    return f"{kind}:{paths['cf_root']}"


def _repo_root() -> Path:
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "graphbrace_icf" else here


def artifact_paths(cfg: Dict[str, object]) -> Dict[str, Path]:
    artifact_dir = str(cfg.get("artifact_dir", "results"))
    base = Path(artifact_dir)
    if not base.is_absolute():
        base = _repo_root() / base
    dataset_root = base / str(cfg["dataset_name"])
    seed = int(cfg.get("seed", 0))
    split_seed = int(cfg.get("split_seed", seed))
    cf_cache_seed_raw = cfg.get("cf_cache_seed", seed)
    cf_cache_seed = seed if cf_cache_seed_raw is None else int(cf_cache_seed_raw)
    cf_root = dataset_root / "cf_cache" / f"split_{split_seed}" / f"seed_{cf_cache_seed}"

    run_stamp = str(cfg.get("run_timestamp", "latest"))
    run_logs_dir = dataset_root / "run_logs"
    tmp_prefix = f"{run_stamp}_seed{seed}"

    return {
        "dataset_root": dataset_root,
        "cf_root": cf_root,
        "summary_log": dataset_root / "summary.log",
        "cache_log": cf_root / "cache.log",
        "ego_bank": cf_root / "ego_bank.pt",
        "flow": cf_root / "flow_best.pt",
        "cf": cf_root / "cf_bank.pt",
        "clf": run_logs_dir / f"{tmp_prefix}_clf_best.pt",
        "metrics": run_logs_dir / f"{tmp_prefix}_metrics.pt",
        "seed_metrics": run_logs_dir / f"{tmp_prefix}_metrics.json",
        "run_log": run_logs_dir / f"{run_stamp}.log",
    }


def _subset(cfg: Dict[str, object], keys: Tuple[str, ...]) -> Dict[str, object]:
    return {k: cfg.get(k) for k in keys}


def _ego_cache_meta(cfg: Dict[str, object], graph) -> Dict[str, object]:
    meta_cfg = _subset(cfg, EGO_CACHE_KEYS)
    meta_cfg["seed"] = int(cfg.get("cf_cache_seed", cfg.get("seed", 0)))
    return {
        "config": meta_cfg,
        "num_nodes": int(graph.x_model.shape[0]),
        "feat_dim": int(graph.x_model.shape[1]),
    }


def _flow_cache_meta(cfg: Dict[str, object]) -> Dict[str, object]:
    meta_cfg = _subset(cfg, FLOW_CACHE_KEYS)
    meta_cfg["seed"] = int(cfg.get("cf_cache_seed", cfg.get("seed", 0)))
    return {"config": meta_cfg}


def _cf_cache_meta(cfg: Dict[str, object], flow_path: Optional[Path] = None, flow_sha1_override: Optional[str] = None) -> Dict[str, object]:
    meta_cfg = _subset(cfg, CF_CACHE_KEYS)
    meta_cfg["seed"] = int(cfg.get("cf_cache_seed", cfg.get("seed", 0)))
    if flow_sha1_override is not None:
        flow_sha1 = flow_sha1_override
    elif flow_path is not None and flow_path.exists():
        flow_sha1 = file_sha1(flow_path)
    else:
        flow_sha1 = None
    return {
        "config": meta_cfg,
        "flow_sha1": flow_sha1,
    }


def _same_meta(saved, current) -> bool:
    return isinstance(saved, dict) and saved == current


def _append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")



def build_condition(sens: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    if sens.ndim == 1:
        sens = sens.unsqueeze(-1)
    return torch.cat([sens.float(), context.float()], dim=-1)


def prepare_flow_inputs(
    bank: Dict[str, torch.Tensor],
    config: Optional[Dict[str, object]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    z = flatten_state(bank["x"].float(), adj_to_logits(smooth_binary_adj(bank["adj"].float())), bank["node_mask"].float())
    context = bank["context"]
    if config is not None and bool(config.get("disable_context_condition", False)):
        context = torch.zeros_like(context)
    cond = build_condition(bank["sens"], context)
    return z, cond


def _counterfactual_condition(
    factual_cond: torch.Tensor,
    adjacency: torch.Tensor,
    factual_mask: torch.Tensor,
    context_max_degree: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Optionally recompute selected structural context channels from soft CF edges.

    The ego-size channel is intentionally retained because the fixed node mask
    defines the local state dimensionality and no node insertion/deletion is
    permitted during the optimization.
    """
    mode = str(mode).lower()
    if mode in {"fixed", "none", ""}:
        return factual_cond
    if mode not in {"degree", "structure", "all"}:
        raise ValueError(f"Unsupported context intervention mode: {mode}")

    valid = factual_mask.unsqueeze(1) * factual_mask.unsqueeze(2)
    a = 0.5 * (adjacency + adjacency.transpose(1, 2))
    a = a * valid
    a = a * (1.0 - torch.eye(a.shape[1], device=a.device).unsqueeze(0))
    n = factual_mask.sum(dim=1).clamp_min(1.0)
    denom = (n - 1.0).clamp_min(1.0)
    max_degree = context_max_degree.to(a.device).reshape(1).clamp_min(1.0)

    root_weight = a[:, 0, :] * factual_mask
    root_degree = root_weight.sum(dim=1) / max_degree
    density = a.sum(dim=(1, 2)) / (n * denom)
    local_degrees = a.sum(dim=2)
    neigh_degree = (root_weight * local_degrees).sum(dim=1) / root_weight.sum(dim=1).clamp_min(1e-6)
    neigh_degree = neigh_degree / max_degree
    inside_ratio = root_weight.sum(dim=1) / denom

    cond = factual_cond.clone()
    if mode in {"degree", "all"}:
        cond[:, 1] = root_degree
        cond[:, 4] = neigh_degree
    if mode in {"structure", "all"}:
        cond[:, 3] = density
        cond[:, 5] = inside_ratio
    return cond


def train_flow(
    bank: Dict[str, torch.Tensor],
    flow: ConditionalRealNVP,
    config: Dict[str, object],
    device: torch.device,
    save_path: Optional[Path] = None,
) -> Dict[str, object]:
    z, cond = prepare_flow_inputs(bank, config)
    ds = TensorDataset(z, cond)
    dl = DataLoader(ds, batch_size=int(config["flow_batch_size"]), shuffle=True)
    flow.to(device)
    opt = torch.optim.Adam(flow.parameters(), lr=float(config["flow_lr"]), weight_decay=float(config["weight_decay"]))
    best = float("inf")
    best_ckpt = None
    patience = int(config.get("flow_patience", 20))
    bad = 0
    for epoch in range(1, int(config["flow_epochs"]) + 1):
        flow.train()
        losses = []
        for zb, cb in dl:
            zb = zb.to(device)
            cb = cb.to(device)
            loss = -flow.log_prob(zb, cb).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        mean_loss = float(np.mean(losses))
        print(f"[flow] epoch {epoch:03d}/{int(config['flow_epochs']):03d} nll={mean_loss:.4f}")
        if mean_loss < best:
            best = mean_loss
            bad = 0
            best_ckpt = {
                "model": {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()},
                "best_nll": best,
            }
            if save_path is not None:
                ensure_dir(save_path.parent)
                torch.save(best_ckpt, save_path)
        else:
            bad += 1
        if bad >= patience:
            print(f"[flow] early stop at epoch {epoch:03d} (patience={patience})")
            break
    if best_ckpt is None:
        best_ckpt = {
            "model": {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()},
            "best_nll": best,
        }
        if save_path is not None:
            ensure_dir(save_path.parent)
            torch.save(best_ckpt, save_path)
    return best_ckpt


def decode_state(flow: ConditionalRealNVP, u: torch.Tensor, cond: torch.Tensor, max_nodes: int, feat_dim: int):
    z, _ = flow.inverse(u, cond)
    x_cf, a_logits_cf, _ = unflatten_state(z, max_nodes=max_nodes, feat_dim=feat_dim)
    a_cf = logits_to_adj(a_logits_cf)
    return x_cf, a_cf


def _cf_indices(bank: Dict[str, torch.Tensor], config: Dict[str, object]) -> torch.Tensor:
    mode = str(config.get("cf_generate_on", "all")).lower()
    if mode == "labeled":
        idx = torch.unique(torch.cat([bank["idx_train"], bank["idx_val"], bank["idx_test"]], dim=0))
        return idx.long()
    return torch.arange(bank["x"].shape[0], dtype=torch.long)


def _cf_batch_size(config: Dict[str, object], device: torch.device) -> int:
    if "cf_batch_size" in config:
        return int(config["cf_batch_size"])
    return 256 if device.type == "cuda" else 32


def _use_self_attr_only_cf(config: Dict[str, object]) -> bool:
    return bool(config.get("cf_only_self_attr", False))


def _self_attr_only_masks(
    factual_mask: torch.Tensor,
    feat_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allow edits only to the root node's attributes, never to adjacency."""
    editable_x = torch.zeros(
        factual_mask.shape[0], factual_mask.shape[1], feat_dim,
        dtype=torch.float32,
        device=factual_mask.device,
    )
    editable_adj = torch.zeros(
        factual_mask.shape[0], factual_mask.shape[1], factual_mask.shape[1],
        dtype=torch.float32,
        device=factual_mask.device,
    )
    if factual_mask.shape[1] > 0:
        editable_x[:, 0, :] = factual_mask[:, 0].unsqueeze(-1)
    return editable_x, editable_adj


def _project_counterfactual_state(
    x_cf: torch.Tensor,
    a_cf: torch.Tensor,
    factual_x: torch.Tensor,
    factual_a: torch.Tensor,
    factual_m: torch.Tensor,
    editable_x: torch.Tensor,
    editable_a: torch.Tensor,
    hard_edit_masks: bool,
    project_adjacency: bool,
    adjacency_threshold: Optional[float],
    feature_min: Optional[torch.Tensor],
    feature_max: Optional[torch.Tensor],
    clip_features: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply optional hard edit masks and a differentiable valid-graph projection."""
    if hard_edit_masks:
        x_cf = factual_x + editable_x * (x_cf - factual_x)
        a_cf = factual_a + editable_a * (a_cf - factual_a)
    if project_adjacency:
        valid = factual_m.unsqueeze(1) * factual_m.unsqueeze(2)
        a_cf = 0.5 * (a_cf + a_cf.transpose(1, 2))
        a_cf = a_cf * valid
        diagonal = torch.eye(a_cf.shape[1], dtype=a_cf.dtype, device=a_cf.device).unsqueeze(0)
        a_cf = a_cf * (1.0 - diagonal)
        if adjacency_threshold is not None:
            binary = (a_cf >= float(adjacency_threshold)).to(a_cf.dtype)
            a_cf = a_cf + (binary - a_cf).detach()
        x_cf = x_cf * factual_m.unsqueeze(-1)
    if clip_features:
        if feature_min is None or feature_max is None:
            raise ValueError("feature clipping requires feature_min and feature_max")
        x_cf = torch.maximum(torch.minimum(x_cf, feature_max.reshape(1, 1, -1)), feature_min.reshape(1, 1, -1))
    return x_cf, a_cf


def _pfr_population_rates(config: Dict[str, object]) -> List[float]:
    raw = config.get("pfr_population_rates", [0.0, 0.5, 1.0])
    rates = [float(v) for v in raw]
    if not rates:
        raise ValueError("pfr_population_rates must not be empty")
    for rate in rates:
        if rate < 0.0 or rate > 1.0:
            raise ValueError(f"pfr population rate must be in [0, 1], got {rate}")
    return rates


def _population_sensitive_worlds(
    sens: torch.Tensor,
    rates: List[float],
    seed: int,
) -> torch.Tensor:
    num_nodes = int(sens.numel())
    worlds = []
    rng = np.random.RandomState(seed)
    for rate in rates:
        target = torch.zeros(num_nodes, dtype=torch.float32)
        num_group_one = int(rate * num_nodes)
        if num_group_one == num_nodes:
            target.fill_(1.0)
        elif num_group_one > 0:
            selected = rng.choice(num_nodes, size=num_group_one, replace=False)
            target[torch.from_numpy(selected).long()] = 1.0
        worlds.append(target)
    return torch.stack(worlds, dim=0)


def _optimize_cf_batch(
    flow: ConditionalRealNVP,
    u0: torch.Tensor,
    factual_x: torch.Tensor,
    factual_a: torch.Tensor,
    factual_m: torch.Tensor,
    editable_x: torch.Tensor,
    editable_a: torch.Tensor,
    cond_cf: torch.Tensor,
    max_nodes: int,
    feat_dim: int,
    steps: int,
    lr: float,
    lambda_u: float,
    lambda_x: float,
    rho_local: float,
    tau_valid: float,
    gamma_a: float,
    context_max_degree: torch.Tensor,
    context_intervention_mode: str,
    hard_edit_masks: bool,
    project_cf_adjacency: bool,
    cf_adj_threshold: Optional[float],
    feature_min: Optional[torch.Tensor],
    feature_max: Optional[torch.Tensor],
    clip_cf_features: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    u_cf = u0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u_cf], lr=lr)

    for _ in range(steps):
        _, provisional_a = decode_state(flow, u_cf, cond_cf, max_nodes=max_nodes, feat_dim=feat_dim)
        active_cond = _counterfactual_condition(
            cond_cf,
            provisional_a,
            factual_m,
            context_max_degree,
            context_intervention_mode,
        )
        x_cf, a_cf = decode_state(flow, u_cf, active_cond, max_nodes=max_nodes, feat_dim=feat_dim)
        x_cf, a_cf = _project_counterfactual_state(
            x_cf, a_cf, factual_x, factual_a, factual_m, editable_x, editable_a,
            hard_edit_masks=hard_edit_masks,
            project_adjacency=project_cf_adjacency,
            adjacency_threshold=cf_adj_threshold,
            feature_min=feature_min,
            feature_max=feature_max,
            clip_features=clip_cf_features,
        )
        dx = torch.abs(factual_x - x_cf).mean(dim=(1, 2))
        da = torch.abs(factual_a - a_cf).mean(dim=(1, 2))
        du = torch.mean((u_cf - u0) ** 2, dim=1)

        local_x = torch.abs((1.0 - editable_x) * (x_cf - factual_x)).mean(dim=(1, 2))
        local_a = torch.abs((1.0 - editable_a) * (a_cf - factual_a)).mean(dim=(1, 2))
        local = local_x + local_a

        sym = torch.abs(a_cf - a_cf.transpose(1, 2)).mean(dim=(1, 2))
        diag = torch.abs(torch.diagonal(a_cf, dim1=1, dim2=2)).mean(dim=1)
        valid_mask = factual_m.unsqueeze(1) * factual_m.unsqueeze(2)
        pad_pen = torch.abs(a_cf * (1.0 - valid_mask)).mean(dim=(1, 2)) + torch.abs(x_cf * (1.0 - factual_m.unsqueeze(-1))).mean(dim=(1, 2))
        valid = sym + diag + pad_pen

        loss = lambda_x * dx + gamma_a * da + lambda_u * du + rho_local * local + tau_valid * valid
        loss = loss.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([u_cf], 5.0)
        opt.step()

    with torch.no_grad():
        _, provisional_a = decode_state(flow, u_cf.detach(), cond_cf, max_nodes=max_nodes, feat_dim=feat_dim)
        active_cond = _counterfactual_condition(
            cond_cf,
            provisional_a,
            factual_m,
            context_max_degree,
            context_intervention_mode,
        )
        x_cf, a_cf = decode_state(flow, u_cf.detach(), active_cond, max_nodes=max_nodes, feat_dim=feat_dim)
        x_cf, a_cf = _project_counterfactual_state(
            x_cf, a_cf, factual_x, factual_a, factual_m, editable_x, editable_a,
            hard_edit_masks=hard_edit_masks,
            project_adjacency=project_cf_adjacency,
            adjacency_threshold=cf_adj_threshold,
            feature_min=feature_min,
            feature_max=feature_max,
            clip_features=clip_cf_features,
        )
    return x_cf, a_cf


def generate_counterfactual_bank(
    bank: Dict[str, torch.Tensor],
    flow: ConditionalRealNVP,
    config: Dict[str, object],
    device: torch.device,
    save_path: Optional[Path] = None,
) -> Dict[str, torch.Tensor]:
    max_nodes = bank["x"].shape[1]
    feat_dim = bank["x"].shape[2]
    z, cond = prepare_flow_inputs(bank, config)
    z = z.to(device)
    cond = cond.to(device)
    flow.to(device)
    flow.eval()

    factual_x = bank["x"].to(device).float()
    factual_a = bank["adj"].to(device).float()
    factual_m = bank["node_mask"].to(device).float()
    editable_x = bank["editable_x_mask"].to(device).float()
    editable_a = bank["editable_a_mask"].to(device).float()
    self_attr_only = _use_self_attr_only_cf(config)
    if self_attr_only:
        editable_x, editable_a = _self_attr_only_masks(factual_m, feat_dim)
    no_edge_edits = bool(config.get("cf_no_edge_edits", False))
    if no_edge_edits:
        editable_a = torch.zeros_like(editable_a)

    with torch.no_grad():
        u_all, _ = flow.forward(z, cond)

    lambda_u = float(config["lambda_u"])
    lambda_x = float(config.get("lambda_x", 1.0))
    rho_local = float(config["rho_local"])
    tau_valid = float(config["tau_valid"])
    gamma_a = float(config["gamma_a"])
    context_intervention_mode = str(config.get("context_intervention_mode", "fixed"))
    context_max_degree = bank.get("context_max_degree", torch.tensor(1.0)).to(device).float()
    hard_edit_masks = bool(config.get("hard_edit_masks", False))
    project_cf_adjacency = bool(config.get("project_cf_adjacency", False))
    cf_adj_threshold = config.get("cf_adj_threshold")
    cf_adj_threshold = None if cf_adj_threshold is None else float(cf_adj_threshold)
    clip_cf_features = bool(config.get("clip_cf_features", False))
    feature_min = bank.get("feature_min")
    feature_max = bank.get("feature_max")
    feature_min = None if feature_min is None else feature_min.to(device).float()
    feature_max = None if feature_max is None else feature_max.to(device).float()
    steps = int(config["cf_opt_steps"])
    lr = float(config["cf_opt_lr"])
    batch_size = _cf_batch_size(config, device)
    cf_indices = _cf_indices(bank, config)
    protocol = str(config.get("pfr_protocol", "single_flip")).lower()

    x_cf_all = bank["x"].clone().float()
    adj_cf_all = bank["adj"].clone().float()
    with tqdm(total=int(cf_indices.numel()), desc="Generating CF ego-graphs") as pbar:
        for start in range(0, cf_indices.numel(), batch_size):
            batch_idx = cf_indices[start:start + batch_size].to(device)
            u0 = u_all[batch_idx].detach()
            ccf = cond[batch_idx].detach().clone()
            ccf[:, 0] = 1.0 - ccf[:, 0]

            x_cf, a_cf = _optimize_cf_batch(
                flow=flow,
                u0=u0,
                factual_x=factual_x[batch_idx],
                factual_a=factual_a[batch_idx],
                factual_m=factual_m[batch_idx],
                editable_x=editable_x[batch_idx],
                editable_a=editable_a[batch_idx],
                cond_cf=ccf,
                max_nodes=max_nodes,
                feat_dim=feat_dim,
                steps=steps,
                lr=lr,
                lambda_u=lambda_u,
                lambda_x=lambda_x,
                rho_local=rho_local,
                tau_valid=tau_valid,
                gamma_a=gamma_a,
                context_max_degree=context_max_degree,
                context_intervention_mode=context_intervention_mode,
                hard_edit_masks=hard_edit_masks,
                project_cf_adjacency=project_cf_adjacency,
                cf_adj_threshold=cf_adj_threshold,
                feature_min=feature_min,
                feature_max=feature_max,
                clip_cf_features=clip_cf_features,
            )

            if self_attr_only:
                x_mask = editable_x[batch_idx]
                x_cf = factual_x[batch_idx] * (1.0 - x_mask) + x_cf * x_mask
                a_cf = factual_a[batch_idx]
            elif no_edge_edits:
                a_cf = factual_a[batch_idx]

            batch_cpu = batch_idx.cpu()
            x_cf_all[batch_cpu] = x_cf.cpu()
            adj_cf_all[batch_cpu] = a_cf.cpu()
            pbar.update(int(batch_idx.numel()))

    rates = []
    target_worlds = None
    x_cf_worlds = None
    adj_cf_worlds = None
    if protocol == "gear_population":
        rates = _pfr_population_rates(config)
        target_worlds = _population_sensitive_worlds(
            bank["sens"].reshape(-1),
            rates,
            seed=int(config.get("pfr_intervention_seed", 0)),
        )
        factual_sens = bank["sens"].reshape(-1).round().long()
        x_worlds = []
        adj_worlds = []
        for world_idx in range(len(rates)):
            x_world = bank["x"].clone().float()
            adj_world = bank["adj"].clone().float()
            target_sens = target_worlds[world_idx].round().long()
            changed = cf_indices[target_sens[cf_indices] != factual_sens[cf_indices]]
            x_world[changed] = x_cf_all[changed]
            adj_world[changed] = adj_cf_all[changed]
            x_worlds.append(x_world)
            adj_worlds.append(adj_world)
        x_cf_worlds = torch.stack(x_worlds, dim=0)
        adj_cf_worlds = torch.stack(adj_worlds, dim=0)

    out = dict(bank)
    out["x_cf"] = x_cf_all
    out["adj_cf"] = adj_cf_all
    out["node_mask_cf"] = bank["node_mask"].clone().float()
    out["cf_generated_idx"] = cf_indices.cpu()
    out["pfr_protocol"] = protocol
    if x_cf_worlds is not None:
        out["pfr_population_rates"] = torch.tensor(rates, dtype=torch.float32)
        out["pfr_target_sens"] = target_worlds
        out["x_cf_worlds"] = x_cf_worlds
        out["adj_cf_worlds"] = adj_cf_worlds
    if save_path is not None:
        save_torch(out, save_path)
    return out


def _evaluate(model: EgoClassifier, bank: Dict[str, torch.Tensor], idx: torch.Tensor, device: torch.device, batch_size: int):
    model.eval()
    probs, ys, sens = [], [], []
    use_population_pfr = (
        str(bank.get("pfr_protocol", "")).lower() == "gear_population"
        and "x_cf_worlds" in bank
        and "adj_cf_worlds" in bank
    )
    if use_population_pfr:
        num_worlds = int(bank["x_cf_worlds"].shape[0])
        cf_probs = [[] for _ in range(num_worlds)]
    else:
        num_worlds = 1
        cf_probs = [[]]
    dl = DataLoader(idx.tolist(), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch in dl:
            batch = torch.as_tensor(batch, dtype=torch.long)
            x = bank["x"][batch].to(device).float()
            a = bank["adj"][batch].to(device).float()
            m = bank["node_mask"][batch].to(device).float()
            _, logits = model(x, a, m)
            p = torch.sigmoid(logits).cpu().numpy()

            probs.append(p)
            ys.append(bank["y"][batch].cpu().numpy())
            sens.append(bank["sens"][batch].cpu().numpy())
            if use_population_pfr:
                for world_idx in range(num_worlds):
                    xcf = bank["x_cf_worlds"][world_idx, batch].to(device).float()
                    acf = bank["adj_cf_worlds"][world_idx, batch].to(device).float()
                    _, logits_cf = model(xcf, acf, m)
                    cf_probs[world_idx].append(torch.sigmoid(logits_cf).cpu().numpy())
            else:
                xcf = bank["x_cf"][batch].to(device).float()
                acf = bank["adj_cf"][batch].to(device).float()
                mcf = bank["node_mask_cf"][batch].to(device).float()
                _, logits_cf = model(xcf, acf, mcf)
                cf_probs[0].append(torch.sigmoid(logits_cf).cpu().numpy())

    cf_prob_matrix = np.stack([np.concatenate(parts) for parts in cf_probs], axis=0)
    stats = summarize(
        np.concatenate(ys),
        np.concatenate(probs),
        np.concatenate(sens),
        cf_prob_matrix,
    )
    if use_population_pfr:
        rates = bank["pfr_population_rates"].cpu().numpy().tolist()
        for world_idx, rate in enumerate(rates):
            stats[f"PFR@{float(rate):g}"] = stats[f"PFR_world_{world_idx}"]
    return stats


def _history_log_path(save_path: Path) -> Path:
    return save_path.parent / "clf_best_history.log"


def _append_log(path: Path, line: str) -> None:
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _score_for_early_stop(stats: Dict[str, float], metric_name: str, alpha: float = 1.0) -> float:
    metric_name = str(metric_name).upper()
    auc = float(stats.get("AUC", float("nan")))
    f1 = float(stats.get("F1", float("nan")))
    acc = float(stats.get("ACC", float("nan")))
    dsp = float(stats.get("dSP", float("nan")))
    deo = float(stats.get("dEO", float("nan")))

    def nz(x):
        return 0.0 if np.isnan(x) or np.isinf(x) else float(x)

    if metric_name == "AUC":
        return nz(auc)
    if metric_name == "F1":
        return nz(f1)
    if metric_name == "ACC":
        return nz(acc)
    if metric_name == "AUC_FAIR":
        return nz(auc) - alpha * (nz(dsp) + nz(deo))
    if metric_name == "F1_FAIR":
        return nz(f1) - alpha * (nz(dsp) + nz(deo))
    if metric_name in {"TRADEOFF", "FAIRGB", "FAIRGB_TRADEOFF"}:
        return nz(acc) + nz(auc) + nz(f1) - alpha * (nz(dsp) + nz(deo))
    return nz(auc)


def _pretty_split(split_name: str, stats: Dict[str, float], eval_metrics, x100: bool = True) -> str:
    parts = []
    for k in eval_metrics:
        if k in stats:
            parts.append(f"{split_name}_{k}={format_metric(k, stats[k], x100=x100)}")
    return " ".join(parts)


def _epoch_log_line(epoch: int, total_epochs: int, mean_loss: float, early_stop_metric: str, score: float, val_stats: Dict[str, float], test_stats: Dict[str, float], eval_metrics, report_x100: bool) -> str:
    parts = [
        f"[Epoch {epoch:03d}/{total_epochs:03d}]",
        f"loss={mean_loss:.4f}",
        f"{early_stop_metric}={score:.4f}",
        _pretty_split("val", val_stats, eval_metrics, x100=report_x100),
        _pretty_split("test", test_stats, eval_metrics, x100=report_x100),
    ]
    return " | ".join(parts)


def train_classifier(
    bank: Dict[str, torch.Tensor],
    model: EgoClassifier,
    config: Dict[str, object],
    device: torch.device,
    save_path: Path,
):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(config["clf_lr"]), weight_decay=float(config["weight_decay"]))
    batch_size = int(config["clf_batch_size"])
    eval_every = int(config.get("eval_every", 1))
    patience = int(config.get("clf_patience", 30))
    early_stop_metric = str(config.get("early_stop_metric", "AUC"))
    early_stop_alpha = float(config.get("early_stop_alpha", 1.0))
    eval_metrics = list(config.get("eval_metrics", ["AUC", "F1", "dSP", "dEO"]))
    report_x100 = bool(config.get("report_x100", True))


    best_score = -float("inf")
    best_epoch = -1
    bad = 0
    best_val = None
    best_test = None

    for epoch in range(1, int(config["clf_epochs"]) + 1):
        model.train()
        dl = DataLoader(bank["idx_train"].tolist(), batch_size=batch_size, shuffle=True)
        epoch_losses = []
        for batch in dl:
            batch = torch.as_tensor(batch, dtype=torch.long)
            x = bank["x"][batch].to(device).float()
            a = bank["adj"][batch].to(device).float()
            m = bank["node_mask"][batch].to(device).float()
            y = bank["y"][batch].to(device).float()

            xcf = bank["x_cf"][batch].to(device).float()
            acf = bank["adj_cf"][batch].to(device).float()
            mcf = bank["node_mask_cf"][batch].to(device).float()

            rep, logits = model(x, a, m)
            rep_cf, logits_cf = model(xcf, acf, mcf)
            task = F.binary_cross_entropy_with_logits(logits, y)
            icf = F.mse_loss(logits, logits_cf)
            rep_loss = F.mse_loss(rep, rep_cf)
            loss = task + float(config["alpha_icf"]) * icf + float(config["beta_rep"]) * rep_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            epoch_losses.append(float(loss.item()))

        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")

        if epoch % eval_every != 0 and epoch != int(config["clf_epochs"]):
            continue

        train_stats = _evaluate(model, bank, bank["idx_train"], device, batch_size)
        val_stats = _evaluate(model, bank, bank["idx_val"], device, batch_size)
        test_stats = _evaluate(model, bank, bank["idx_test"], device, batch_size)
        score = _score_for_early_stop(val_stats, early_stop_metric, early_stop_alpha)

        epoch_line = _epoch_log_line(
            epoch=epoch,
            total_epochs=int(config["clf_epochs"]),
            mean_loss=mean_loss,
            early_stop_metric=early_stop_metric,
            score=float(score),
            val_stats=val_stats,
            test_stats=test_stats,
            eval_metrics=eval_metrics,
            report_x100=report_x100,
        )
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_val = dict(val_stats)
            best_test = dict(test_stats)
            bad = 0
            ensure_dir(save_path.parent)
            torch.save(
                {
                    "model": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val": best_val,
                    "best_test": best_test,
                    "best_score": best_score,
                },
                save_path,
            )
            epoch_line = epoch_line + " | [best]"
        else:
            bad += 1

        print(epoch_line)

        if bad >= patience:
            early_stop_line = f"[clf] early stop at epoch {epoch:03d} (patience={patience})"
            print(early_stop_line)
            break


    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    final_test = _evaluate(model, bank, bank["idx_test"], device, batch_size)
    final_metrics = {
        "train": _evaluate(model, bank, bank["idx_train"], device, batch_size),
        "val": _evaluate(model, bank, bank["idx_val"], device, batch_size),
        "test": final_test,
        "best_epoch": int(ckpt.get("best_epoch", best_epoch)),
        "best_score": float(ckpt.get("best_score", best_score)),
    }
    return final_metrics


class _TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()


@contextmanager
def _tee_output(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8", buffering=1) as fp:
        tee_out = _TeeStream(sys.stdout, fp)
        tee_err = _TeeStream(sys.stderr, fp)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            yield


def _log_cache(paths: Dict[str, Path], message: str, persist_cache_to_disk: bool = True) -> None:
    print(message)
    if persist_cache_to_disk:
        _append_log(paths["cache_log"], message)


def _build_seed_list(cfg: Dict[str, object], args) -> List[int]:
    if args.seeds is not None and str(args.seeds).strip() != "":
        parts = [p.strip() for p in str(args.seeds).split(",")]
        seeds = [int(p) for p in parts if p != ""]
        if not seeds:
            raise ValueError('参数 --seeds 解析后为空，例如 --seeds "0,1,2,3,4"')
        return seeds
    start_seed = int(args.seed) if args.seed is not None else int(cfg.get("seed", 0))
    n = int(cfg.get("num_seeds", args.num_seeds))
    n = max(1, n)
    return list(range(start_seed, start_seed + n))


def _summary_record(seed_list: List[int], all_metrics: List[Dict[str, object]], cfg: Dict[str, object]) -> Dict[str, object]:
    eval_metrics = list(cfg.get("eval_metrics", ["AUC", "F1", "dSP", "dEO"]))
    if str(cfg.get("pfr_protocol", "")).lower() == "gear_population":
        eval_metrics.extend(f"PFR@{rate:g}" for rate in _pfr_population_rates(cfg))
    out = {
        "type": "summary",
        "seeds": [int(s) for s in seed_list],
        "num_seeds": len(seed_list),
    }
    for split in ("train", "val", "test"):
        for k in eval_metrics:
            vals = [float(m[split][k]) for m in all_metrics if split in m and k in m[split]]
            if not vals:
                continue
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            out[f"{split}_{k}_mean"] = mean_v
            out[f"{split}_{k}_std"] = std_v
            out[f"{split}_{k}_mean_report"] = metric_to_report_value(k, mean_v, x100=bool(cfg.get("report_x100", True)))
            out[f"{split}_{k}_std_report"] = metric_to_report_value(k, std_v, x100=bool(cfg.get("report_x100", True)))
    return out


def _display_metrics(cfg: Dict[str, object]) -> List[str]:
    metrics = [str(m) for m in cfg.get("eval_metrics", ["AUC", "F1", "dSP", "dEO"])]
    if str(cfg.get("pfr_protocol", "")).lower() == "gear_population":
        metrics.extend(f"PFR@{rate:g}" for rate in _pfr_population_rates(cfg))
    return metrics


def _fmt_report_number(metric_name: str, value: float, cfg: Dict[str, object]) -> str:
    rep = metric_to_report_value(metric_name, float(value), x100=bool(cfg.get("report_x100", True)))
    return f"{rep:>6.2f}"


def _seed_line(seed: int, metrics: Dict[str, object], cfg: Dict[str, object], split: str = "test") -> str:
    stats = metrics.get(split, {})
    items = []
    for m in _display_metrics(cfg):
        if m in stats:
            items.append(f"{m}: {_fmt_report_number(m, stats[m], cfg)}")
    body = " | ".join(items)
    return f"[Seed {seed}] best_epoch={int(metrics.get('best_epoch', -1)):>3d} | {body}"


def _summary_line(summary: Dict[str, object], cfg: Dict[str, object], split: str = "test") -> str:
    items = []
    for m in _display_metrics(cfg):
        mk = f"{split}_{m}_mean"
        sk = f"{split}_{m}_std"
        if mk in summary and sk in summary:
            mean_s = _fmt_report_number(m, summary[mk], cfg)
            std_s = _fmt_report_number(m, summary[sk], cfg)
            items.append(f"{m}: {mean_s} ± {std_s}")
    return "[Summary] mean ± std | " + " | ".join(items)


def _print_summary(summary: Dict[str, object], cfg: Dict[str, object]) -> None:
    print(_summary_line(summary, cfg, split="test"))


def _print_final_metrics(metrics, cfg):
    eval_metrics = list(cfg.get("eval_metrics", ["AUC", "F1", "dSP", "dEO"]))
    if str(cfg.get("pfr_protocol", "")).lower() == "gear_population":
        eval_metrics.extend(f"PFR@{rate:g}" for rate in _pfr_population_rates(cfg))
    report_x100 = bool(cfg.get("report_x100", True))
    print("==== Final Metrics ====")
    for split in ["train", "val", "test"]:
        vals = metrics.get(split, {})
        pretty = []
        for k in eval_metrics:
            if k in vals:
                pretty.append(f"{k}={format_metric(k, vals[k], x100=report_x100)}")
        print(f"{split}: " + " | ".join(pretty))
    if "best_epoch" in metrics:
        print(f"best_epoch: {metrics['best_epoch']}")
    if "best_score" in metrics:
        print(f"best_score: {metrics['best_score']:.4f}")


def _load_or_build_ego_bank(
    cfg,
    graph,
    paths,
    use_cf_cache: bool,
    force_ego: bool,
    persist_cf_cache_to_disk: bool,
):
    meta = _ego_cache_meta(cfg, graph)
    cache_key = _session_cache_key(paths, "ego")

    if use_cf_cache and not force_ego:
        if not persist_cf_cache_to_disk and cache_key in _SESSION_CACHE["ego"]:
            bank = copy.deepcopy(_SESSION_CACHE["ego"][cache_key])
            if _same_meta(bank.get("cache_meta"), meta):
                _log_cache(paths, "[cache] Using in-memory ego bank.", persist_cache_to_disk=False)
                return bank
            _log_cache(paths, "[cache] In-memory ego bank metadata mismatch. Rebuilding ego bank...", persist_cache_to_disk=False)

        if persist_cf_cache_to_disk and paths["ego_bank"].exists():
            bank = load_torch(paths["ego_bank"])
            if _same_meta(bank.get("cache_meta"), meta):
                _log_cache(paths, f"[cache] Using cached ego bank: {paths['ego_bank']}", persist_cache_to_disk=True)
                return bank
            _log_cache(paths, "[cache] Ego bank metadata mismatch. Rebuilding ego bank...", persist_cache_to_disk=True)

    bank = EgoBankBuilder(
        graph=graph,
        num_hops=int(cfg["num_hops"]),
        max_nodes=int(cfg["max_nodes"]),
        allow_neighbor_attr_edits=bool(cfg.get("allow_neighbor_attr_edits", False)),
        order_strategy=str(cfg.get("ego_order_strategy", "degree")),
        order_seed=int(cfg.get("ego_order_seed", cfg.get("seed", 0))),
        padding_strategy=str(cfg.get("ego_padding_strategy", "zero")),
    ).build()
    bank["idx_train"] = graph.idx_train
    bank["idx_val"] = graph.idx_val
    bank["idx_test"] = graph.idx_test
    bank["cache_meta"] = meta

    if persist_cf_cache_to_disk:
        save_torch(bank, paths["ego_bank"])
        _log_cache(paths, f"[cache] Saved ego bank: {paths['ego_bank']}", persist_cache_to_disk=True)
    else:
        _SESSION_CACHE["ego"][cache_key] = copy.deepcopy(bank)
        _log_cache(paths, "[cache] Built ego bank and kept it in memory for this run.", persist_cache_to_disk=False)
    return bank


def _load_or_train_flow(
    bank,
    cfg,
    device,
    paths,
    use_cf_cache: bool,
    force_flow: bool,
    persist_cf_cache_to_disk: bool,
):
    z, cond = prepare_flow_inputs(bank, cfg)
    flow = ConditionalRealNVP(dim=z.shape[1], cond_dim=cond.shape[1], hidden_dim=int(cfg["flow_hidden_dim"]), num_layers=int(cfg["flow_num_layers"]))
    print(f"[flow] params={count_parameters(flow)} z_dim={z.shape[1]} cond_dim={cond.shape[1]}")
    meta = _flow_cache_meta(cfg)
    cache_key = _session_cache_key(paths, "flow")

    if use_cf_cache and not force_flow:
        if not persist_cf_cache_to_disk and cache_key in _SESSION_CACHE["flow"]:
            ckpt = copy.deepcopy(_SESSION_CACHE["flow"][cache_key])
            if _same_meta(ckpt.get("cache_meta"), meta):
                flow.load_state_dict(ckpt["model"])
                _log_cache(paths, "[cache] Using in-memory flow checkpoint.", persist_cache_to_disk=False)
                return flow, ckpt
            _log_cache(paths, "[cache] In-memory flow checkpoint metadata mismatch. Retraining flow...", persist_cache_to_disk=False)

        if persist_cf_cache_to_disk and paths["flow"].exists():
            ckpt = torch.load(paths["flow"], map_location="cpu")
            if _same_meta(ckpt.get("cache_meta"), meta):
                flow.load_state_dict(ckpt["model"])
                _log_cache(paths, f"[cache] Using cached flow checkpoint: {paths['flow']}", persist_cache_to_disk=True)
                return flow, ckpt
            _log_cache(paths, "[cache] Flow checkpoint metadata mismatch. Retraining flow...", persist_cache_to_disk=True)

    ckpt = train_flow(bank, flow, cfg, device, paths["flow"] if persist_cf_cache_to_disk else None)
    ckpt["cache_meta"] = meta

    if persist_cf_cache_to_disk:
        torch.save(ckpt, paths["flow"])
    else:
        _SESSION_CACHE["flow"][cache_key] = copy.deepcopy(ckpt)
        _log_cache(paths, "[cache] Trained flow and kept it in memory for this run.", persist_cache_to_disk=False)

    flow.load_state_dict(ckpt["model"])
    return flow, ckpt


def _load_or_generate_cf(
    bank,
    flow,
    cfg,
    device,
    paths,
    use_cf_cache: bool,
    force_cf: bool,
    persist_cf_cache_to_disk: bool,
    flow_ckpt: Optional[Dict[str, object]] = None,
):
    flow_sha1_override = None
    if flow_ckpt is not None:
        flow_sha1_override = str(flow_ckpt.get("best_nll", "memory"))
    meta = _cf_cache_meta(
        cfg,
        paths["flow"] if persist_cf_cache_to_disk else None,
        flow_sha1_override=flow_sha1_override,
    )
    cache_key = _session_cache_key(paths, "cf")

    if use_cf_cache and not force_cf:
        if not persist_cf_cache_to_disk and cache_key in _SESSION_CACHE["cf"]:
            cf_bank = copy.deepcopy(_SESSION_CACHE["cf"][cache_key])
            if _same_meta(cf_bank.get("cache_meta"), meta):
                _log_cache(paths, "[cache] Using in-memory CF bank.", persist_cache_to_disk=False)
                return cf_bank
            _log_cache(paths, "[cache] In-memory CF bank metadata mismatch. Regenerating CF bank...", persist_cache_to_disk=False)

        if persist_cf_cache_to_disk and paths["cf"].exists():
            cf_bank = load_torch(paths["cf"])
            if _same_meta(cf_bank.get("cache_meta"), meta):
                _log_cache(paths, f"[cache] Using cached CF bank: {paths['cf']}", persist_cache_to_disk=True)
                return cf_bank
            _log_cache(paths, "[cache] CF bank metadata mismatch. Regenerating CF bank...", persist_cache_to_disk=True)

    cf_bank = generate_counterfactual_bank(
        bank,
        flow,
        cfg,
        device,
        paths["cf"] if persist_cf_cache_to_disk else None,
    )
    cf_bank["cache_meta"] = meta

    if persist_cf_cache_to_disk:
        save_torch(cf_bank, paths["cf"])
        _log_cache(paths, f"[cache] Saved CF bank: {paths['cf']}", persist_cache_to_disk=True)
    else:
        _SESSION_CACHE["cf"][cache_key] = copy.deepcopy(cf_bank)
        _log_cache(paths, "[cache] Generated CF bank and kept it in memory for this run.", persist_cache_to_disk=False)
    return cf_bank


def _train_classifier_once(cf_bank, cfg, device, paths):
    history_log_path = _history_log_path(paths["clf"])
    if history_log_path.exists():
        history_log_path.unlink()

    model = EgoClassifier(
        feat_dim=cf_bank["x"].shape[-1],
        hidden_dim=int(cfg["clf_hidden_dim"]),
        num_layers=int(cfg["clf_num_layers"]),
        dropout=float(cfg["clf_dropout"]),
    )
    metrics = train_classifier(cf_bank, model, cfg, device, paths["clf"])
    if bool(cfg.get("save_seed_metrics", False)):
        ensure_dir(paths["seed_metrics"].parent)
        with open(paths["seed_metrics"], "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=True, indent=2)

    if not bool(cfg.get("keep_classifier_artifacts", False)):
        if paths["clf"].exists():
            paths["clf"].unlink()
        if paths["metrics"].exists():
            paths["metrics"].unlink()
    return metrics


def _run_one_seed(base_cfg: Dict[str, object], args, seed: int):
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = int(seed)
    if cfg.get("split_seed") is None:
        cfg["split_seed"] = int(seed)
    if cfg.get("cf_cache_seed") is None:
        cfg["cf_cache_seed"] = int(seed)
    device_name = args.device or cfg.get("device", "auto")
    device = get_device(device_name)
    set_seed(int(cfg["seed"]), deterministic_strict=bool(cfg.get("deterministic_strict", False)))
    use_cf_cache = bool(cfg.get("use_cf_cache", True)) and (not bool(args.no_cf_cache))
    persist_cf_cache_to_disk = bool(cfg.get("persist_cf_cache_to_disk", False))
    share_cf_cache_mode = bool(cfg.get("share_cf_cache_across_seeds_active", False))
    cf_cache_seed = int(cfg.get("cf_cache_seed", cfg["seed"]))
    is_cf_cache_builder = share_cf_cache_mode and use_cf_cache and int(seed) == cf_cache_seed
    effective_use_cf_cache = use_cf_cache and (not is_cf_cache_builder)
    force_ego = bool(args.force_ego) or is_cf_cache_builder
    force_flow = bool(args.force_flow) or is_cf_cache_builder
    force_cf = bool(args.force_cf) or is_cf_cache_builder
    paths = artifact_paths(cfg)
    print(f"===== Seed {seed} =====")
    if is_cf_cache_builder:
        target_desc = paths["cf_root"] if persist_cf_cache_to_disk else "current process memory"
        _log_cache(
            paths,
            f"[cache] Seed {seed} is the CF cache builder. Ignore any existing ego/flow/CF cache and rebuild from scratch: {target_desc}",
            persist_cache_to_disk=persist_cf_cache_to_disk,
        )
    elif use_cf_cache and cf_cache_seed != int(cfg["seed"]):
        target_desc = paths["cf_root"] if persist_cf_cache_to_disk else "shared in-memory cache of this run"
        _log_cache(
            paths,
            f"[cache] Seed {seed} will reuse CF cache from seed {cf_cache_seed}: {target_desc}",
            persist_cache_to_disk=persist_cf_cache_to_disk,
        )
    graph = load_graph_data(cfg)
    bank = _load_or_build_ego_bank(
        cfg,
        graph,
        paths,
        use_cf_cache=effective_use_cf_cache,
        force_ego=force_ego,
        persist_cf_cache_to_disk=persist_cf_cache_to_disk,
    )
    flow = None
    flow_ckpt = None
    if args.stage in {"flow", "cf", "clf", "all"}:
        flow, flow_ckpt = _load_or_train_flow(
            bank,
            cfg,
            device,
            paths,
            use_cf_cache=effective_use_cf_cache,
            force_flow=force_flow,
            persist_cf_cache_to_disk=persist_cf_cache_to_disk,
        )
    if args.stage == "flow":
        return None, cfg, paths
    cf_bank = None
    if args.stage in {"cf", "clf", "all"}:
        cf_bank = _load_or_generate_cf(
            bank,
            flow,
            cfg,
            device,
            paths,
            use_cf_cache=effective_use_cf_cache,
            force_cf=force_cf,
            persist_cf_cache_to_disk=persist_cf_cache_to_disk,
            flow_ckpt=flow_ckpt,
        )
    if args.stage == "cf":
        return None, cfg, paths
    assert cf_bank is not None
    metrics = _train_classifier_once(cf_bank, cfg, device, paths)
    _print_final_metrics(metrics, cfg)
    return metrics, cfg, paths


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--stage", type=str, default="all", choices=["flow", "cf", "clf", "all"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Override the starting seed in the YAML file.")
    parser.add_argument("--seeds", type=str, default=None, help='Explicit seed list, e.g. "0,1,2,3,4".')
    parser.add_argument("--num-seeds", type=int, default=5, help="Number of consecutive seeds when --seeds is omitted.")
    parser.add_argument("--force-ego", action="store_true")
    parser.add_argument("--force-flow", action="store_true")
    parser.add_argument("--force-cf", action="store_true")
    parser.add_argument("--no-cf-cache", action="store_true", help="Disable ego, flow, and counterfactual cache reuse.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    seed_list = _build_seed_list(cfg, args)
    cfg["run_timestamp"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_paths = artifact_paths(cfg)

    with _tee_output(session_paths["run_log"]):
        print(f"[log] Combined run log: {session_paths['run_log']}")
        print(f"[log] Run timestamp: {cfg['run_timestamp']}")

        share_cf_cache_across_seeds = bool(cfg.get("share_cf_cache_across_seeds", True)) and len(seed_list) > 1
        cfg["share_cf_cache_across_seeds_active"] = share_cf_cache_across_seeds
        if share_cf_cache_across_seeds:
            cfg["cf_cache_seed"] = int(cfg.get("cf_cache_seed", 0) if cfg.get("cf_cache_seed") is not None else 0)
            print(f"[cache] Shared CF cache enabled across seeds. Seed {cfg['cf_cache_seed']} will rebuild CF cache from scratch in this run; later seeds will reuse it.")
        else:
            cfg["cf_cache_seed"] = None

        all_metrics = []
        used_cfg = None
        used_paths = None

        if share_cf_cache_across_seeds and int(cfg["cf_cache_seed"]) not in seed_list:
            prebuild_args = copy.copy(args)
            prebuild_args.stage = "cf" if args.stage in {"cf", "clf", "all"} else "flow"
            print(f"[cache] Prebuilding shared CF cache with seed {cfg['cf_cache_seed']} because it is not in the requested seed list.")
            _run_one_seed(cfg, prebuild_args, int(cfg["cf_cache_seed"]))

        for i, seed in enumerate(seed_list, start=1):
            print(f"[run] Starting seed {seed} ({i}/{len(seed_list)})")
            metrics, cfg_run, paths = _run_one_seed(cfg, args, seed)
            used_cfg = cfg_run
            used_paths = paths
            if metrics is None:
                continue
            all_metrics.append(metrics)
            line = _seed_line(seed, metrics, cfg_run, split="test")
            print(line)

        if used_paths is None or used_cfg is None or not all_metrics:
            return

        summary = _summary_record(seed_list, all_metrics, used_cfg)
        summary_line = _summary_line(summary, used_cfg, split="test")
        ensure_dir(used_paths["summary_log"].parent)
        with open(used_paths["summary_log"], "a", encoding="utf-8") as f:
            f.write(summary_line + "\n")
        _print_summary(summary, used_cfg)


if __name__ == "__main__":
    main()
