from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.spatial import distance_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class GraphData:
    name: str
    x_raw: torch.Tensor
    x_model: torch.Tensor
    y: torch.Tensor
    sens: torch.Tensor
    adj: sp.csr_matrix
    idx_train: torch.Tensor
    idx_val: torch.Tensor
    idx_test: torch.Tensor
    raw_feature_names: List[str]
    model_feature_names: List[str]
    sens_attr: str
    predict_attr: str


META: Dict[str, Dict[str, object]] = {
    "bail": dict(sens_attr="WHITE", predict_attr="RECID", label_number=100, normalize=True, thresh=0.6),
    "credit": dict(sens_attr="Age", predict_attr="NoDefaultNextMonth", label_number=6000, normalize=True, thresh=0.7),
    "german": dict(sens_attr="Gender", predict_attr="GoodCustomer", label_number=100, normalize=False, thresh=0.8),
    "pokec_z": dict(dataset_key="region_job", sens_attr="region", predict_attr="I_am_working_in_field", label_number=4000, seed=20),
    "pokec_n": dict(dataset_key="region_job_2", sens_attr="region", predict_attr="I_am_working_in_field", label_number=3500, seed=20),
}


def feature_norm(features: torch.Tensor) -> torch.Tensor:
    min_values = features.min(dim=0)[0]
    max_values = features.max(dim=0)[0]
    denom = (max_values - min_values).clone()
    denom[denom == 0] = 1.0
    return 2 * (features - min_values) / denom - 1


def build_relationship(df: pd.DataFrame, thresh: float) -> np.ndarray:
    """FairGB / FairGKD style graph construction for tabular datasets."""
    mat = pd.DataFrame(
        1 / (1 + distance_matrix(df.values, df.values)), columns=df.index, index=df.index
    ).to_numpy()
    edges = []
    rng = np.random.RandomState(912)
    for i in range(mat.shape[0]):
        max_sim = np.sort(mat[i])[-2]
        neigh = np.where(mat[i] > thresh * max_sim)[0]
        rng.shuffle(neigh)
        for j in neigh:
            if j != i:
                edges.append([i, j])
    return np.asarray(edges, dtype=np.int64)


def _sym_adj(num_nodes: int, edges: np.ndarray) -> sp.csr_matrix:
    adj = sp.coo_matrix(
        (np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
        shape=(num_nodes, num_nodes),
        dtype=np.float32,
    )
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = adj + sp.eye(adj.shape[0], dtype=np.float32)
    return adj.tocsr()


def _balanced_split(labels: np.ndarray, label_number: int, seed: int = 20):
    """FairGB style balanced split for bail / credit / german."""
    rng = np.random.RandomState(seed)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    idx_train = np.append(
        idx0[: min(int(0.5 * len(idx0)), label_number // 2)],
        idx1[: min(int(0.5 * len(idx1)), label_number // 2)],
    )
    idx_val = np.append(
        idx0[int(0.5 * len(idx0)) : int(0.75 * len(idx0))],
        idx1[int(0.5 * len(idx1)) : int(0.75 * len(idx1))],
    )
    idx_test = np.append(
        idx0[int(0.75 * len(idx0)) :],
        idx1[int(0.75 * len(idx1)) :],
    )
    return idx_train.astype(np.int64), idx_val.astype(np.int64), idx_test.astype(np.int64)


def _load_bail_credit_german(name: str, raw_dir: Path, split_seed: int):
    meta = META[name]
    sens_attr = str(meta["sens_attr"])
    predict_attr = str(meta["predict_attr"])
    df = pd.read_csv(raw_dir / f"{name}.csv")

    if name == "credit":
        header = [c for c in df.columns if c not in [predict_attr, "Single"]]
    elif name == "german":
        if df["Gender"].dtype == object:
            df.loc[df["Gender"] == "Female", "Gender"] = 1
            df.loc[df["Gender"] == "Male", "Gender"] = 0
        header = [c for c in df.columns if c not in [predict_attr, "OtherLoansAtStore", "PurposeOfLoan"]]
    elif name == "bail":
        header = [c for c in df.columns if c not in [predict_attr, sens_attr]]
    else:
        header = [c for c in df.columns if c != predict_attr]

    edge_file = raw_dir / f"{name}_edges.txt"
    if not edge_file.exists():
        edge_file = raw_dir / f"{name}_edges.txt.gz"
    if edge_file.exists():
        edges_unordered = np.genfromtxt(edge_file).astype(np.int64)
    else:
        edges_unordered = build_relationship(df[header], float(meta["thresh"]))
        np.savetxt(edge_file, edges_unordered, fmt="%d")

    x_np = df[header].astype(np.float32).values
    y_np = df[predict_attr].values.astype(np.int64)
    if name == "german":
        y_np[y_np == -1] = 0
    sens_np = df[sens_attr].astype(np.int64).values

    idx = np.arange(x_np.shape[0])
    idx_map = {j: i for i, j in enumerate(idx)}
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int64).reshape(edges_unordered.shape)
    adj = _sym_adj(y_np.shape[0], edges)
    idx_train, idx_val, idx_test = _balanced_split(y_np, int(meta["label_number"]), seed=int(split_seed))
    return x_np, y_np, sens_np, adj, header, idx_train, idx_val, idx_test


def _pick_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def _read_edge_list_any(edge_path: Path) -> np.ndarray:
    try:
        edges = np.genfromtxt(edge_path, dtype=np.int64)
    except Exception:
        edges = np.loadtxt(edge_path, dtype=np.int64)
    if edges.ndim == 1:
        if edges.size == 0:
            return np.empty((0, 2), dtype=np.int64)
        edges = edges.reshape(1, -1)
    if edges.shape[1] > 2:
        edges = edges[:, :2]
    return edges.astype(np.int64)


def _load_pokec(name: str, raw_dir: Path, split_seed: int, config: Optional[Dict[str, object]] = None):
    """Pokec loading aligned to PJM/FairGB style, with node.csv/edge.txt support."""
    meta = META[name]
    dataset_key = str(meta["dataset_key"])
    default_sens_attr = str(meta["sens_attr"])
    default_predict_attr = str(meta["predict_attr"])
    config = config or {}

    sens_attr = str(config.get("pokec_sens_col", default_sens_attr))
    predict_attr = str(config.get("pokec_label_col", default_predict_attr))

    # Prefer local style:
    # dataset/pokec_n/node.csv + edge.txt
    # dataset/pokec_z/node.csv + edge.txt
    node_path = _pick_existing([
        raw_dir / "node.csv",
        raw_dir / "node.csv.gz",
        raw_dir / "node.txt",
        raw_dir / "node.tsv",
    ])
    edge_path = _pick_existing([
        raw_dir / "edge.txt",
        raw_dir / "edge.csv",
        raw_dir / "edges.txt",
        raw_dir / "edge_list.txt",
    ])

    # Fallback to FairGNN/FairGB style under same directory
    if node_path is None:
        node_path = _pick_existing([
            raw_dir / f"{dataset_key}.csv",
            raw_dir / f"{dataset_key}.txt",
            raw_dir / f"{dataset_key}.tsv",
        ])
    if edge_path is None:
        edge_path = _pick_existing([
            raw_dir / f"{dataset_key}_relationship.txt",
            raw_dir / f"{dataset_key}.edges",
            raw_dir / f"{dataset_key}.edge",
            raw_dir / f"{dataset_key}_edges.txt",
            raw_dir / f"{dataset_key}.txt",
            raw_dir / f"{dataset_key}.csv",
        ])

    # Extra fallback: dataset/pokec/region_job*.csv if raw_dir points to dataset root or dataset/pokec
    if node_path is None or edge_path is None:
        parent = raw_dir.parent
        pokec_root_candidates = []
        if raw_dir.name == "pokec":
            pokec_root_candidates.append(raw_dir)
        else:
            pokec_root_candidates.extend([raw_dir / "pokec", parent / "pokec"])
        for pdir in pokec_root_candidates:
            if pdir.exists():
                node_path = node_path or _pick_existing([
                    pdir / f"{dataset_key}.csv",
                    pdir / f"{dataset_key}.txt",
                    pdir / f"{dataset_key}.tsv",
                ])
                edge_path = edge_path or _pick_existing([
                    pdir / f"{dataset_key}_relationship.txt",
                    pdir / f"{dataset_key}.edges",
                    pdir / f"{dataset_key}.edge",
                    pdir / f"{dataset_key}_edges.txt",
                ])
                if node_path is not None and edge_path is not None:
                    break

    if node_path is None:
        raise FileNotFoundError(
            f"Pokec node file not found. Tried: {raw_dir / 'node.csv'} and {raw_dir / f'{dataset_key}.csv'}"
        )
    if edge_path is None:
        raise FileNotFoundError(
            f"Pokec edge file not found. Tried: {raw_dir / 'edge.txt'} and {raw_dir / f'{dataset_key}_relationship.txt'}"
        )

    df = pd.read_csv(node_path, sep=None, engine="python")

    if sens_attr not in df.columns:
        raise ValueError(f"Sensitive column '{sens_attr}' not found in {node_path}")
    if predict_attr not in df.columns:
        raise ValueError(f"Label column '{predict_attr}' not found in {node_path}")

    # Keep only known labels; PJM-style binary conversion
    df = df.copy()
    y_raw = pd.to_numeric(df[predict_attr], errors="coerce").fillna(-1).astype(np.int64).values
    keep = y_raw >= 0
    if not np.all(keep):
        df = df.loc[keep].reset_index(drop=True)
        y_raw = y_raw[keep]

    sens_raw = pd.to_numeric(df[sens_attr], errors="coerce").fillna(0).astype(np.int64).values
    if set(np.unique(y_raw).tolist()).issubset({0, 1}):
        y_np = y_raw.astype(np.int64)
    else:
        y_np = (y_raw > 0).astype(np.int64)

    if set(np.unique(sens_raw).tolist()).issubset({0, 1}):
        sens_np = sens_raw.astype(np.int64)
    else:
        med = float(np.median(sens_raw.astype(np.float64)))
        sens_np = (sens_raw.astype(np.float64) > med).astype(np.int64)

    # Features: drop sens/label/id columns, as in PJM spirit
    id_candidates = ["user_id", "userid", "uid", "id", "ID", "node_id"]
    id_col = next((c for c in id_candidates if c in df.columns), None)
    drop_cols = {sens_attr, predict_attr}
    if id_col is not None:
        drop_cols.add(id_col)
    header = [c for c in df.columns if c not in drop_cols]
    x_np = df[header].astype(np.float32).values

    edges_unordered = _read_edge_list_any(edge_path)
    num_nodes = len(df)
    src_raw = edges_unordered[:, 0].astype(np.int64)
    dst_raw = edges_unordered[:, 1].astype(np.int64)

    # Prefer id mapping when ids are explicit or endpoints exceed row indices
    id2idx = None
    if id_col is not None:
        node_ids = pd.to_numeric(df[id_col], errors="coerce").fillna(-1).astype(np.int64).values
        need_mapping = (src_raw.max(initial=0) >= num_nodes) or (dst_raw.max(initial=0) >= num_nodes)
        if need_mapping or not np.array_equal(np.sort(np.unique(node_ids)), np.arange(len(np.unique(node_ids)))):
            id2idx = {int(nid): i for i, nid in enumerate(node_ids) if int(nid) != -1}

    if id2idx is not None:
        src = np.array([id2idx.get(int(u), -1) for u in src_raw], dtype=np.int64)
        dst = np.array([id2idx.get(int(v), -1) for v in dst_raw], dtype=np.int64)
        mask = (src >= 0) & (dst >= 0)
        src, dst = src[mask], dst[mask]
    else:
        src, dst = src_raw, dst_raw
        if (src.max(initial=0) >= num_nodes) or (dst.max(initial=0) >= num_nodes) or (src.min(initial=0) < 0) or (dst.min(initial=0) < 0):
            first_col = df.columns[0]
            node_ids = pd.to_numeric(df[first_col], errors="coerce").fillna(-1).astype(np.int64).values
            id2idx2 = {int(nid): i for i, nid in enumerate(node_ids) if int(nid) != -1}
            src2 = np.array([id2idx2.get(int(u), -1) for u in src], dtype=np.int64)
            dst2 = np.array([id2idx2.get(int(v), -1) for v in dst], dtype=np.int64)
            mask = (src2 >= 0) & (dst2 >= 0)
            src, dst = src2[mask], dst2[mask]

    edges = np.stack([src, dst], axis=1).astype(np.int64)
    adj = _sym_adj(y_np.shape[0], edges)

    label_number = int(meta["label_number"])
    idx_train, idx_val, idx_test = _balanced_split(y_np, label_number, seed=int(split_seed))
    return x_np, y_np, sens_np, adj, header, idx_train, idx_val, idx_test, sens_attr, predict_attr


def _reference_preprocess(name: str, x_np: np.ndarray, header: List[str], sens_attr: str) -> torch.Tensor:
    """Reference preprocessing from FairGB / FairGKD before any method-specific transforms."""
    x = torch.tensor(x_np, dtype=torch.float32)
    if bool(META[name].get("normalize", False)):
        x = feature_norm(x)
        if name == "credit":
            sens_idx = header.index(sens_attr)
            x[:, sens_idx] = torch.tensor(x_np[:, sens_idx], dtype=torch.float32)
    return x


def _model_preprocess(
    x_ref: torch.Tensor,
    header: List[str],
    idx_train: np.ndarray,
    feature_project_dim: int,
    standardize_model_features: bool,
):
    x_model_np = x_ref.numpy().copy()
    model_names = list(header)


    if standardize_model_features:
        scaler = StandardScaler()
        scaler.fit(x_model_np[idx_train])
        x_model_np = scaler.transform(x_model_np).astype(np.float32)

    if feature_project_dim > 0 and x_model_np.shape[1] > feature_project_dim:
        pca = PCA(n_components=feature_project_dim, svd_solver="randomized", random_state=0)
        pca.fit(x_model_np[idx_train])
        x_model_np = pca.transform(x_model_np).astype(np.float32)
        model_names = [f"pca_{i}" for i in range(x_model_np.shape[1])]

    return torch.tensor(x_model_np, dtype=torch.float32), model_names


def load_graph_data(config: Dict[str, object]) -> GraphData:
    name = str(config["dataset_name"])
    raw_dir = Path(config["raw_dir"])
    meta = META[name]

    split_seed = int(config.get("split_seed", config.get("seed", 0)))

    if name in {"bail", "credit", "german"}:
        x_np, y_np, sens_np, adj, header, idx_train, idx_val, idx_test = _load_bail_credit_german(name, raw_dir, split_seed=split_seed)
        sens_attr = str(meta["sens_attr"])
        predict_attr = str(meta["predict_attr"])
    else:
        x_np, y_np, sens_np, adj, header, idx_train, idx_val, idx_test, sens_attr, predict_attr = _load_pokec(
            name, raw_dir, split_seed=split_seed, config=config
        )

    x_raw = _reference_preprocess(name=name, x_np=x_np, header=header, sens_attr=sens_attr)
    x_model, model_names = _model_preprocess(
        x_ref=x_raw,
        header=header,
        idx_train=idx_train,
        feature_project_dim=int(config.get("feature_project_dim", 0)),
        standardize_model_features=bool(config.get("standardize_model_features", False)),
    )

    return GraphData(
        name=name,
        x_raw=x_raw,
        x_model=x_model,
        y=torch.tensor(y_np, dtype=torch.long),
        sens=torch.tensor(sens_np, dtype=torch.long),
        adj=adj.tocsr(),
        idx_train=torch.tensor(idx_train, dtype=torch.long),
        idx_val=torch.tensor(idx_val, dtype=torch.long),
        idx_test=torch.tensor(idx_test, dtype=torch.long),
        raw_feature_names=header,
        model_feature_names=model_names,
        sens_attr=sens_attr,
        predict_attr=predict_attr,
    )

