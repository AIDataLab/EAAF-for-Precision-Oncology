# -*- coding: utf-8 -*-
"""
Step 3: GeSuBNet Native Target-Excluded Structural Perturbation Explainer

This version is designed to avoid the common failure mode where an edge_weight-based
mask does not actually affect the original GNN forward pass.

Core idea:
  - DO NOT rely on edge_weight masks.
  - Directly perturb edge_index by deleting/keeping edges.
  - Before scoring/explaining target edge A--B, remove A--B from the message graph.
  - This avoids direct target-edge leakage: using A--B itself to explain A--B.
  - Use logit_drop and prob_drop together to avoid sigmoid saturation.
  - Use random deletion controls to test whether selected explanation edges are stronger than random edges.

Expected GeSuBNet asset structure:
  asset_dir/
    global/
      gene_names.npy
    subtype_0/
      model_config.json
      rs_graph.pt
      gnn_model_step3_state_dict.pt
    subtype_1/
      ...

Candidate files:
  candidate_edges_dir/
    gesubnet/
      subtype_0_candidate_edges_top30.csv
      subtype_1_candidate_edges_top30.csv
      ...

Default graph file is rs_graph.pt, because this is the graph used by GeSuBNet to
generate subtype-specific edges in the original pipeline.

Important:
  This script is target-excluded by design. For each target edge A--B, it first
  removes A--B from the graph used for message passing. It then asks whether the
  remaining neighborhood structure can still support the prediction of A--B.
"""

import os
import sys
import json
import argparse
import importlib
import traceback
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

try:
    from torch_geometric.data import Data
except Exception:
    Data = None

try:
    from torch_geometric.utils import k_hop_subgraph
except Exception:
    k_hop_subgraph = None


# Basic utils

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def save_json(obj, path):
    def convert(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if torch.is_tensor(o):
            return o.detach().cpu().tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=convert)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_torch_load_object(path, map_location="cpu"):
    """
    Load PyG Data or general python objects.
    PyTorch 2.6+ changed torch.load default weights_only=True, so PyG Data needs
    weights_only=False.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def safe_torch_load_weights(path, map_location="cpu"):
    """
    Load a state_dict. For compatibility, if weights_only=True fails, fallback.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception:
        # Some state_dict files may still require full loading in newer PyTorch.
        return safe_torch_load_object(path, map_location=map_location)


def safe_gene_name(x):
    x = str(x)
    bad = ["/", "\\", ":", "*", "?", "\"", "<", ">", "|", " "]
    for c in bad:
        x = x.replace(c, "_")
    return x


def make_edge_key(u, v):
    u = int(u)
    v = int(v)
    if u <= v:
        return f"{u}__{v}"
    return f"{v}__{u}"


def edge_key_to_tuple(key):
    a, b = str(key).split("__")
    return int(a), int(b)


def sigmoid_scalar(x):
    x = float(x)
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    else:
        z = np.exp(x)
        return float(z / (1.0 + z))


def choose_device(device_str):
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("[Warn] CUDA is not available. Use CPU instead.")
        return torch.device("cpu")
    return torch.device(device_str)


def empty_edge_index(device):
    return torch.empty((2, 0), dtype=torch.long, device=device)


# Model loading

def import_model_class(project_root, gnn_type):
    """
    Your project usually has:
      model/GCN.py    class GCN
      model/NeoGNN.py class NeoGNN
      model/GAT.py    class GAT
    """
    if project_root is not None and str(project_root).strip() != "":
        project_root = str(project_root)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

    module_name = f"model.{gnn_type}"
    module = importlib.import_module(module_name)
    model_cls = getattr(module, gnn_type)
    return model_cls


def build_model_from_config(project_root, model_config, device):
    gnn_type = model_config["gnn_type"]
    input_dim = int(model_config["input_dim"])
    hidden_dim = int(model_config.get("hidden_dim", 64))
    out_dim = int(model_config.get("out_dim", 32))

    model_cls = import_model_class(project_root, gnn_type)

    # Match your original training code:
    # GCN(feature_num, 64, 32) / NeoGNN(feature_num,64,32) / GAT(feature_num,64,32)
    model = model_cls(input_dim, hidden_dim, out_dim).to(device)
    return model


def load_subtype_model_from_assets(asset_dir, subtype, project_root, device, prefer_step="step3"):
    subtype_dir = Path(asset_dir) / f"subtype_{subtype}"
    config_path = subtype_dir / "model_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing model_config.json: {config_path}")

    model_config = load_json(config_path)
    model = build_model_from_config(project_root, model_config, device)

    if prefer_step == "step2":
        state_path = subtype_dir / "gnn_model_step2_state_dict.pt"
    else:
        state_path = subtype_dir / "gnn_model_step3_state_dict.pt"

    if not state_path.exists():
        raise FileNotFoundError(f"Missing model state_dict: {state_path}")

    state_dict = safe_torch_load_weights(state_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model, model_config


def load_graph_from_assets(asset_dir, subtype, graph_file_name, device):
    if Data is None:
        raise ImportError("torch_geometric.data.Data is required but not available.")

    p = Path(asset_dir) / f"subtype_{subtype}" / graph_file_name
    if not p.exists():
        raise FileNotFoundError(f"Missing graph file: {p}")

    graph = safe_torch_load_object(p, map_location="cpu")

    if not hasattr(graph, "x") or not hasattr(graph, "edge_index"):
        raise ValueError(f"Loaded object from {p} is not a PyG Data-like object.")

    graph.x = graph.x.float().to(device)
    graph.edge_index = graph.edge_index.long().to(device)

    return graph


def load_gene_names(asset_dir):
    p = Path(asset_dir) / "global" / "gene_names.npy"
    if not p.exists():
        raise FileNotFoundError(f"Missing gene_names.npy: {p}")

    arr = np.load(p, allow_pickle=True)
    return [str(x) for x in arr.tolist()]


# Model scoring

def get_node_embeddings(model, x, edge_index):
    """
    Differentiability is not required here. This function is used for structural
    perturbation scoring.
    """
    candidate_methods = ["encode", "encoder", "get_embedding", "get_embeddings"]

    for name in candidate_methods:
        if hasattr(model, name):
            func = getattr(model, name)
            z = func(x, edge_index)
            if isinstance(z, tuple):
                z = z[0]
            if torch.is_tensor(z) and z.dim() == 2 and z.size(0) == x.size(0):
                return z

    out = model(x, edge_index)
    if isinstance(out, tuple):
        out = out[0]

    if torch.is_tensor(out) and out.dim() == 2 and out.size(0) == x.size(0):
        return out

    raise RuntimeError(
        "Cannot infer node embeddings from model. "
        "Please ensure model(x, edge_index) or model.encode(x, edge_index) returns [num_nodes, dim]."
    )


def edge_logits_from_z(model, z, edge_label_index, score_backend="dot"):
    src = edge_label_index[0].long()
    dst = edge_label_index[1].long()

    if score_backend == "decoder":
        for name in ["decode", "decoder", "score_edges", "predict_edges"]:
            if hasattr(model, name):
                try:
                    func = getattr(model, name)
                    score = func(z, edge_label_index)
                    if isinstance(score, tuple):
                        score = score[0]
                    if torch.is_tensor(score):
                        return score.view(-1)
                except Exception:
                    pass

    # Fallback: dot-product logit. This is consistent with the edge scoring
    # fallback used in the GeSuBNet asset generation code.
    logits = (z[src] * z[dst]).sum(dim=-1)
    return logits.view(-1)


def predict_edge_logit_prob(model, x, edge_index, edge_label_index, score_backend="dot"):
    model.eval()
    z = get_node_embeddings(model, x, edge_index)
    logits = edge_logits_from_z(
        model=model,
        z=z,
        edge_label_index=edge_label_index,
        score_backend=score_backend
    ).view(-1)

    logit = float(logits[0].detach().cpu().item())
    prob = sigmoid_scalar(logit)

    return logit, prob


def score_on_edge_index(model, x, edge_index, u, v, score_backend="dot"):
    device = x.device
    edge_label_index = torch.tensor([[int(u)], [int(v)]], dtype=torch.long, device=device)

    with torch.no_grad():
        logit, prob = predict_edge_logit_prob(
            model=model,
            x=x,
            edge_index=edge_index,
            edge_label_index=edge_label_index,
            score_backend=score_backend
        )
    return logit, prob


# Edge-index structural perturbation

def unique_undirected_edge_keys(edge_index):
    edge_index = edge_index.detach().cpu()
    keys = []
    for u, v in edge_index.t().tolist():
        u, v = int(u), int(v)
        if u == v:
            continue
        keys.append(make_edge_key(u, v))
    return sorted(set(keys), key=lambda k: edge_key_to_tuple(k))


def delete_undirected_keys_from_edge_index(edge_index, keys_to_delete):
    keys_to_delete = set([str(k) for k in keys_to_delete])
    edge_index_cpu = edge_index.detach().cpu()

    keep_cols = []
    for pos, (u, v) in enumerate(edge_index_cpu.t().tolist()):
        key = make_edge_key(u, v)
        if key not in keys_to_delete:
            keep_cols.append(pos)

    if len(keep_cols) == 0:
        return empty_edge_index(edge_index.device)

    keep_cols = torch.tensor(keep_cols, dtype=torch.long, device=edge_index.device)
    return edge_index[:, keep_cols]


def keep_only_undirected_keys_in_edge_index(edge_index, keys_to_keep):
    keys_to_keep = set([str(k) for k in keys_to_keep])
    edge_index_cpu = edge_index.detach().cpu()

    keep_cols = []
    for pos, (u, v) in enumerate(edge_index_cpu.t().tolist()):
        key = make_edge_key(u, v)
        if key in keys_to_keep:
            keep_cols.append(pos)

    if len(keep_cols) == 0:
        return empty_edge_index(edge_index.device)

    keep_cols = torch.tensor(keep_cols, dtype=torch.long, device=edge_index.device)
    return edge_index[:, keep_cols]


def build_local_subgraph(full_graph, target_u, target_v, num_hops):
    """
    Build k-hop local subgraph around the two target nodes.

    Returns:
      local_graph: relabeled local graph
      subset: global node ids of local nodes
      local_u, local_v: target node ids in local graph
      global_to_local: dict
    """
    if k_hop_subgraph is None:
        print("[Warn] k_hop_subgraph is not available. Use full graph as local graph.")
        x = full_graph.x.detach().cpu()
        edge_index = full_graph.edge_index.detach().cpu()
        subset = torch.arange(x.size(0), dtype=torch.long)
        global_to_local = {int(i): int(i) for i in subset.tolist()}
        return Data(x=x, edge_index=edge_index), subset, int(target_u), int(target_v), global_to_local

    x_cpu = full_graph.x.detach().cpu()
    edge_index_cpu = full_graph.edge_index.detach().cpu()

    target_nodes = torch.tensor([int(target_u), int(target_v)], dtype=torch.long)

    subset, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
        node_idx=target_nodes,
        num_hops=int(num_hops),
        edge_index=edge_index_cpu,
        relabel_nodes=True,
        num_nodes=x_cpu.size(0)
    )

    subset = subset.detach().cpu()
    sub_edge_index = sub_edge_index.detach().cpu()

    global_to_local = {int(g): int(i) for i, g in enumerate(subset.tolist())}

    if int(target_u) not in global_to_local or int(target_v) not in global_to_local:
        raise RuntimeError("Target nodes are not included in the local subgraph.")

    local_u = global_to_local[int(target_u)]
    local_v = global_to_local[int(target_v)]

    local_x = x_cpu[subset]
    local_graph = Data(x=local_x, edge_index=sub_edge_index)

    return local_graph, subset, local_u, local_v, global_to_local


def local_edge_table(local_graph, subset, gene_names):
    edge_index = local_graph.edge_index.detach().cpu()

    grouped = {}
    for pos, (lu, lv) in enumerate(edge_index.t().tolist()):
        lu, lv = int(lu), int(lv)
        gu, gv = int(subset[lu]), int(subset[lv])
        if gu == gv:
            continue

        key = make_edge_key(gu, gv)
        if key not in grouped:
            a, b = edge_key_to_tuple(key)
            grouped[key] = {
                "edge_key": key,
                "source_idx": int(a),
                "target_idx": int(b),
                "source_gene": str(gene_names[a]) if a < len(gene_names) else f"gene_{a}",
                "target_gene": str(gene_names[b]) if b < len(gene_names) else f"gene_{b}",
                "local_positions": [],
                "local_source_indices": [],
                "local_target_indices": [],
            }

        grouped[key]["local_positions"].append(int(pos))
        grouped[key]["local_source_indices"].append(int(lu))
        grouped[key]["local_target_indices"].append(int(lv))

    rows = []
    for key, info in grouped.items():
        row = dict(info)
        row["num_directions_in_local_graph"] = int(len(info["local_positions"]))
        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df

    df = df.sort_values(["source_idx", "target_idx"]).reset_index(drop=True)
    return df


def delete_local_undirected_key(local_edge_index, subset, edge_key):
    """
    Delete all local directed edges corresponding to one global undirected key.
    """
    edge_index_cpu = local_edge_index.detach().cpu()
    keep_pos = []

    for pos, (lu, lv) in enumerate(edge_index_cpu.t().tolist()):
        gu, gv = int(subset[int(lu)]), int(subset[int(lv)])
        key = make_edge_key(gu, gv)
        if key != edge_key:
            keep_pos.append(pos)

    if len(keep_pos) == 0:
        return empty_edge_index(local_edge_index.device)

    keep_pos = torch.tensor(keep_pos, dtype=torch.long, device=local_edge_index.device)
    return local_edge_index[:, keep_pos]


def evaluate_local_single_edge_perturbation(
    model,
    local_graph,
    subset,
    local_u,
    local_v,
    gene_names,
    score_backend,
    device
):
    """
    For each undirected edge in the local graph:
      delete that edge from local edge_index
      recompute target edge logit/prob
      importance = base - perturbed
    """
    x = local_graph.x.float().to(device)
    edge_index = local_graph.edge_index.long().to(device)

    base_logit, base_prob = score_on_edge_index(
        model=model,
        x=x,
        edge_index=edge_index,
        u=local_u,
        v=local_v,
        score_backend=score_backend
    )

    table = local_edge_table(local_graph, subset, gene_names)
    rows = []

    for _, row in table.iterrows():
        edge_key = str(row["edge_key"])
        pert_edge_index = delete_local_undirected_key(edge_index, subset, edge_key)

        try:
            new_logit, new_prob = score_on_edge_index(
                model=model,
                x=x,
                edge_index=pert_edge_index,
                u=local_u,
                v=local_v,
                score_backend=score_backend
            )
            logit_drop = base_logit - new_logit
            prob_drop = base_prob - new_prob
        except Exception as e:
            new_logit, new_prob = np.nan, np.nan
            logit_drop, prob_drop = np.nan, np.nan

        out = row.to_dict()
        out.update({
            "local_base_logit": float(base_logit),
            "local_base_prob": float(base_prob),
            "delete_one_logit": float(new_logit) if np.isfinite(new_logit) else np.nan,
            "delete_one_prob": float(new_prob) if np.isfinite(new_prob) else np.nan,
            "single_delete_logit_drop": float(logit_drop) if np.isfinite(logit_drop) else np.nan,
            "single_delete_prob_drop": float(prob_drop) if np.isfinite(prob_drop) else np.nan,
            "importance": float(max(logit_drop, 0.0)) if np.isfinite(logit_drop) else 0.0,
        })
        rows.append(out)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(
            ["importance", "single_delete_prob_drop"],
            ascending=[False, False]
        ).reset_index(drop=True)
        df["importance_rank"] = np.arange(1, len(df) + 1)

    return df, base_logit, base_prob


def random_delete_control(
    model,
    x,
    full_edge_index,
    target_u,
    target_v,
    observed_delete_logit_drop,
    delete_k,
    num_random,
    score_backend,
    seed
):
    rng = np.random.default_rng(seed)

    all_keys = unique_undirected_edge_keys(full_edge_index)
    delete_k = min(int(delete_k), len(all_keys))

    base_logit, base_prob = score_on_edge_index(
        model=model,
        x=x,
        edge_index=full_edge_index,
        u=target_u,
        v=target_v,
        score_backend=score_backend
    )

    rows = []
    if delete_k <= 0 or len(all_keys) == 0:
        return pd.DataFrame(rows), np.nan

    for rid in range(int(num_random)):
        selected = rng.choice(all_keys, size=delete_k, replace=False).tolist()
        pert_edge_index = delete_undirected_keys_from_edge_index(full_edge_index, selected)

        try:
            new_logit, new_prob = score_on_edge_index(
                model=model,
                x=x,
                edge_index=pert_edge_index,
                u=target_u,
                v=target_v,
                score_backend=score_backend
            )
            logit_drop = base_logit - new_logit
            prob_drop = base_prob - new_prob
        except Exception:
            new_logit, new_prob, logit_drop, prob_drop = np.nan, np.nan, np.nan, np.nan

        rows.append({
            "random_id": int(rid),
            "selected_edge_keys": ";".join([str(k) for k in selected]),
            "random_delete_logit": float(new_logit) if np.isfinite(new_logit) else np.nan,
            "random_delete_prob": float(new_prob) if np.isfinite(new_prob) else np.nan,
            "random_delete_logit_drop": float(logit_drop) if np.isfinite(logit_drop) else np.nan,
            "random_delete_prob_drop": float(prob_drop) if np.isfinite(prob_drop) else np.nan,
        })

    df = pd.DataFrame(rows)
    if len(df) == 0 or "random_delete_logit_drop" not in df.columns:
        return df, np.nan

    valid = df["random_delete_logit_drop"].dropna()
    if len(valid) == 0 or not np.isfinite(observed_delete_logit_drop):
        p = np.nan
    else:
        p = float((valid >= observed_delete_logit_drop).mean())

    return df, p


def compute_full_graph_fidelity(
    model,
    full_graph,
    target_u,
    target_v,
    selected_edge_keys,
    score_backend,
    num_random,
    seed
):
    x = full_graph.x.float()
    full_edge_index = full_graph.edge_index.long()
    device = x.device

    selected_edge_keys = [str(k) for k in selected_edge_keys]
    selected_edge_keys = list(dict.fromkeys(selected_edge_keys))

    base_logit, base_prob = score_on_edge_index(
        model=model,
        x=x,
        edge_index=full_edge_index,
        u=target_u,
        v=target_v,
        score_backend=score_backend
    )

    delete_edge_index = delete_undirected_keys_from_edge_index(full_edge_index, selected_edge_keys)
    delete_logit, delete_prob = score_on_edge_index(
        model=model,
        x=x,
        edge_index=delete_edge_index,
        u=target_u,
        v=target_v,
        score_backend=score_backend
    )

    keep_edge_index = keep_only_undirected_keys_in_edge_index(full_edge_index, selected_edge_keys)
    keep_logit, keep_prob = score_on_edge_index(
        model=model,
        x=x,
        edge_index=keep_edge_index,
        u=target_u,
        v=target_v,
        score_backend=score_backend
    )

    no_edge_index = empty_edge_index(device)
    empty_logit, empty_prob = score_on_edge_index(
        model=model,
        x=x,
        edge_index=no_edge_index,
        u=target_u,
        v=target_v,
        score_backend=score_backend
    )

    observed_drop = base_logit - delete_logit

    random_df, random_p = random_delete_control(
        model=model,
        x=x,
        full_edge_index=full_edge_index,
        target_u=target_u,
        target_v=target_v,
        observed_delete_logit_drop=observed_drop,
        delete_k=len(selected_edge_keys),
        num_random=num_random,
        score_backend=score_backend,
        seed=seed
    )

    out = {
        "full_base_logit": float(base_logit),
        "full_base_prob": float(base_prob),

        "full_delete_topk_logit": float(delete_logit),
        "full_delete_topk_prob": float(delete_prob),
        "full_delete_logit_drop": float(base_logit - delete_logit),
        "full_delete_prob_drop": float(base_prob - delete_prob),

        "full_keep_topk_logit": float(keep_logit),
        "full_keep_topk_prob": float(keep_prob),
        "full_keep_logit_ratio": float(keep_logit / (base_logit + 1e-12)) if abs(base_logit) > 1e-12 else np.nan,
        "full_keep_prob_ratio": float(keep_prob / (base_prob + 1e-12)),

        "full_empty_logit": float(empty_logit),
        "full_empty_prob": float(empty_prob),
        "full_empty_logit_drop": float(base_logit - empty_logit),
        "full_empty_prob_drop": float(base_prob - empty_prob),
        "full_empty_prob_ratio": float(empty_prob / (base_prob + 1e-12)),

        "random_delete_logit_drop_empirical_p": float(random_p) if np.isfinite(random_p) else np.nan,
        "num_selected_undirected_edges": int(len(selected_edge_keys)),
        "selected_edge_keys": ";".join(selected_edge_keys),
    }

    return out, random_df


def aggregate_gene_importance(edge_df, gene_names):
    score = {}
    for _, row in edge_df.iterrows():
        imp = float(row.get("importance", 0.0))
        u = int(row["source_idx"])
        v = int(row["target_idx"])
        score[u] = score.get(u, 0.0) + imp
        score[v] = score.get(v, 0.0) + imp

    rows = []
    for idx, val in score.items():
        rows.append({
            "gene_idx": int(idx),
            "gene": str(gene_names[idx]) if idx < len(gene_names) else f"gene_{idx}",
            "importance": float(val),
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        df["importance_rank"] = np.arange(1, len(df) + 1)
    return df


def count_undirected_key_in_edge_index(edge_index, edge_key):
    """
    Count how many directed columns in edge_index correspond to an undirected key.
    This is used to verify whether the target edge exists in the original message graph.
    """
    edge_index_cpu = edge_index.detach().cpu()
    cnt = 0
    for u, v in edge_index_cpu.t().tolist():
        if make_edge_key(u, v) == str(edge_key):
            cnt += 1
    return int(cnt)


def make_graph_without_target_edge(graph, target_u, target_v):
    """
    Return a new Data object where the target undirected edge target_u--target_v
    has been removed from edge_index.

    This is the key difference from the previous target-included script.
    """
    if Data is None:
        raise ImportError("torch_geometric.data.Data is required.")

    target_key = make_edge_key(target_u, target_v)
    old_edge_index = graph.edge_index.long()
    new_edge_index = delete_undirected_keys_from_edge_index(old_edge_index, [target_key])

    new_graph = Data(
        x=graph.x,
        edge_index=new_edge_index
    )
    return new_graph, target_key


def determine_status(summary):
    """
    Target-excluded status.

    The base graph for scoring has already removed the target edge itself.
    Therefore, strong support means the remaining neighborhood structure, not the
    target edge itself, supports the target-edge prediction.
    """
    base_prob = float(summary.get("full_base_prob", 0.0))
    delete_logit_drop = float(summary.get("full_delete_logit_drop", 0.0))
    delete_prob_drop = float(summary.get("full_delete_prob_drop", 0.0))
    empty_logit_drop = float(summary.get("full_empty_logit_drop", 0.0))
    empty_prob_ratio = float(summary.get("full_empty_prob_ratio", 1.0))
    max_single_drop = float(summary.get("max_single_delete_logit_drop", 0.0))
    random_p = summary.get("random_delete_logit_drop_empirical_p", np.nan)

    target_edge_logit_dependency = float(summary.get("target_edge_logit_dependency", 0.0))
    target_included_prob = float(summary.get("target_included_base_prob", 0.0))
    target_excluded_prob = float(summary.get("full_base_prob", 0.0))

    num_selected = int(summary.get("num_selected_undirected_edges", 0))
    num_local = int(summary.get("num_local_undirected_edges", 0))

    if not np.isfinite(base_prob):
        return "INVALID_TARGET_EXCLUDED_SCORE"

    # If the model only scores the edge when the target edge itself is present,
    # then this is not neighborhood support.
    if base_prob < 0.50:
        if target_included_prob >= 0.50 and target_edge_logit_dependency >= 1.00:
            return "TARGET_EDGE_DEPENDENT_LOW_NEIGHBORHOOD_SCORE"
        return "LOW_TARGET_EXCLUDED_MODEL_SCORE"

    if num_local == 0 or num_selected == 0:
        return "INSUFFICIENT_NEIGHBORHOOD_STRUCTURE"

    # If target-edge removal causes an extremely large drop, flag it even if the
    # remaining neighborhood can still score the edge.
    target_dependency_flag = (
        target_edge_logit_dependency >= 2.00
        and target_included_prob - target_excluded_prob >= 0.20
    )

    if (
        abs(delete_logit_drop) < 1e-6
        and abs(empty_logit_drop) < 1e-6
        and abs(max_single_drop) < 1e-6
    ):
        if target_dependency_flag:
            return "TARGET_EDGE_DEPENDENT_STRUCTURE_INSENSITIVE_AFTER_EXCLUSION"
        return "MODEL_STRUCTURE_INSENSITIVE_DIAGNOSTIC"

    # Feature/embedding dominated after target exclusion: neighborhood perturbation
    # has little effect, and empty-edge graph keeps almost the same probability.
    if (
        abs(delete_logit_drop) < 0.25
        and abs(empty_logit_drop) < 0.25
        and empty_prob_ratio >= 0.95
    ):
        if target_dependency_flag:
            return "TARGET_EDGE_DEPENDENT_FEATURE_OR_EMBEDDING_DOMINATED"
        return "GESUBNET_FEATURE_OR_EMBEDDING_DOMINATED"

    # Strong neighborhood support: deleting selected non-target neighborhood edges
    # causes a large target-edge score drop beyond random deletion.
    if (
        delete_logit_drop >= 1.00
        and (delete_prob_drop >= 0.02 or base_prob > 0.98)
        and (not np.isfinite(random_p) or random_p <= 0.05)
    ):
        if target_dependency_flag:
            return "GESUBNET_STRONGLY_NEIGHBORHOOD_SUPPORTED_WITH_TARGET_DEPENDENCY"
        return "GESUBNET_STRONGLY_NEIGHBORHOOD_SUPPORTED"

    if (
        (delete_logit_drop >= 0.50 or delete_prob_drop >= 0.02)
        and (not np.isfinite(random_p) or random_p <= 0.10)
    ):
        if target_dependency_flag:
            return "GESUBNET_NEIGHBORHOOD_SUPPORTED_WITH_TARGET_DEPENDENCY"
        return "GESUBNET_NEIGHBORHOOD_SUPPORTED"

    if max_single_drop >= 0.50:
        if target_dependency_flag:
            return "LOCAL_SINGLE_EDGE_SENSITIVE_WITH_TARGET_DEPENDENCY"
        return "LOCAL_SINGLE_EDGE_SENSITIVE_BUT_GLOBAL_UNSUPPORTED"

    if delete_logit_drop < 0.10 and empty_logit_drop < 0.10:
        if target_dependency_flag:
            return "WEAK_NEIGHBORHOOD_EFFECT_WITH_TARGET_DEPENDENCY"
        return "GESUBNET_WEAK_NEIGHBORHOOD_EFFECT"

    if target_dependency_flag:
        return "GESUBNET_MODERATE_NEIGHBORHOOD_EFFECT_WITH_TARGET_DEPENDENCY"

    return "GESUBNET_MODERATE_NEIGHBORHOOD_EFFECT"


# Candidate handling

def load_candidates(candidate_edges_dir, subtype, top_k_candidates, target_top_n):
    p = (
        Path(candidate_edges_dir)
        / "gesubnet"
        / f"subtype_{subtype}_candidate_edges_top{top_k_candidates}.csv"
    )
    if not p.exists():
        raise FileNotFoundError(f"Missing candidate file: {p}")

    df = pd.read_csv(p)
    if target_top_n is not None and int(target_top_n) > 0:
        df = df.head(int(target_top_n)).copy()
    return df, p


def resolve_candidate_edge(row, gene_names):
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    if "source_idx" in row and "target_idx" in row:
        try:
            u = int(row["source_idx"])
            v = int(row["target_idx"])
            source_gene = str(gene_names[u]) if u < len(gene_names) else str(row.get("source_gene", f"gene_{u}"))
            target_gene = str(gene_names[v]) if v < len(gene_names) else str(row.get("target_gene", f"gene_{v}"))
            return u, v, source_gene, target_gene
        except Exception:
            pass

    source_gene = str(row["source_gene"])
    target_gene = str(row["target_gene"])

    if source_gene not in gene_to_idx:
        raise KeyError(f"source_gene not found in gene_names: {source_gene}")
    if target_gene not in gene_to_idx:
        raise KeyError(f"target_gene not found in gene_names: {target_gene}")

    u = gene_to_idx[source_gene]
    v = gene_to_idx[target_gene]
    return int(u), int(v), source_gene, target_gene


def edge_output_dir_name(rank, source_gene, target_gene):
    return f"edge_{int(rank):03d}_{safe_gene_name(source_gene)}__{safe_gene_name(target_gene)}"


# Explain one edge

def explain_one_edge(
    model,
    graph,
    gene_names,
    candidate_row,
    subtype,
    out_dir,
    num_hops,
    fidelity_top_k,
    score_backend,
    num_random,
    seed,
):
    u, v, source_gene, target_gene = resolve_candidate_edge(candidate_row, gene_names)

    rank = int(candidate_row.get("rank", candidate_row.get("target_rank", 0)))
    if rank <= 0:
        rank = int(candidate_row.name) + 1 if hasattr(candidate_row, "name") else 1

    candidate_score = candidate_row.get("candidate_score", np.nan)

    edge_dir = Path(out_dir) / edge_output_dir_name(rank, source_gene, target_gene)
    ensure_dir(edge_dir)

    target_edge_key = make_edge_key(u, v)
    target_edge_count_in_original_graph = count_undirected_key_in_edge_index(
        graph.edge_index,
        target_edge_key
    )

    # 1) Score with target edge included.
    # This is only diagnostic: it estimates direct target-edge dependency.
    target_included_logit, target_included_prob = score_on_edge_index(
        model=model,
        x=graph.x,
        edge_index=graph.edge_index,
        u=u,
        v=v,
        score_backend=score_backend
    )

    # 2) Remove target edge from message graph before explanation.
    # All following base/fidelity/explanation operations use target_excluded_graph.
    target_excluded_graph, removed_target_key = make_graph_without_target_edge(
        graph=graph,
        target_u=u,
        target_v=v
    )

    target_excluded_edge_count = count_undirected_key_in_edge_index(
        target_excluded_graph.edge_index,
        target_edge_key
    )

    # Target-excluded full-graph base.
    full_base_logit, full_base_prob = score_on_edge_index(
        model=model,
        x=target_excluded_graph.x,
        edge_index=target_excluded_graph.edge_index,
        u=u,
        v=v,
        score_backend=score_backend
    )

    target_edge_logit_dependency = target_included_logit - full_base_logit
    target_edge_prob_dependency = target_included_prob - full_base_prob

    # 3) Local graph is also built from target-excluded graph.
    local_graph_cpu, subset, local_u, local_v, global_to_local = build_local_subgraph(
        full_graph=target_excluded_graph,
        target_u=u,
        target_v=v,
        num_hops=num_hops
    )

    # Save local graph object for audit.
    torch.save(
        {
            "local_graph": local_graph_cpu,
            "subset_global_node_ids": subset,
            "local_target_edge_index": torch.tensor([[local_u], [local_v]], dtype=torch.long),
            "global_to_local": global_to_local,
            "target_edge_key": target_edge_key,
            "target_edge_removed_before_explanation": True,
        },
        edge_dir / "target_excluded_local_subgraph.pt"
    )

    local_edge_df, local_base_logit, local_base_prob = evaluate_local_single_edge_perturbation(
        model=model,
        local_graph=local_graph_cpu,
        subset=subset,
        local_u=local_u,
        local_v=local_v,
        gene_names=gene_names,
        score_backend=score_backend,
        device=target_excluded_graph.x.device
    )

    # Target edge should not appear after exclusion. Still filter defensively.
    if len(local_edge_df) > 0:
        local_edge_df["is_target_edge_undirected"] = (
            local_edge_df["edge_key"].astype(str) == str(target_edge_key)
        ).astype(int)
        local_edge_df = local_edge_df[local_edge_df["is_target_edge_undirected"] == 0].copy()
        local_edge_df = local_edge_df.sort_values(
            ["importance", "single_delete_prob_drop"],
            ascending=[False, False]
        ).reset_index(drop=True)
        local_edge_df["importance_rank"] = np.arange(1, len(local_edge_df) + 1)

    # Select top-k non-target neighborhood edges by positive logit drop.
    if len(local_edge_df) > 0:
        selected_df = local_edge_df.head(int(fidelity_top_k)).copy()
        selected_edge_keys = selected_df["edge_key"].astype(str).tolist()
    else:
        selected_df = local_edge_df.copy()
        selected_edge_keys = []

    # Full-graph validation on the target-excluded full graph.
    fidelity, random_df = compute_full_graph_fidelity(
        model=model,
        full_graph=target_excluded_graph,
        target_u=u,
        target_v=v,
        selected_edge_keys=selected_edge_keys,
        score_backend=score_backend,
        num_random=num_random,
        seed=seed + int(rank) * 997 + int(subtype) * 10007
    )

    explanation_edges = local_edge_df.copy()
    if len(explanation_edges) > 0:
        explanation_edges["selected_topk_for_fidelity"] = (
            explanation_edges["edge_key"].astype(str).isin(set(selected_edge_keys))
        ).astype(int)

    explanation_genes = aggregate_gene_importance(explanation_edges, gene_names)

    explanation_edges.to_csv(edge_dir / "target_excluded_explanation_edges.csv", index=False)
    selected_df.to_csv(edge_dir / "target_excluded_selected_explanation_edges.csv", index=False)
    explanation_genes.to_csv(edge_dir / "target_excluded_explanation_genes.csv", index=False)
    random_df.to_csv(edge_dir / "target_excluded_random_delete_control.csv", index=False)

    # Also save old-compatible names for easier manual inspection.
    explanation_edges.to_csv(edge_dir / "explanation_edges.csv", index=False)
    selected_df.to_csv(edge_dir / "selected_explanation_edges.csv", index=False)
    explanation_genes.to_csv(edge_dir / "explanation_genes.csv", index=False)

    max_single_logit_drop = float(explanation_edges["single_delete_logit_drop"].max()) if len(explanation_edges) > 0 else 0.0
    max_single_prob_drop = float(explanation_edges["single_delete_prob_drop"].max()) if len(explanation_edges) > 0 else 0.0

    top_edge_key = ""
    top_edge_gene = ""
    top_edge_drop = np.nan
    if len(explanation_edges) > 0:
        r0 = explanation_edges.iloc[0]
        top_edge_key = str(r0["edge_key"])
        top_edge_gene = f"{r0['source_gene']}--{r0['target_gene']}"
        top_edge_drop = float(r0["single_delete_logit_drop"])

    summary = {
        "method": "gesubnet",
        "subtype": int(subtype),
        "target_rank": int(rank),
        "source_idx": int(u),
        "target_idx": int(v),
        "source_gene": source_gene,
        "target_gene": target_gene,
        "target_edge_key": target_edge_key,
        "candidate_score": float(candidate_score) if pd.notna(candidate_score) else np.nan,

        "graph_source": "target_excluded_edge_index_structural_perturbation",
        "target_edge_removed_before_explanation": True,
        "target_edge_count_in_original_graph": int(target_edge_count_in_original_graph),
        "target_edge_count_after_exclusion": int(target_excluded_edge_count),

        "num_hops": int(num_hops),
        "score_backend": str(score_backend),

        "num_original_full_nodes": int(graph.x.shape[0]),
        "num_original_full_directed_edges": int(graph.edge_index.shape[1]),
        "num_original_full_undirected_edges": int(len(unique_undirected_edge_keys(graph.edge_index))),

        "num_full_nodes": int(target_excluded_graph.x.shape[0]),
        "num_full_directed_edges": int(target_excluded_graph.edge_index.shape[1]),
        "num_full_undirected_edges": int(len(unique_undirected_edge_keys(target_excluded_graph.edge_index))),

        "num_local_nodes": int(local_graph_cpu.x.shape[0]),
        "num_local_directed_edges": int(local_graph_cpu.edge_index.shape[1]),
        "num_local_undirected_edges": int(len(unique_undirected_edge_keys(local_graph_cpu.edge_index))),

        # Target-edge dependency diagnostics:
        "target_included_base_logit": float(target_included_logit),
        "target_included_base_prob": float(target_included_prob),
        "target_excluded_base_logit": float(full_base_logit),
        "target_excluded_base_prob": float(full_base_prob),
        "target_edge_logit_dependency": float(target_edge_logit_dependency),
        "target_edge_prob_dependency": float(target_edge_prob_dependency),

        # Target-excluded base:
        "full_base_logit": float(full_base_logit),
        "full_base_prob": float(full_base_prob),
        "local_base_logit": float(local_base_logit),
        "local_base_prob": float(local_base_prob),
        "full_minus_local_logit": float(full_base_logit - local_base_logit),
        "full_minus_local_prob": float(full_base_prob - local_base_prob),

        "max_single_delete_logit_drop": float(max_single_logit_drop),
        "max_single_delete_prob_drop": float(max_single_prob_drop),

        "top_explanation_edge_key": top_edge_key,
        "top_explanation_edge_gene": top_edge_gene,
        "top_explanation_edge_single_logit_drop": float(top_edge_drop) if np.isfinite(top_edge_drop) else np.nan,

        **fidelity,

        "fidelity_top_k": int(fidelity_top_k),
        "num_random": int(num_random),
        "edge_output_dir": str(edge_dir),
    }

    summary["gesubnet_native_status"] = determine_status(summary)

    save_json(summary, edge_dir / "target_excluded_native_gesubnet_structural_summary.json")
    # Old-compatible name:
    save_json(summary, edge_dir / "native_gesubnet_structural_summary.json")

    return summary



def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--project_root", type=str, required=True,
                        help="Root directory that contains the model/ folder.")
    parser.add_argument("--asset_dir", type=str, required=True,
                        help="GeSuBNet explanation asset dir, e.g. /data/WJR/gesubnet_agent/explain_assets/BRCA/GCN")
    parser.add_argument("--candidate_edges_dir", type=str, required=True,
                        help="Directory containing candidate_edges/gesubnet/subtype_x_candidate_edges_top30.csv")
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument("--top_k_candidates", type=int, default=30)
    parser.add_argument("--target_top_n", type=int, default=30)

    parser.add_argument("--graph_file_name", type=str, default="rs_graph.pt",
                        choices=["rs_graph.pt", "generated_graph.pt"],
                        help="Use rs_graph.pt for native generation explanation. generated_graph.pt is graph-context explanation.")
    parser.add_argument("--prefer_step", type=str, default="step3",
                        choices=["step2", "step3"],
                        help="Usually step3, because generated network is decoded after Infer-M.")
    parser.add_argument("--score_backend", type=str, default="dot",
                        choices=["dot", "decoder"],
                        help="dot is consistent with fallback edge scoring in the original GeSuBNet asset generation code.")

    parser.add_argument("--num_hops", type=int, default=2)
    parser.add_argument("--fidelity_top_k", type=int, default=10)
    parser.add_argument("--num_random", type=int, default=200)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")

    return parser.parse_args()


def discover_subtypes(asset_dir):
    subtypes = []
    for name in os.listdir(asset_dir):
        if name.startswith("subtype_"):
            s = name.replace("subtype_", "")
            if s.isdigit():
                subtypes.append(int(s))
    return sorted(subtypes)


def main():
    args = parse_args()
    set_all_seeds(args.seed)

    device = choose_device(args.device)

    if Data is None:
        raise ImportError("torch_geometric is required for this script.")

    if args.subtype == "all":
        subtypes = discover_subtypes(args.asset_dir)
    else:
        subtypes = [int(args.subtype)]

    print("=" * 80)
    print("Step 3: GeSuBNet Native Target-Excluded Structural Perturbation Explainer")
    print("This version directly changes edge_index and removes the target edge before explanation.")
    print("Project root:", args.project_root)
    print("Asset dir:", args.asset_dir)
    print("Candidate dir:", args.candidate_edges_dir)
    print("Out dir:", args.out_dir)
    print("Subtypes:", subtypes)
    print("Graph file:", args.graph_file_name)
    print("Prefer step:", args.prefer_step)
    print("Score backend:", args.score_backend)
    print("Num hops:", args.num_hops)
    print("Fidelity top-k:", args.fidelity_top_k)
    print("Random controls:", args.num_random)
    print("Device:", device)
    print("=" * 80)

    gene_names = load_gene_names(args.asset_dir)

    all_rows = []

    for subtype in subtypes:
        print("\n" + "=" * 80)
        print(f"[Subtype {subtype}]")
        print("=" * 80)

        try:
            model, model_config = load_subtype_model_from_assets(
                asset_dir=args.asset_dir,
                subtype=subtype,
                project_root=args.project_root,
                device=device,
                prefer_step=args.prefer_step
            )

            graph = load_graph_from_assets(
                asset_dir=args.asset_dir,
                subtype=subtype,
                graph_file_name=args.graph_file_name,
                device=device
            )

            candidates, candidate_path = load_candidates(
                candidate_edges_dir=args.candidate_edges_dir,
                subtype=subtype,
                top_k_candidates=args.top_k_candidates,
                target_top_n=args.target_top_n
            )

            print("Model config:", model_config)
            print("Graph:", graph)
            print("Candidate:", candidate_path)
            print("Num candidates:", len(candidates))

            subtype_out_dir = Path(args.out_dir) / "gesubnet" / f"subtype_{subtype}"
            ensure_dir(subtype_out_dir)

            subtype_rows = []

            for i, row in candidates.iterrows():
                row = row.copy()
                row.name = i

                try:
                    summary = explain_one_edge(
                        model=model,
                        graph=graph,
                        gene_names=gene_names,
                        candidate_row=row,
                        subtype=subtype,
                        out_dir=subtype_out_dir,
                        num_hops=args.num_hops,
                        fidelity_top_k=args.fidelity_top_k,
                        score_backend=args.score_backend,
                        num_random=args.num_random,
                        seed=args.seed,
                    )

                    subtype_rows.append(summary)
                    all_rows.append(summary)

                    print(
                        f"[OK] subtype={subtype} rank={summary['target_rank']:03d} "
                        f"{summary['source_gene']}--{summary['target_gene']} "
                        f"inclP={summary['target_included_base_prob']:.4f} "
                        f"exclP={summary['full_base_prob']:.4f} exclL={summary['full_base_logit']:.3f} "
                        f"targetDepL={summary['target_edge_logit_dependency']:.3f} "
                        f"delDropL={summary['full_delete_logit_drop']:.3f} "
                        f"delDropP={summary['full_delete_prob_drop']:.4f} "
                        f"emptyDropL={summary['full_empty_logit_drop']:.3f} "
                        f"emptyRatioP={summary['full_empty_prob_ratio']:.3f} "
                        f"max1DropL={summary['max_single_delete_logit_drop']:.3f} "
                        f"randP={summary['random_delete_logit_drop_empirical_p'] if pd.notna(summary['random_delete_logit_drop_empirical_p']) else np.nan:.3f} "
                        f"status={summary['gesubnet_native_status']}"
                    )

                except Exception as e:
                    fail = {
                        "method": "gesubnet",
                        "subtype": int(subtype),
                        "target_rank": int(row.get("rank", i + 1)),
                        "source_gene": str(row.get("source_gene", "")),
                        "target_gene": str(row.get("target_gene", "")),
                        "error": repr(e),
                    }
                    subtype_rows.append(fail)
                    all_rows.append(fail)
                    print(f"[FAIL] subtype={subtype} rank={fail['target_rank']} "
                          f"{fail['source_gene']}--{fail['target_gene']}: {repr(e)}")
                    traceback.print_exc()

            subtype_df = pd.DataFrame(subtype_rows)
            subtype_df.to_csv(subtype_out_dir / "target_excluded_native_gesubnet_structural_summary.csv", index=False)

        except Exception as e:
            print(f"[Subtype FAIL] subtype={subtype}: {repr(e)}")
            traceback.print_exc()

    summary_dir = Path(args.out_dir) / "summary"
    ensure_dir(summary_dir)

    if len(all_rows) > 0:
        all_df = pd.DataFrame(all_rows)
        all_path = summary_dir / "target_excluded_all_native_gesubnet_structural_explanations.csv"
        all_df.to_csv(all_path, index=False)

        if "gesubnet_native_status" in all_df.columns:
            status_df = (
                all_df.groupby(["method", "subtype", "gesubnet_native_status"])
                .size()
                .reset_index(name="count")
            )
            status_df.to_csv(summary_dir / "target_excluded_native_gesubnet_structural_status_summary.csv", index=False)

        metric_cols = [
            "full_base_prob",
            "full_base_logit",
            "full_delete_logit_drop",
            "full_delete_prob_drop",
            "full_empty_logit_drop",
            "full_empty_prob_ratio",
            "max_single_delete_logit_drop",
            "random_delete_logit_drop_empirical_p",
            "num_local_nodes",
            "num_local_undirected_edges",
        ]
        metric_cols = [c for c in metric_cols if c in all_df.columns]

        if len(metric_cols) > 0:
            metric_summary = (
                all_df.groupby(["method", "subtype"])[metric_cols]
                .agg(["mean", "std", "median", "min", "max"])
            )
            metric_summary.to_csv(summary_dir / "target_excluded_native_gesubnet_structural_metric_summary.csv")

        print("\n[Saved] all summary:", all_path)
        print("[Saved] status summary:", summary_dir / "target_excluded_native_gesubnet_structural_status_summary.csv")
        print("[Saved] metric summary:", summary_dir / "target_excluded_native_gesubnet_structural_metric_summary.csv")

    run_config = {
        "project_root": args.project_root,
        "asset_dir": args.asset_dir,
        "candidate_edges_dir": args.candidate_edges_dir,
        "out_dir": args.out_dir,
        "subtypes": subtypes,
        "graph_file_name": args.graph_file_name,
        "prefer_step": args.prefer_step,
        "score_backend": args.score_backend,
        "num_hops": args.num_hops,
        "fidelity_top_k": args.fidelity_top_k,
        "num_random": args.num_random,
        "seed": args.seed,
        "version": "target_excluded_native_gesubnet_structural_perturbation_v1",
        "important_note": (
            "This script directly changes edge_index and removes the target edge itself "
            "before scoring/explaining. It is intended to test whether the remaining "
            "neighborhood structure supports the target-edge prediction, avoiding "
            "direct target-edge leakage."
        )
    }
    save_json(run_config, summary_dir / "target_excluded_native_gesubnet_structural_run_config.json")

    print("\n" + "=" * 80)
    print("[Done] Step 3 structural perturbation finished.")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
python /data/WJR/gesubnet_agent/1_native_gen_network_explainer/03_native_gesubnet_target_excluded_structural_perturb_explainer.py \
  --asset_dir /data/WJR/gesubnet_agent/explain_assets/GNW_GESUB/GCN \
  --candidate_edges_dir /data/WJR/gene_network_audit/GNW_GESUB/candidate_edges \
  --out_dir /data/WJR/native_gene_network_explainer/synthetic/GNW_GESUB/step8D_gesubnet_native_structural_explainer \
  --subtype all \
  --target_top_n 100 \
  --top_k 3 \
  --num_random 100 \
  --seed 42 \
  --device cuda
"""