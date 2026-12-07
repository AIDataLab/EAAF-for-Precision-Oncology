from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def summarize_python_source(path: Path) -> dict[str, Any]:
    record = {
        "path": str(path.resolve()),
        "parse_ok": False,
        "classes": [],
        "functions": [],
        "imports": [],
        "error": "",
    }
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
        record["parse_ok"] = True
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                record["classes"].append({
                    "name": node.name,
                    "bases": [
                        ast.unparse(base) if hasattr(ast, "unparse") else ""
                        for base in node.bases
                    ],
                    "methods": [
                        child.name
                        for child in node.body
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ],
                })
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                record["functions"].append(node.name)
            elif isinstance(node, ast.Import):
                record["imports"].extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                record["imports"].append(node.module or "")
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def _tensor_summary(value: Any):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return {
                "type": "torch.Tensor",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
    except Exception:
        pass
    if isinstance(value, np.ndarray):
        return {
            "type": "numpy.ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    return None


def summarize_object(value: Any, depth: int = 0, max_depth: int = 3, max_items: int = 80):
    tensor = _tensor_summary(value)
    if tensor is not None:
        return tensor
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    type_name = f"{type(value).__module__}.{type(value).__name__}"
    if depth >= max_depth:
        return {"type": type_name, "summary": "max_depth_reached"}

    if isinstance(value, dict):
        items = list(value.items())
        return {
            "type": type_name,
            "length": len(items),
            "items": {
                str(key): summarize_object(item, depth + 1, max_depth, max_items)
                for key, item in items[:max_items]
            },
            "truncated": len(items) > max_items,
        }

    if isinstance(value, (list, tuple)):
        return {
            "type": type_name,
            "length": len(value),
            "items": [
                summarize_object(item, depth + 1, max_depth, max_items)
                for item in list(value)[:max_items]
            ],
            "truncated": len(value) > max_items,
        }

    attributes = {}
    for name in (
        "x", "edge_index", "edge_attr", "y", "batch", "num_nodes",
        "train_mask", "val_mask", "test_mask", "gene_names", "subtype"
    ):
        if hasattr(value, name):
            try:
                attr = getattr(value, name)
                if not callable(attr):
                    attributes[name] = summarize_object(
                        attr, depth + 1, max_depth, max_items
                    )
            except Exception as exc:
                attributes[name] = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "type": type_name,
        "repr": repr(value)[:500],
        "attributes": attributes,
    }


def inspect_torch_asset(path: Path, allow_pickle_torch_load: bool):
    record = {
        "path": str(path.resolve()),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
        "load_mode": "",
        "load_ok": False,
        "error": "",
        "object": None,
    }
    if not path.exists():
        record["error"] = "FileNotFound"
        return record
    try:
        import torch
    except Exception as exc:
        record["error"] = f"TorchImportError: {exc}"
        return record

    try:
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
            record["load_mode"] = "weights_only=True"
        except TypeError:
            value = torch.load(path, map_location="cpu")
            record["load_mode"] = "legacy torch.load"
        except Exception as safe_exc:
            if not allow_pickle_torch_load:
                record["error"] = (
                    f"SafeLoadFailed: {type(safe_exc).__name__}: {safe_exc}"
                )
                return record
            value = torch.load(path, map_location="cpu", weights_only=False)
            record["load_mode"] = "weights_only=False (explicit)"
        record["load_ok"] = True
        record["object"] = summarize_object(value)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def inspect_tabular_asset(path: Path):
    record = {
        "path": str(path.resolve()),
        "exists": path.exists(),
        "shape": None,
        "columns": [],
        "head": [],
        "error": "",
    }
    if not path.exists():
        record["error"] = "FileNotFound"
        return record
    try:
        sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
        table = pd.read_csv(path, sep=sep, low_memory=False)
        record["shape"] = list(table.shape)
        record["columns"] = [str(c) for c in table.columns]
        record["head"] = table.head(3).where(pd.notna(table), None).to_dict("records")
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record
