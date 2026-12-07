"""Contract tests for relocated launchers and frozen-path handling."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eaaf_release_paths import project_root, relocate_manifest_paths, resolve_release_path

ARCHIVED_ROOT = "/data/WJR/gesubnet_agent/1_audit_framework_v2"


def load_script(name: str, module_name: str):
    source = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class PortabilityTests(unittest.TestCase):
    def test_roots_and_manifest_bytes(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "checkout"
            root.mkdir()
            manifest = root / "archive.json"
            payload = {"input": [f"{ARCHIVED_ROOT}/data/input.csv"], "note": "keep /data/WJR/ prose"}
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            checksum = hashlib.sha256(manifest.read_bytes()).hexdigest()
            with mock.patch.dict(os.environ, {"EAAF_PROJECT_ROOT": str(root), "EAAF_ASSET_ROOT": work}):
                self.assertEqual(root, project_root())
                self.assertEqual(root / "data/input.csv", resolve_release_path(payload["input"][0]))
                self.assertEqual(Path(work) / "external/GRNformer", resolve_release_path(
                    "/data/WJR/gesubnet_agent/external/GRNformer"
                ))
                self.assertEqual(root / "data/new.csv", resolve_release_path("data/new.csv"))
                self.assertEqual(root / "scripts/multicancer_audit.py", resolve_release_path(
                    f"{ARCHIVED_ROOT}/scripts/127B_run_generic_multicancer_native_pipeline_v1_17_3.py"
                ))
                self.assertEqual(
                    "/data/WJR/unrelated.txt", str(resolve_release_path("/data/WJR/unrelated.txt"))
                )
                rebased = relocate_manifest_paths(json.loads(manifest.read_text(encoding="utf-8")))
                self.assertEqual(str(root / "data/input.csv"), rebased["input"][0])
                self.assertEqual(payload["note"], rebased["note"])
                self.assertEqual(checksum, hashlib.sha256(manifest.read_bytes()).hexdigest())
                with self.assertRaises(ValueError):
                    resolve_release_path(ARCHIVED_ROOT + "/../unrelated")

    def test_step127b_reads_relocated_contract_paths(self):
        orchestrator = load_script(
            "multicancer_audit.py", "release_test_step127b"
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            contract = root / "data"
            contract.mkdir()
            (contract / "expression.csv").write_text("sample_id,TP53\nS1,1.0\n", encoding="utf-8")
            (contract / "labels.csv").write_text("sample_id,subtype\nS1,0\n", encoding="utf-8")
            (contract / "genes.txt").write_text("TP53\n", encoding="utf-8")
            (contract / "run_manifest.json").write_text(json.dumps({
                "status": orchestrator.EXPECTED_STEP126F_STATUS,
            }), encoding="utf-8")
            pd.DataFrame([{
                "dataset": "GBM", "expression_path": f"{ARCHIVED_ROOT}/data/expression.csv",
                "labels_path": "data/labels.csv", "gene_universe_path": f"{ARCHIVED_ROOT}/data/genes.txt",
            }]).to_csv(contract / "analysis_universe_registry.csv", index=False)
            resolved = orchestrator.load_dataset_contract(contract, "GBM", root=root)
            self.assertEqual(root / "data/expression.csv", resolved["expression"])
            self.assertEqual(["TP53"], resolved["gene_list"])

    def test_111f_passes_validation_output_below_selected_root(self):
        wrapper = load_script("expanded4_fei_rewrite_batch.py", "release_test_111f")
        with tempfile.TemporaryDirectory() as work, mock.patch.object(wrapper, "run") as run:
            selected = Path(work) / "fei"
            wrapper.cmd_validate_plan(SimpleNamespace(fei_root=selected))
            command = run.call_args.args[0]
            output = Path(command[command.index("--out-dir") + 1])
            self.assertEqual(
                selected / "_framework_validity_qc/10_expanded4_frozen_plan_revalidation_v1", output
            )

    def test_111a_default_output_uses_explicit_input_root(self):
        validator = load_script("validate_frozen_expanded4_fei_plan.py", "release_test_111a")
        with tempfile.TemporaryDirectory() as work:
            selected = Path(work) / "fei"
            with mock.patch.object(sys, "argv", ["111A", "--fei-root", str(selected)]):
                # An empty plan fails scientific validation but its report still belongs to the chosen root.
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "Frozen plan revalidation failed"):
                    validator.main()
            report = selected / "_framework_validity_qc/10_expanded4_frozen_plan_revalidation_v1/validation.json"
            self.assertEqual("FAIL", json.loads(report.read_text(encoding="utf-8"))["status"])

    def test_113_and_multiseed_core_share_release_root(self):
        with tempfile.TemporaryDirectory() as work, mock.patch.dict(os.environ, {"EAAF_PROJECT_ROOT": work}):
            parent = load_script("dream4_multiseed.py", "release_test_113")
            child = parent.load_core()
            self.assertEqual(Path(work), parent.ROOT)
            self.assertEqual(Path(work), child.ROOT)
            self.assertTrue(parent.FROZEN_POLICY.is_relative_to(Path(work)))
            self.assertEqual(parent.EXPECTED_POLICY_SHA, child.EXPECTED_POLICY_SHA)


if __name__ == "__main__":
    unittest.main()
