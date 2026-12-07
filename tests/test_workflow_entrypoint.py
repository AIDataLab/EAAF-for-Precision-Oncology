"""Regression coverage for the release entry point and smoke fixtures."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from run_eaaf import ROOT, SEED, include_smoke_asset, smoke_profiles


class WorkflowEntryPointTest(unittest.TestCase):
    def test_dry_run_routes_to_current_batch_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "dry-run"
            result = subprocess.run(
                [sys.executable, str(ROOT / "run_eaaf.py"), "--mode", "fei", "--dataset", "ALL", "--plan",
                 "--output", str(output)],
                capture_output=True, text=True, check=True,
            )
            plan = json.loads(result.stdout)
            steps = [stage["name"] for stage in plan["stages"]]
            self.assertEqual(steps, ["111F", "111I", "111J", "200", "210", "220", "230", "240", "250",
                                     "260", "270B", "280B"])
            self.assertIn("all", plan["stages"][0]["command"])
            self.assertFalse(output.exists())

    def test_small_frozen_profiles_use_the_selected_cohort_and_seed(self):
        self.assertEqual(smoke_profiles("fei", "SYNTHETIC"), [])
        self.assertEqual(smoke_profiles("rank-baselines", "GBM"), ["smoke-baselines-fei-GBM"])
        self.assertIn("smoke-ablation", smoke_profiles("rank-baselines", "DREAM4"))
        run = f"/runs/ratio5_seed{SEED}/BRCA_FEI_subtype0_ratio5_seed{SEED}/"
        self.assertTrue(include_smoke_asset("brca-fei-plan", run + "a.parquet", "BRCA"))
        self.assertFalse(include_smoke_asset("brca-fei-plan", run.replace("subtype0", "subtype1"), "BRCA"))
        self.assertFalse(include_smoke_asset("multicancer-context", "network_inputs/OV/asset.csv", "GBM"))

    def test_paper_policy_reads_the_separate_frozen_brca_input(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_eaaf.py"), "--mode", "paper-policy", "--dataset", "BRCA", "--plan"],
            capture_output=True, text=True, check=True,
        )
        stage, = json.loads(result.stdout)["stages"]
        self.assertEqual(stage["name"], "brca-paper-policy")
        source = stage["command"][stage["command"].index("--input-parquet") + 1]
        self.assertEqual(Path(source).relative_to(ROOT).as_posix(),
                         "reproduction/frozen_inputs/brca_paper_baseline.parquet")


if __name__ == "__main__":
    unittest.main()
