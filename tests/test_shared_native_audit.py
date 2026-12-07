from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.base import AuditContext
from native_audit import AuditProtocol, Capabilities, NetworkScores, ReplayMode, audit
from native_audit.adapters import load_adapter
from native_audit.protocol import perturbations


def edge_table(rows):
    return pd.DataFrame(rows, columns=["gene_a", "gene_b", "score", "priority"])


@dataclass
class FixtureAdapter:
    capabilities: Capabilities
    evaluations: dict

    def evaluate(self, expression, context, mode):
        result = self.evaluations.get(context.extra_config["native_audit_trial"], self.evaluations["baseline"])
        if isinstance(result, Exception):
            raise result
        return result


class SharedAuditTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.context = AuditContext("unit", "fixture", "0", self.root / "out", self.root / "cache")
        self.expression = pd.DataFrame({
            "A": [1, 2, 4, 8, 16, 32],
            "B": [1, 2, 3, 4, 5, 6],
            "C": [4, 2, 1, 5, 7, 3],
        })
        self.caps = Capabilities("test", "1", (ReplayMode.REFIT,), "signed_test", "all_pairs", signed=True)
        self.protocol = AuditProtocol(top_k=1, seed=99, bootstrap_repeats=3, deletion_repeats=1)

    def test_new_model_factory_and_shared_schedule(self):
        plugin = load_adapter("native_audit.examples.pearson:make_adapter", {})
        refit = audit(plugin, self.expression, self.context, self.protocol)
        static_model = replace(plugin.capabilities, modes=(ReplayMode.FIXED_WEIGHTS,))
        plugin.capabilities = static_model
        fixed = audit(plugin, self.expression, self.context, self.protocol)
        self.assertEqual("refit", refit.manifest["replay_mode"])
        self.assertEqual("fixed_weights", fixed.manifest["replay_mode"])
        self.assertEqual(refit.manifest["repeats"], fixed.manifest["repeats"])
        self.assertEqual("A--B", refit.edges.iloc[0].edge_key)

    def test_schedule_retains_row_order_and_has_independent_tracks(self):
        plan = list(perturbations(self.protocol, 20))
        alternate = list(perturbations(replace(self.protocol, bootstrap_repeats=1), 20))
        self.assertEqual(plan[-1].manifest_entry(), alternate[-1].manifest_entry())
        self.assertEqual(16, len(plan[-1].positions))
        self.assertEqual(16, len(np.unique(plan[-1].positions)))
        self.assertTrue(all(np.all(trial.positions[:-1] <= trial.positions[1:]) for trial in plan))
        self.assertTrue(any(len(np.unique(trial.positions)) < 20 for trial in plan[:3]))

    def test_counts_absence_as_unselected_and_excludes_unknown_or_failed(self):
        full = NetworkScores(edge_table([("A", "B", -2, 2), ("A", "C", 1, 1)]), frozenset("ABC"))
        absent = NetworkScores(edge_table([("A", "C", 1, 1)]), frozenset("ABC"))
        unknown = NetworkScores(edge_table([("A", "C", 1, 1)]))
        adapter = FixtureAdapter(self.caps, {
            "baseline": full, "bootstrap_0002": absent, "bootstrap_0003": unknown,
            "deletion_0001": ValueError("failed observation"),
        })
        result = audit(adapter, self.expression, self.context, self.protocol)
        row = result.edges.iloc[0]
        boot = row.method_specific_metrics["perturbations"]["bootstrap"]
        self.assertEqual(0.5, row.selection_rate)
        self.assertEqual(1, boot["known_absent"])
        self.assertEqual(1, boot["unavailable"])
        self.assertEqual(2, boot["valid"])
        self.assertEqual("INSUFFICIENT_EVIDENCE", row.native_status)
        self.assertEqual(1, result.manifest["failed_repeats"]["deletion"])
        self.assertIn("PARTIAL_PERTURBATION_FAILURE", row.warning_codes)

    def test_explicit_candidates_against_full_ranking(self):
        graph = NetworkScores(edge_table([("A", "B", 3, 3), ("B", "C", 2, 2)]), frozenset("ABC"))
        adapter = FixtureAdapter(self.caps, {"baseline": graph})
        candidates = pd.DataFrame({"gene_a": ["C", "C", "D"], "gene_b": ["B", "A", "A"]})
        result = audit(adapter, self.expression, self.context, self.protocol, candidates).edges.set_index("edge_key")
        self.assertEqual(["B--C", "A--C", "A--D"], list(result.index))
        self.assertEqual(2, result.loc["B--C", "candidate_rank"])
        self.assertEqual(0, result.loc["B--C", "selection_rate"])
        self.assertTrue(pd.isna(result.loc["A--C", "base_edge_score"]))
        self.assertEqual(0, result.loc["A--C", "selection_rate"])
        self.assertTrue(pd.isna(result.loc["A--D", "selection_rate"]))

    def test_fixed_budget_and_inclusive_boundary(self):
        graph = NetworkScores(edge_table([("B", "C", 1, 1), ("A", "C", 1, 1)]))
        adapter = FixtureAdapter(self.caps, {"baseline": graph})
        fixed = audit(adapter, self.expression, self.context, self.protocol).edges
        inclusive = audit(
            adapter, self.expression, self.context, replace(self.protocol, include_boundary_ties=True)
        ).edges
        self.assertEqual(["A--C"], fixed.edge_key.tolist())
        self.assertEqual(["A--C", "B--C"], inclusive.edge_key.tolist())
        for table in (fixed, inclusive):
            self.assertTrue(table.selection_rate.isna().all())
            self.assertTrue(table.native_status.eq("INSUFFICIENT_EVIDENCE").all())
            self.assertTrue(table.candidate_rank.eq(1).all())
            self.assertIn("TOP_K_BOUNDARY_AMBIGUITY", table.iloc[0].warning_codes)
            self.assertEqual(3, table.iloc[0].method_specific_metrics["perturbations"]["bootstrap"]["boundary_tied"])

    def test_tied_ranks_inside_budget_still_provide_selection_evidence(self):
        graph = NetworkScores(edge_table([("A", "B", 1, 1), ("B", "C", 1, 1)]))
        adapter = FixtureAdapter(self.caps, {"baseline": graph})
        result = audit(adapter, self.expression, self.context, replace(self.protocol, top_k=2)).edges
        self.assertTrue(result.selection_rate.eq(1).all())
        self.assertTrue(result.candidate_rank.eq(1).all())

    def test_distinct_directed_edges_and_signed_replays(self):
        baseline = NetworkScores(edge_table([("A", "B", 3, 3), ("B", "A", 1, 1)]))
        changed = NetworkScores(edge_table([("A", "B", -3, 3), ("B", "A", 1, 1)]))
        adapter = FixtureAdapter(replace(self.caps, directed=True), {
            "baseline": baseline, "bootstrap_0002": changed,
        })
        result = audit(
            adapter, self.expression, self.context, replace(self.protocol, top_k=2)
        ).edges.set_index("edge_key")
        self.assertEqual({"A->B", "B->A"}, set(result.index))
        self.assertAlmostEqual(2 / 3, result.loc["A->B", "sign_direction_consistency"])
        self.assertEqual(1, result.loc["B->A", "sign_direction_consistency"])

    def test_skeleton_direction_retention_and_direction_ties(self):
        def skeleton(a, b, representative=True):
            scores = edge_table([(a, b, 0.9, 0.9)])
            return NetworkScores(scores.assign(
                direction_source=a if representative else None, direction_target=b if representative else None,
                metrics=[{"tie": not representative}],
            ))

        adapter = FixtureAdapter(replace(self.caps, signed=False), {
            "baseline": skeleton("B", "A"),
            "bootstrap_0002": skeleton("A", "B"),
            "bootstrap_0003": skeleton("A", "B", False),
        })
        row = audit(adapter, self.expression, self.context, self.protocol).edges.iloc[0]
        self.assertEqual("A--B", row.edge_key)
        self.assertEqual("B->A", row.method_specific_metrics["baseline_representative_direction"])
        self.assertEqual(0.5, row.sign_direction_consistency)
        self.assertEqual(1.0, row.selection_rate)
        self.assertEqual(
            {"repeat": 3, "metrics": {"tie": True}},
            row.method_specific_metrics["perturbations"]["bootstrap"]["model_metrics_by_repeat"][2],
        )
        json.dumps(row.method_specific_metrics, allow_nan=False)

    def test_static_and_all_failed_are_distinct(self):
        graph = NetworkScores(edge_table([("A", "B", 1, 1)]))
        static = FixtureAdapter(replace(self.caps, modes=(ReplayMode.STATIC,)), {"baseline": graph})
        result = audit(static, self.expression, self.context, self.protocol)
        self.assertEqual("INSUFFICIENT_EVIDENCE", result.edges.iloc[0].native_status)
        self.assertFalse(result.manifest["repeats"])
        adapter = FixtureAdapter(self.caps, {
            "baseline": graph, "bootstrap_0001": RuntimeError("backend unavailable"),
        })
        protocol = replace(self.protocol, bootstrap_repeats=1, deletion_repeats=0)
        self.assertEqual("AUDIT_FAILED", audit(adapter, self.expression, self.context, protocol).edges.iloc[0].native_status)

    def test_unsupported_mode_rejected(self):
        adapter = FixtureAdapter(self.caps, {})
        with self.assertRaisesRegex(ValueError, "does not support"):
            audit(adapter, self.expression, self.context, replace(self.protocol, mode=ReplayMode.FIXED_WEIGHTS))

    def test_malformed_edge_output_fails_with_clear_error(self):
        adapter = FixtureAdapter(self.caps, {
            "baseline": NetworkScores(edge_table([("A", "B", 1, 1), ("B", "A", 1, 1)])),
        })
        with self.assertRaisesRegex(ValueError, "Duplicate edge"):
            audit(adapter, self.expression, self.context, self.protocol)

    def test_normalization_preflight_and_invalid_protocol(self):
        adapter = FixtureAdapter(replace(self.caps, uppercase_genes=True), {})
        with self.assertRaisesRegex(ValueError, "unique after normalization"):
            audit(adapter, self.expression.rename(columns={"C": " a "}), self.context, self.protocol)
        with self.assertRaisesRegex(ValueError, "At least one"):
            audit(adapter, self.expression, self.context, replace(self.protocol, bootstrap_repeats=0, deletion_repeats=0))
        with self.assertRaisesRegex(ValueError, "must retain at least two"):
            audit(adapter, self.expression.iloc[:2], self.context, self.protocol)


if __name__ == "__main__":
    unittest.main()
