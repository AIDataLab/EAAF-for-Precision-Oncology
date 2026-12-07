"""Run an EAAF experiment by mode and dataset from the repository root."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from reproduction.verify_assets import file_sha256

ROOT = Path(__file__).resolve().parent
CANCERS = ("BRCA", "GBM", "LGG", "OV")
MODES = {
    "native": (*CANCERS, "DREAM4", "SYNTHETIC"),
    "audit": (*CANCERS, "ALL", "SYNTHETIC"),
    "benchmark": (*CANCERS, "ALL", "SYNTHETIC"),
    "fei": (*CANCERS, "ALL", "SYNTHETIC"),
    "fei-summary": ("ALL",),
    "dream4": ("DREAM4",),
    "dream4-holdout": ("DREAM4",),
    "ablation": ("DREAM4",),
    "baselines": (*CANCERS, "DREAM4", "ALL"),
    "rank-baselines": (*CANCERS, "DREAM4", "ALL"),
    "arbitration": ("DREAM4",),
    "mechanism": ("ALL",),
    "paper-policy": ("BRCA",),
}
BRCA = Path("runs/BRCA_results_expanded_v1")
FEI_BRCA = Path("runs/BRCA_results/validation/false_edge_injection")
FEI_MULTI = Path("runs/multicancer_fei")
SGT = Path("runs/BRCA_results/validation/synthetic_ground_truth/runs/SGT_DREAM4_FULL_seed20260811")
MULTISEED = SGT / "multiseed_expanded9_full9_v2_1"
SEED = 20260729
POLICY = SGT / "00_protocol/policy_v2_frozen/54_run_sgt_evidence_policy_v2.py"
BRCA_PAPER_BASELINE = Path("reproduction/frozen_inputs/brca_paper_baseline.parquet")
STEP126F = Path("runs/multicancer_portability/126F_expression_supported_universe_v1_0")
STEP270B = FEI_MULTI / "270b_fei_policy_v2_reassessment_v1_0"
SGT114 = SGT / "92_ablation/full9_multiseed_primary_gate_ablation_v1_1"
SGT115 = SGT / "93_end_to_end_ablation/full9_multiseed_module_ablation_v1_2"
BASELINE400 = "alternative_edge_selection_baselines.py"
RANK_BASELINES = (
    ("420", "adapted_consensus_baseline.py", "consensus", "consensus"),
    ("430", "dream5_average_rank.py", "dream5", "dream5"),
    ("440", "coffee_borda.py", "coffee", "coffee"),
    ("450", "seidr_irp.py", "seidr", "seidr_irp"),
    ("460", "ccn_general.py", "ccn", "ccn_general"),
)


@dataclass(frozen=True)
class Stage:
    name: str
    command: tuple[str, ...]
    expected: tuple[Path, ...] = ()
    preflight: tuple[Path, ...] = ()


def script(name: str, filename: str, *args, expected=(), preflight=()) -> Stage:
    return Stage(name, (str(Path("scripts") / filename), *map(str, args)), tuple(expected), tuple(preflight))


def selected_cancers(dataset: str) -> tuple[str, ...]:
    return CANCERS if dataset == "ALL" else (dataset,)


def registry105(root: Path, output: Path) -> Stage:
    brca = root / BRCA
    giraffe = brca / "27_giraffe_native_audit_v1_1"
    return script(
        "105", "register_ten_model_roster.py",
        "--expanded9_registry", brca / "21_expanded9_native_registry_v1_0/unified_native_edges_expanded9_v1_0.parquet",
        "--giraffe_audited_edges", giraffe / "audited_edges.parquet",
        "--giraffe_manifest", giraffe / "run_manifest.json", "--out_dir", output,
        expected=[output / "unified_native_edges_expanded10_v1_0.parquet"],
    )


def brca_audit(root: Path, benchmark: bool) -> list[Stage]:
    brca = root / BRCA
    registry = brca / "28_expanded10_native_registry_v1_0"
    context = brca / "30_final_expanded_graph_context_v1_3"
    n1 = brca / "31_final_n1_cf_integration_v1_2"
    registry_file = registry / "unified_native_edges_expanded10_v1_0.parquet"
    stages = [
        registry105(root, registry),
        script("107", "final_expanded_graph_context.py",
               "--expanded10_registry", registry_file, "--legacy_helper_script", root / "scripts/frozen/graph_context_audit.py",
               "--runs_root", root / "runs", "--out_dir", context, "--supplemental_inventory",
               root / "runs/BRCA_evidence_aware_pilot_v0_2/07_gesubnet_supplemental_native_audit/supplemental_candidate_inventory_v0_1.csv",
               expected=[context / "run_manifest.json"]),
    ]
    if benchmark:
        stages.extend([
            script("108", "final_n1_cf_integration.py",
                   "--method_edge_context", context / "03_graph_context/method_edge_context_v1_0.parquet",
                   "--graph_context_manifest", context / "run_manifest.json", "--runs_root", root / "runs", "--out_dir", n1),
            script("109", "build_final_10method_evidence_profile.py",
                   "--runs_root", root / "runs", "--final_n1_cf_by_method", n1 / "final_n1_cf_by_method_v1_0.csv",
                   "--final_n1_cf_manifest", n1 / "run_manifest.json", "--out_dir",
                   brca / "32_final_10method_evidence_profile_v1_8"),
        ])
    else:
        stages.append(script(
            "110B", "expanded10_full_audit_baseline.py", "--root", root,
            "--expanded10-registry", registry_file, "--step107-v13-manifest", context / "run_manifest.json",
            "--out-dir", brca / "34_expanded10_full_audit_baseline_v1_0", "--resume",
        ))
    return stages


def audit(root: Path, output: Path, dataset: str, benchmark: bool, smoke: bool) -> list[Stage]:
    stages = []
    for cancer in selected_cancers(dataset):
        if cancer == "SYNTHETIC":
            continue
        if cancer == "BRCA":
            stages.extend([registry105(root, output / "registry")] if smoke else brca_audit(root, benchmark))
        else:
            end = 180 if benchmark else 170
            opts = ("--from-step", 150, "--to-step", 150, "--graph-context-matched-controls", 1) if smoke else (
                "--from-step", 10, "--to-step", end)
            stages.append(script(
                f"127B-{cancer}", "multicancer_audit.py",
                "--root", root, "--dataset", cancer, *opts,
                expected=[root / f"runs/{cancer}_results_expanded_v1/03_graph_context/context_audited_edges.parquet"],
            ))
    if smoke:
        stages.insert(0, Stage("smoke-core", ("-m", "reproduction.smoke_workflows", "audit", "--dataset", dataset,
                                              "--output", str(output / "smoke-core"))))
        if benchmark:
            stages.append(Stage("smoke-benchmark", ("-m", "reproduction.smoke_workflows", "benchmark",
                                                    "--dataset", dataset, "--output", str(output / "smoke-core"))))
    return stages


def fei_summary(root: Path, output: Path) -> Stage:
    return script("280B", "build_cross_cancer_fei_policy_v2_summary.py",
                  "--step270b-dir", root / STEP270B, "--output-dir", output,
                  expected=[output / "02_four_cancer_policy_v2_table.csv"])


def fei(root: Path, output: Path, dataset: str, smoke: bool) -> list[Stage]:
    selected = selected_cancers(dataset)
    stages = []
    if smoke:
        stages.extend(Stage(
            f"220-smoke-{cancer}", ("-m", "reproduction.smoke_workflows", "fei", "--dataset", cancer,
                                   "--output", str(output / f"fei-{cancer}")),
        ) for cancer in selected)
        if "BRCA" in selected:
            stages.append(script("111F-plan", "expanded4_fei_rewrite_batch.py", "validate-plan",
                                 "--fei-root", root / FEI_BRCA, "--ratios", 5, "--seeds", SEED, "--subtypes", 0))
        return stages
    if "BRCA" in selected:
        brca = root / FEI_BRCA
        frozen = brca / "_framework_validity_qc"
        reassessed = frozen / "18_base10_fei_frozen_policy_v2_reassessment_v1_1"
        stages.extend([
            script("111F", "expanded4_fei_rewrite_batch.py", "all", "--fei-root", brca, "--resume"),
            script("111I", "reevaluate_base10_fei_with_frozen_policy_v2.py",
                   "--root", root, "--fei-root", brca, "--output-dir", reassessed),
            script("111J", "freeze_base10_fei.py", "--source-dir", reassessed,
                   "--target-dir", frozen / "19_BASE10_FEI_FROZEN_POLICY_V2_V1_0"),
        ])
    others = [cancer for cancer in selected if cancer != "BRCA"]
    if others:
        multi = root / FEI_MULTI
        common = ("--root", root, "--datasets", *others)
        stages.extend([
            script("200", "multicancer_fei_preflight.py", *common, "--step126f-root", root / STEP126F,
                   "--output-dir", multi / "200_fei_preflight_v1_1"),
            script("210", "build_multicancer_fei_injection_plan.py", *common),
            script("220", "multicancer_fei_native.py", *common, "--resume"),
            script("230", "build_multicancer_fei_registry.py", *common, "--resume", "--fail-fast"),
            script("240", "multicancer_fei_graph_context.py", *common, "--resume", "--fail-fast"),
            script("250", "multicancer_fei_external_validation.py", *common, "--resume", "--fail-fast"),
            script("260", "multicancer_fei_final_integration.py", *common, "--resume", "--fail-fast"),
            script("270B", "reevaluate_multicancer_fei_policy_v2.py", *common, "--resume", "--fail-fast"),
        ])
    if dataset == "ALL":
        stages.append(fei_summary(root, output / "four-cancer-fei"))
    return stages


def dream_holdout(root: Path, output: Path) -> Stage:
    final = root / SGT / "05_final_integration_v2_frozen_expanded10_roster_v1_0"
    return script(
        "112I", "evaluate_expanded10_sgt_policy_v2_holdout.py", "all",
        "--final", final / "final_audited_edges_v2_all_conditions.parquet", "--final-validation", final / "validation.json",
        "--final-manifest", final / "run_manifest.json", "--truth", root / SGT / "90_ground_truth_private/truth_pair_universe.parquet",
        "--historical-evaluator", root / "scripts/frozen/evaluate_sgt_policy_v2_holdout.py", "--out-dir", output,
        expected=[output / "holdout_metrics_by_condition.csv"],
    )


def step390(root: Path, output: Path) -> Stage:
    mechanisms = root / "runs/fourcancer_mechanism"
    return script(
        "390", "fourcancer_mechanism_evidence_synthesis.py", "--root", root, "--output-dir", output,
        "--step355-dir", mechanisms / "355_reactome_hallmark_corroboration_v1_1",
        "--step373-dir", mechanisms / "373_eligible_frozen_module_external_replication_v1_0",
        "--step380b-dir", mechanisms / "380B_posthoc_n1_n1cf_module_context_v1_1",
        "--brca-metabric", root / BRCA / "48_metabric_independent_replication_v1_1/metabric_candidate_replication.csv",
        "--newcancer-discovery-candidates", root / "runs/multicancer_mechanism/340_rule_based_mechanism_classification_v1_0/02_mechanism_candidates.csv",
        expected=[output / "02_paper_main_candidate_table.csv"],
    )


def baseline_stages(root: Path, output: Path, dataset: str, smoke: bool, rank: bool) -> list[Stage]:
    brca_policy = root / FEI_BRCA / "aggregate/base10_final_results"
    targets = ("DREAM4", *CANCERS) if smoke and dataset == "ALL" else (dataset,)
    scripts = RANK_BASELINES if rank else (("400", BASELINE400, "", ""),)
    stages = []
    for target in targets:
        command = {"DREAM4": "synthetic", "ALL": "all"}.get(target, "fei")
        experiments = ("synthetic", "fei") if command == "all" else (command,)
        for step, filename, prefix, qc in scripts:
            name = f"{step}-{target}" if len(targets) > 1 else step
            dest = output / name
            extra = ["--base-step400-script", root / "scripts" / BASELINE400] if rank else []
            if smoke:
                extra.extend(["--max-fei-runs", 1])
                if step == "400":
                    extra.extend(["--random-reps", 1])
                if step == "460":
                    extra.extend(["--mc-trials", 3, "--min-accepted-trials", 1])
            metric_prefix = f"{prefix}_" if prefix else ""
            qc_suffix = f"_{qc}" if qc else ""
            stages.append(script(
                name, filename, command,
                "--project-root", root, "--synthetic-root", root / MULTISEED, "--fei-policy-root", root / STEP270B,
                "--brca-fei-clean-policy", brca_policy / "06_clean_edge_policy_v2_comparison.parquet",
                "--brca-fei-injected-policy", brca_policy / "01_all_injected_edges_policy_v2.parquet",
                "--brca-fei-runs-root", root / FEI_BRCA / "runs", "--output-root", dest,
                "--fei-datasets", *selected_cancers(target if target != "DREAM4" else "ALL"), *extra,
                expected=[dest / "run_manifest.json",
                          *(dest / m / f"{metric_prefix}{m}_strategy_metrics.csv" for m in experiments)],
                preflight=[dest / "preflight" / f"{m}{qc_suffix}_units.csv" for m in experiments],
            ))
    return stages


def plan(args, root: Path, output: Path) -> list[Stage]:
    mode, dataset, smoke = args.mode, args.dataset, args.smoke
    if mode == "paper-policy":
        dest = output / "paper-policy"
        return [script(
            "brca-paper-policy", "apply_brca_paper_policy.py", "--input-parquet", root / BRCA_PAPER_BASELINE,
            "--policy-script", root / POLICY, "--output-dir", dest,
            expected=[dest / "final_audited_edges_policy_v2.parquet", dest / "run_manifest.json"],
        )]
    if mode == "native":
        if smoke:
            return [Stage("native-smoke", ("-m", "reproduction.smoke_workflows", "native",
                    "--dataset", dataset, "--output", str(output), "--adapter", args.adapter))]
        if not args.expression:
            raise ValueError("Native mode requires --expression or --smoke.")
        values = ["-m", "native_audit", "--dataset", dataset, "--subtype", str(args.subtype), "--adapter", args.adapter,
                  "--expression", str(args.expression.resolve()), "--top-k", str(args.top_k), "--output-root", str(output),
                  "--bootstrap", str(args.bootstrap), "--deletion-repeats", str(args.deletion_repeats)]
        for flag, path in (("--options", args.options), ("--candidates", args.candidates)):
            if path:
                values.extend([flag, str(path.resolve())])
        return [Stage("native", tuple(values))]
    if mode in {"audit", "benchmark"}:
        return audit(root, output, dataset, mode == "benchmark", smoke)
    if mode == "fei":
        return fei(root, output, dataset, smoke)
    if mode == "fei-summary":
        return [fei_summary(root, output / "four-cancer-fei")]
    if mode == "dream4":
        filename = "dream4_multiseed.py"
        options = ("--seeds", SEED) if smoke else ()
        return [script("113-preflight", filename, "preflight", *options), script(
            "113", filename, "aggregate" if smoke else "all", *options, *(() if smoke else ("--resume",)),
            expected=[root / MULTISEED / "_summary/multiseed_mean_sd.csv"],
        )]
    if mode == "dream4-holdout":
        return [dream_holdout(root, output / "holdout")]
    if mode == "ablation":
        options = ("--seeds", SEED) if smoke else ()
        return [
            script("114", "sgt_full9_ablation.py", "all", *options, "--out-dir", root / SGT114,
                   expected=[root / SGT114 / "03_aggregate/validation.json"]),
            script("115", "sgt_full9_end_to_end_module_ablation.py", "all", *options,
                   "--out-dir", root / SGT115, expected=[root / SGT115 / "03_aggregate/validation.json"]),
            script("116", "sgt_full9_component_complementarity.py", "all", *options,
                   "--out-dir", output / "116", expected=[output / "116/03_aggregate/validation.json"]),
        ]
    if mode in {"baselines", "rank-baselines"}:
        return baseline_stages(root, output, dataset, smoke, rank=mode == "rank-baselines")
    if mode == "arbitration":
        base = "supervised_score_arbitration.py"
        common = ("--project-root", root, "--synthetic-root", root / MULTISEED,
                  "--truth-universe", root / SGT / "90_ground_truth_private/truth_pair_universe.parquet")
        options = ("--shuffle-reps", 1, "--expected-seed-count", 1) if smoke else ()
        return [
            script("410", base, "run", *common, "--output-root", output / "410",
                   expected=[output / "410/evaluation/arbitration_strategy_metrics.csv"]),
            script("410B", "arbitration_robustness.py", "run", *common,
                   "--base-step410-script", root / "scripts" / base, "--step410-output", output / "410",
                   "--output-root", output / "410B", *options, expected=[output / "410B/run_manifest.json"]),
        ]
    return [step390(root, output / "390")]


def smoke_profiles(mode: str, dataset: str) -> list[str]:
    if dataset == "SYNTHETIC":
        return []
    if mode in {"audit", "benchmark"}:
        return (["brca-ten-model-registry"] if "BRCA" in selected_cancers(dataset) else []) + (
            ["multicancer-context"] if any(d != "BRCA" for d in selected_cancers(dataset)) else [])
    if mode == "fei":
        return ["brca-fei-plan"] if dataset in {"BRCA", "ALL"} else []
    if mode in {"baselines", "rank-baselines"}:
        synthetic = ["smoke-baselines-dream4"]
        if mode == "rank-baselines":
            synthetic.append("smoke-ablation")
        if dataset == "DREAM4":
            return synthetic
        cohorts = [f"smoke-baselines-fei-{d}" for d in selected_cancers(dataset)]
        return [*synthetic, *cohorts] if dataset == "ALL" else cohorts
    return {
        "fei-summary": ["four-cancer-fei-summary"], "dream4": ["dream4-multiseed-aggregate"],
        "dream4-holdout": ["dream4-holdout"], "ablation": ["smoke-ablation"],
        "arbitration": ["smoke-ablation", "smoke-baselines-dream4"],
        "mechanism": ["smoke-mechanism"],
        "paper-policy": ["brca-paper-policy"],
    }.get(mode, [])


def include_smoke_asset(profile: str, path: str, dataset: str) -> bool:
    if profile == "brca-fei-plan":
        return f"/ratio5_seed{SEED}/BRCA_FEI_subtype0_" in path
    if profile == "dream4-multiseed-aggregate":
        return "/multiseed_expanded9_full9_v2_1/seed_" not in path or f"/seed_{SEED}/" in path
    if profile == "multicancer-context":
        for cancer in CANCERS[1:]:
            if path.startswith((f"network_inputs/{cancer}/", f"runs/{cancer}_results_expanded_v1/")):
                return dataset in {"ALL", cancer}
    return True


def stage_smoke(source: Path, data: Path, work: Path, mode: str, dataset: str) -> None:
    profiles = smoke_profiles(mode, dataset)
    records = {}
    for name in ("data-manifest.json", "frozen-inputs.json", "smoke-inputs.json"):
        file = source / "reproduction" / name
        if file.is_file():
            records.update(json.loads(file.read_text(encoding="utf-8"))["profiles"])
    chosen = {}
    for key in profiles:
        if key not in records:
            raise FileNotFoundError(f"Missing smoke input profile: {key}")
        for rec in records[key]["files"]:
            if include_smoke_asset(key, rec["path"], dataset):
                chosen[rec["path"]] = rec
    missing, invalid = [], []
    for name, record in sorted(chosen.items()):
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid input path in manifest: {rel}")
        actual = data / rel
        if not actual.is_file():
            missing.append(str(rel))
        elif actual.stat().st_size != record["bytes"] or file_sha256(actual) != record["sha256"]:
            invalid.append(str(rel))
    if missing or invalid:
        examples = "\n".join([*(f"MISSING {x}" for x in missing[:6]), *(f"HASH MISMATCH {x}" for x in invalid[:6])])
        raise FileNotFoundError(f"Smoke inputs: {len(missing)} missing, {len(invalid)} invalid under {data}\n{examples}")

    for folder in ("scripts", "adapters", "core", "schemas", "bridge", "tree_grn", "native_audit", "reproduction",
                   "candidate_selection", "model_runners", "configs"):
        shutil.copytree(source / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in chosen:
        src, dst = data / name, work / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def run(stages: list[Stage], cwd: Path, output: Path, additions: dict[str, list[str]], *, smoke: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "EAAF_PROJECT_ROOT": str(cwd), "PYTHONDONTWRITEBYTECODE": "1"}
    if smoke:
        env.update(EAAF_ASSET_ROOT=str(cwd), EAAF_GESUBNET_ROOT=str(cwd / "GeSubNet"))
    receipts = []
    for stage in stages:
        argv = [sys.executable, *stage.command, *additions.get(stage.name, [])]
        log = output / f"{stage.name}.log"
        print(f"[RUN] {stage.name}  {log}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(argv, ensure_ascii=False) + "\n")
            stream.flush()
            completed = subprocess.run(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        missing = [str(p) for p in stage.expected if not p.is_file()]
        failed_preflight = []
        for path in stage.preflight:
            if path.is_file():
                with path.open(newline="", encoding="utf-8") as stream:
                    statuses = [row.get("status") for row in csv.DictReader(stream)]
                if statuses and all(status == "PASS" for status in statuses):
                    continue
            failed_preflight.append(str(path))
        receipts.append({"stage": stage.name, "exit_code": completed.returncode, "missing_outputs": missing,
                         "failed_preflight": failed_preflight, "log": str(log)})
        (output / "workflow.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
        if completed.returncode or missing or failed_preflight:
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]), file=sys.stderr)
            raise RuntimeError(f"{stage.name} failed (exit {completed.returncode}, missing outputs {missing}, "
                               f"failed preflight {failed_preflight}). See {log}")
    print(f"[PASS] {len(stages)} stages. {output / 'workflow.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--dataset", type=str.upper)
    parser.add_argument("--list", action="store_true", help="List mode/dataset pairs")
    parser.add_argument("--smoke", action="store_true", help="Run minimal checks in a separate working copy")
    parser.add_argument("--plan", action="store_true", help="Show stages without running or copying")
    parser.add_argument("--root", type=Path, default=ROOT, help="Checkout with formal runs and inputs")
    parser.add_argument("--inputs", type=Path, help="Directory containing restored smoke inputs, defaults to --root")
    parser.add_argument("--output", type=Path, help="New directory for the workflow log and smoke checkout")
    parser.add_argument("--from-stage", help="Begin at the named stage in --plan")
    parser.add_argument("--stage-options", type=Path, help="JSON mapping from stage names to extra CLI arguments")
    parser.add_argument("--adapter", default="native_audit.examples.pearson:make_adapter")
    parser.add_argument("--expression", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--options", type=Path)
    parser.add_argument("--subtype", default="0")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--deletion-repeats", type=int, default=30)
    args = parser.parse_args()
    if args.list:
        for mode, datasets in MODES.items():
            print(f"{mode:15s} {', '.join(datasets)}")
        return 0
    if args.mode not in MODES or args.dataset not in MODES[args.mode]:
        parser.error("Provide a supported --mode and --dataset. See --list.")
    if args.dataset == "SYNTHETIC" and args.mode != "native" and not args.smoke:
        parser.error("This mode supports SYNTHETIC only with --smoke.")
    root = args.root.resolve()
    output = args.output.resolve() if args.output else None
    try:
        if args.plan:
            output = output or root / "_eaaf_runs" / "example"
        elif output is None:
            run_dir = root / "_eaaf_runs"
            run_dir.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{args.dataset.lower()}-", dir=run_dir))
        else:
            output.mkdir(parents=True, exist_ok=False)
        cwd = output / "checkout" if args.smoke else root
        stages = plan(args, cwd, output)
        all_stage_names = {stage.name for stage in stages}
        if args.from_stage:
            if args.smoke:
                raise ValueError("A smoke run needs its complete plan in the new working directory.")
            index = next((i for i, s in enumerate(stages) if s.name == args.from_stage), None)
            if index is None:
                raise ValueError(f"Unknown stage {args.from_stage}. See --plan.")
            stages = stages[index:]
        additions = json.loads(args.stage_options.read_text(encoding="utf-8")) if args.stage_options else {}
        if not isinstance(additions, dict) or not all(isinstance(items, list) and all(isinstance(x, str) for x in items)
                                                       for items in additions.values()):
            raise ValueError("--stage-options must map stage names to lists of strings.")
        if args.smoke and additions:
            raise ValueError("Stage overrides apply to formal runs. The smoke presets fix their own parameters.")
        if unknown := additions.keys() - all_stage_names:
            raise ValueError(f"Unknown stage-options keys: {', '.join(sorted(unknown))}. See --plan.")
        if args.plan:
            print(json.dumps({"working_directory": str(cwd), "stages": [
                {"name": s.name, "command": [*s.command, *additions.get(s.name, [])]} for s in stages
            ]}, ensure_ascii=False, indent=2))
            return 0
        if args.smoke:
            stage_smoke(root, (args.inputs or root).resolve(), cwd, args.mode, args.dataset)
        run(stages, cwd, output, additions, smoke=args.smoke)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
