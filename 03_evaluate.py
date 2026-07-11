"""
=============================================================================
STEP 3: Evaluation Script
=============================================================================
Two evaluation scenarios:

SCENARIO A — Internal Test (In-distribution):
  Each model tested on its own dataset's test split

SCENARIO B — Cross-Dataset (Out-of-distribution):
  Model trained on one dataset, tested on another dataset's test split
  This is the "independent scenario" you requested.

Metrics computed:
  Detection:    mAP50, mAP50-95, Precision, Recall
  Segmentation: mAP50, mAP50-95, Precision, Recall, mask metrics

Output:
  - JSON results per model
  - CSV summary table
  - Console report
=============================================================================
"""

import os
import json
import csv
import itertools
from pathlib import Path
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────
YOLO_DATA_ROOT = "./yolo_data"
CONFIGS_DIR    = f"{YOLO_DATA_ROOT}/configs"
RUNS_DIR       = "./yolo_runs"
RESULTS_DIR    = "./yolo_results"

DATASETS   = ["busi", "buiid", "breast", "combined"]
TASKS      = ["det", "seg"]
IMG_SIZE   = 640
DEVICE     = 0   # 0 = GPU, "cpu" = CPU

TASK_MAP = {"det": "detect", "seg": "segment"}


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

def get_best_weights(scenario_name):
    """Find best.pt for a given scenario."""
    pattern = f"{scenario_name}_ep*"
    run_dirs = sorted(Path(RUNS_DIR).glob(pattern))
    if not run_dirs:
        return None
    best = run_dirs[-1] / "weights" / "best.pt"
    return str(best) if best.exists() else None


def get_test_yaml(dataset_name, task_short):
    """Get YAML config for a dataset/task."""
    return str(Path(CONFIGS_DIR) / f"{dataset_name}_{task_short}.yaml")


def extract_metrics(results, task_short):
    """Extract metrics dict from YOLO val results object."""
    metrics = {}
    try:
        if task_short == "det":
            metrics["mAP50"]    = round(float(results.box.map50), 4)
            metrics["mAP50-95"] = round(float(results.box.map),   4)
            metrics["precision"] = round(float(results.box.mp),   4)
            metrics["recall"]    = round(float(results.box.mr),   4)
        else:  # seg
            metrics["mAP50"]       = round(float(results.seg.map50), 4)
            metrics["mAP50-95"]    = round(float(results.seg.map),   4)
            metrics["precision"]   = round(float(results.seg.mp),    4)
            metrics["recall"]      = round(float(results.seg.mr),    4)
            metrics["box_mAP50"]   = round(float(results.box.map50), 4)
    except Exception as e:
        print(f"  [WARN] Could not extract metrics: {e}")
    return metrics


def evaluate_model(weights_path, data_yaml, task_short, split="test"):
    """Run YOLO validation on a given split."""
    model = YOLO(weights_path)
    results = model.val(
        data   = data_yaml,
        split  = split,
        imgsz  = IMG_SIZE,
        device = DEVICE,
        verbose= False,
        task   = TASK_MAP[task_short],
    )
    return extract_metrics(results, task_short)


# ─────────────────────────────────────────────────────────
# SCENARIO A: Internal Test
# ─────────────────────────────────────────────────────────

def run_internal_evaluation():
    print("\n" + "=" * 60)
    print("  SCENARIO A: Internal Test (same dataset)")
    print("=" * 60)

    internal_results = []

    for ds in DATASETS:
        for task in TASKS:
            scenario = f"{ds}_{task}"
            weights  = get_best_weights(scenario)
            if not weights:
                print(f"  [SKIP] No weights for {scenario}")
                continue

            yaml_path = get_test_yaml(ds, task)
            if not Path(yaml_path).exists():
                print(f"  [SKIP] No config for {yaml_path}")
                continue

            print(f"\n  [{scenario}] Evaluating on own test set...")
            try:
                metrics = evaluate_model(weights, yaml_path, task, split="test")
                row = {
                    "scenario": "internal",
                    "train_on": ds,
                    "test_on":  ds,
                    "task":     task,
                    **metrics
                }
                internal_results.append(row)
                _print_metrics(row)
            except Exception as e:
                print(f"  [ERROR] {e}")

    return internal_results


# ─────────────────────────────────────────────────────────
# SCENARIO B: Cross-Dataset (Independent) Test
# ─────────────────────────────────────────────────────────

def run_cross_evaluation():
    print("\n" + "=" * 60)
    print("  SCENARIO B: Cross-Dataset (Independent Test)")
    print("=" * 60)

    cross_results = []
    # Only per-dataset models (not combined) for cross-testing
    per_datasets = ["busi", "buiid", "breast"]

    for task in TASKS:
        for train_ds, test_ds in itertools.permutations(per_datasets, 2):
            scenario = f"{train_ds}_{task}"
            weights  = get_best_weights(scenario)
            if not weights:
                print(f"  [SKIP] No weights for {scenario}")
                continue

            yaml_path = get_test_yaml(test_ds, task)
            if not Path(yaml_path).exists():
                print(f"  [SKIP] No config for {yaml_path}")
                continue

            print(f"\n  Train={train_ds} → Test={test_ds} [{task}]")
            try:
                metrics = evaluate_model(weights, yaml_path, task, split="test")
                row = {
                    "scenario": "cross",
                    "train_on": train_ds,
                    "test_on":  test_ds,
                    "task":     task,
                    **metrics
                }
                cross_results.append(row)
                _print_metrics(row)
            except Exception as e:
                print(f"  [ERROR] {e}")

        # Also test combined model on each individual dataset
        scenario = f"combined_{task}"
        weights  = get_best_weights(scenario)
        if weights:
            for test_ds in per_datasets:
                yaml_path = get_test_yaml(test_ds, task)
                if not Path(yaml_path).exists():
                    continue
                print(f"\n  Train=combined → Test={test_ds} [{task}]")
                try:
                    metrics = evaluate_model(weights, yaml_path, task, split="test")
                    row = {
                        "scenario": "cross",
                        "train_on": "combined",
                        "test_on":  test_ds,
                        "task":     task,
                        **metrics
                    }
                    cross_results.append(row)
                    _print_metrics(row)
                except Exception as e:
                    print(f"  [ERROR] {e}")

    return cross_results


# ─────────────────────────────────────────────────────────
# REPORTING
# ─────────────────────────────────────────────────────────

def _print_metrics(row):
    print(f"    mAP50={row.get('mAP50','N/A'):.4f}  "
          f"mAP50-95={row.get('mAP50-95','N/A'):.4f}  "
          f"P={row.get('precision','N/A'):.4f}  "
          f"R={row.get('recall','N/A'):.4f}")


def save_results(all_results, results_dir):
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = Path(results_dir) / "all_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # CSV
    csv_path = Path(results_dir) / "all_results.csv"
    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

    print(f"\n✓ Results saved to: {results_dir}")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")


def print_summary_table(all_results):
    print("\n" + "=" * 80)
    print("  RESULTS SUMMARY")
    print("=" * 80)

    # Group by task
    for task in TASKS:
        task_rows = [r for r in all_results if r["task"] == task]
        if not task_rows:
            continue
        task_label = "Detection" if task == "det" else "Segmentation"
        print(f"\n  [{task_label.upper()}]")
        print(f"  {'Scenario':<10} {'Train→Test':<22} {'mAP50':>8} {'mAP50-95':>10} {'P':>8} {'R':>8}")
        print("  " + "-" * 68)
        for r in task_rows:
            pair = f"{r['train_on']}→{r['test_on']}"
            print(f"  {r['scenario']:<10} {pair:<22} "
                  f"{r.get('mAP50',0):>8.4f} "
                  f"{r.get('mAP50-95',0):>10.4f} "
                  f"{r.get('precision',0):>8.4f} "
                  f"{r.get('recall',0):>8.4f}")


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  YOLOv8 Evaluation — Breast Ultrasound Datasets")
    print("=" * 60)

    all_results = []

    # Scenario A
    internal = run_internal_evaluation()
    all_results.extend(internal)

    # Scenario B
    cross = run_cross_evaluation()
    all_results.extend(cross)

    # Save & print
    save_results(all_results, RESULTS_DIR)
    print_summary_table(all_results)

    print("\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()
