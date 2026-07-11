"""
=============================================================================
STEP 2: Training Script
=============================================================================
Trains YOLOv8 for all scenarios:
  A) Per-dataset:    busi / buiid / breast (det + seg)
  B) Combined:       all 3 datasets together (det + seg)

Model sizes available: n / s / m / l / x
Recommended for medical imaging: yolov8m (balance of speed & accuracy)
=============================================================================
"""

from ultralytics import YOLO
import os
import json
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────
YOLO_DATA_ROOT = "./yolo_data"          # ← output of step 1
CONFIGS_DIR    = f"{YOLO_DATA_ROOT}/configs"
RUNS_DIR       = "./yolo_runs"          # ← training outputs saved here

MODEL_SIZE     = "m"                    # n / s / m / l / x
EPOCHS         = 100
IMG_SIZE       = 640
BATCH_SIZE     = 16
PATIENCE       = 20                     # Early stopping
WORKERS        = 4
DEVICE         = 0                      # 0 = GPU, "cpu" = CPU

# Which scenarios to train (set False to skip)
TRAIN_SCENARIOS = {
    "busi_det":      True,
    "busi_seg":      True,
    "buiid_det":     True,
    "buiid_seg":     True,
    "breast_det":    True,
    "breast_seg":    True,
    "combined_det":  True,
    "combined_seg":  True,
}


# ─────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────

def train_scenario(scenario_name, yaml_path, task="detect"):
    """Train one YOLO scenario and return results."""
    print(f"\n{'='*60}")
    print(f"  Training: {scenario_name}")
    print(f"  Config:   {yaml_path}")
    print(f"  Task:     {task}")
    print(f"{'='*60}")

    model_file = f"yolov8{MODEL_SIZE}.pt" if task == "detect" else f"yolov8{MODEL_SIZE}-seg.pt"
    model = YOLO(model_file)

    run_name = f"{scenario_name}_ep{EPOCHS}"

    t0 = time.time()
    results = model.train(
        data      = yaml_path,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        patience  = PATIENCE,
        workers   = WORKERS,
        device    = DEVICE,
        project   = RUNS_DIR,
        name      = run_name,
        save      = True,
        plots     = True,
        val       = True,
        task      = task,
        # Augmentation (suitable for medical images)
        hsv_h     = 0.015,
        hsv_s     = 0.2,
        hsv_v     = 0.2,
        degrees   = 15,
        translate = 0.1,
        scale     = 0.3,
        fliplr    = 0.5,
        flipud    = 0.3,
        mosaic    = 0.5,
        mixup     = 0.0,
    )

    elapsed = time.time() - t0
    best_model = Path(RUNS_DIR) / run_name / "weights" / "best.pt"

    print(f"\n✓ Done in {elapsed/60:.1f} min")
    print(f"  Best weights: {best_model}")

    return {
        "scenario": scenario_name,
        "task": task,
        "best_model": str(best_model),
        "train_time_min": round(elapsed / 60, 2),
    }


def main():
    print("=" * 60)
    print("  YOLOv8 Training — Breast Ultrasound Datasets")
    print("=" * 60)

    os.makedirs(RUNS_DIR, exist_ok=True)
    all_results = []

    for scenario, enabled in TRAIN_SCENARIOS.items():
        if not enabled:
            print(f"\n[SKIP] {scenario}")
            continue

        yaml_path = Path(CONFIGS_DIR) / f"{scenario}.yaml"
        if not yaml_path.exists():
            print(f"\n[WARN] Config not found: {yaml_path}, skipping.")
            continue

        task = "segment" if scenario.endswith("_seg") else "detect"
        result = train_scenario(scenario, str(yaml_path), task=task)
        all_results.append(result)

    # Save training summary
    summary_path = Path(RUNS_DIR) / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"{'Scenario':<22} {'Task':<10} {'Time (min)':>10}")
    print("-" * 44)
    for r in all_results:
        print(f"{r['scenario']:<22} {r['task']:<10} {r['train_time_min']:>10.1f}")
    print(f"\n✓ Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
