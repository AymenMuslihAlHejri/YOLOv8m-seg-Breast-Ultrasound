"""
=============================================================================
STEP 4: Inference Script
=============================================================================
Run predictions on new images using any trained model.
Outputs: annotated images + JSON results
=============================================================================
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────
WEIGHTS_PATH  = "D:/PhD/sable maam proposal 2025/Paper 2/yolo_runs/combined_seg_ep100/weights/best.pt"  # ← change this
INPUT_DIR     = "D:/PhD/sable maam proposal 2025/Paper 2/inference_input"   # ← folder with images to predict
OUTPUT_DIR    = "D:/PhD/sable maam proposal 2025/Paper 2/inference_output"
TASK          = "segment"             # "detect" or "segment"
CONF_THRESH   = 0.25
IOU_THRESH    = 0.45
IMG_SIZE      = 640
CLASS_NAMES   = ["benign", "malignant"]
DEVICE        = 0


def run_inference(weights_path, input_dir, output_dir, task="segment"):
    model = YOLO(weights_path)
    os.makedirs(output_dir, exist_ok=True)

    image_paths = list(Path(input_dir).glob("*.png")) + \
                  list(Path(input_dir).glob("*.jpg")) + \
                  list(Path(input_dir).glob("*.jpeg"))

    if not image_paths:
        print(f"[WARN] No images found in {input_dir}")
        return

    print(f"Processing {len(image_paths)} images...")
    all_preds = []

    for img_path in image_paths:
        results = model.predict(
            source    = str(img_path),
            conf      = CONF_THRESH,
            iou       = IOU_THRESH,
            imgsz     = IMG_SIZE,
            device    = DEVICE,
            task      = task,
            verbose   = False,
        )

        result = results[0]
        pred_info = {"image": img_path.name, "detections": []}

        for i, box in enumerate(result.boxes):
            det = {
                "class_id":   int(box.cls.item()),
                "class_name": CLASS_NAMES[int(box.cls.item())] if int(box.cls.item()) < len(CLASS_NAMES) else "unknown",
                "confidence": round(float(box.conf.item()), 4),
                "bbox_xyxy":  [round(v, 2) for v in box.xyxy[0].tolist()],
            }
            if task == "segment" and result.masks is not None:
                if i < len(result.masks):
                    mask = result.masks.data[i].cpu().numpy()
                    det["mask_area"] = int(mask.sum())
            pred_info["detections"].append(det)

        all_preds.append(pred_info)

        # Save annotated image
        annotated = result.plot()
        out_path = Path(output_dir) / img_path.name
        cv2.imwrite(str(out_path), annotated)

    # Save predictions JSON
    json_path = Path(output_dir) / "predictions.json"
    with open(json_path, "w") as f:
        json.dump(all_preds, f, indent=2)

    print(f"\n✓ Done! Results saved to: {output_dir}")
    print(f"  Annotated images: {len(image_paths)}")
    print(f"  JSON predictions: {json_path}")


if __name__ == "__main__":
    run_inference(WEIGHTS_PATH, INPUT_DIR, OUTPUT_DIR, task=TASK)
