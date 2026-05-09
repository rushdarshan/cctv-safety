"""
Retrain fire/smoke detection model on a proper dataset.

Usage:
    python -m app.train_fire --api_key YOUR_ROBOFLOW_KEY
    python -m app.train_fire --api_key YOUR_KEY --model yolov10s.pt --epochs 100
"""

import argparse
import os
from pathlib import Path
from ultralytics import YOLO


ROBOFLOW_WS = "sayed-gamall"
ROBOFLOW_PROJECT = "fire-smoke-detection-yolov11"
ROBOFLOW_VERSION = 2
DATA_YAML = "data_fire.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", default=os.getenv("ROBOFLOW_API_KEY", ""))
    parser.add_argument("--model", default="yolov10s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--project", default="weights")
    parser.add_argument("--name", default="fire")
    args = parser.parse_args()

    # Download dataset from Roboflow
    if args.api_key:
        print(f"[train_fire] Downloading dataset from Roboflow...")
        from roboflow import Roboflow
        rf = Roboflow(api_key=args.api_key)
        project = rf.workspace(ROBOFLOW_WS).project(ROBOFLOW_PROJECT)
        dataset = project.version(ROBOFLOW_VERSION).download("yolov11")
        data_yaml = os.path.join(dataset.location, "data.yaml")
        print(f"[train_fire] Dataset downloaded to {dataset.location}")
    else:
        # Fallback: use a local data.yaml
        data_yaml = DATA_YAML
        if not os.path.exists(data_yaml):
            print(f"[train_fire] ERROR: No --api_key provided and {data_yaml} not found locally.")
            print("[train_fire] Get a free key at https://universe.roboflow.com")
            return

    # Train
    print(f"[train_fire] Training {args.model} for {args.epochs} epochs...")
    model = YOLO(args.model)
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        optimizer="AdamW",
        lr0=0.001,
        augment=True,
        patience=30,
        warmup_epochs=3,
        cos_lr=True,
        dropout=0.1,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        mosaic=0.5,
    )

    # Copy best model to weights/fire.pt
    best_path = Path(args.project) / args.name / "weights" / "best.pt"
    if best_path.exists():
        import shutil
        shutil.copy(best_path, "weights/fire.pt")
        print(f"[train_fire] ✅ Model saved to weights/fire.pt")
    else:
        print(f"[train_fire] ❌ best.pt not found at {best_path}")


if __name__ == "__main__":
    main()
