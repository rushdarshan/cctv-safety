"""
Train the PPE detection model using data from the yolov8-ppe-detection repo.

Usage:
    python -m app.train_ppe --data ../yolov8-ppe-detection/data/data_simplified.yaml
    python -m app.train_ppe --data ../yolov8-ppe-detection/data/data.yaml       # 10-class
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../yolov8-ppe-detection/data/data_simplified.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--project", default="weights")
    parser.add_argument("--name", default="ppe")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        optimizer="SGD",
        lr0=0.01,
        augment=True,
        patience=50,
    )
    print(f"\nTraining done. Best model at {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()
