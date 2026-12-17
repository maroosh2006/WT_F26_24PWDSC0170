"""Fine-tune the vehicle detector with a YOLO-format labeled dataset.

Example: python train_model.py --data dataset/data.yaml --epochs 50 --imgsz 640
The trained model is copied to instance/models/traffic_custom.pt and is used
automatically for later video analyses.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to YOLO dataset data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    data = Path(args.data).resolve()
    if not data.is_file():
        parser.error(f"Dataset config does not exist: {data}")

    model_path = ROOT / "instance" / "models" / "yolo11n.pt"
    model = YOLO(str(model_path))
    result = model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz,
                         batch=args.batch, project=str(ROOT / "runs" / "detect"),
                         name="traffic_finetune", exist_ok=True)
    best = Path(result.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"Training finished but best weights were not found: {best}")
    destination = ROOT / "instance" / "models" / "traffic_custom.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    print(f"Saved trained model: {destination}")
    print("Restart the web server before analyzing new videos.")


if __name__ == "__main__":
    main()
