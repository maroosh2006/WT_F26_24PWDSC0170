# Vehicle dataset and training

The app currently analyzes uploaded videos with the included YOLO11 nano vehicle weights. Calibrated speed estimation needs the measured road distance between the two virtual lines; without calibration, the report only counts/tracks vehicles. This model does not identify every road offence or guarantee readable plates.

## Prepare real labeled data

Collect traffic images or extracted video frames that you have permission to use. Include day/night, weather, camera angles, vehicle sizes and occlusions representative of your intended camera. Annotate vehicle bounding boxes in YOLO format with consistent classes. Split by source video/location into train and validation sets so neighboring frames do not leak between splits.

Use exactly four classes in this order: `0: car`, `1: motorcycle`, `2: bus`, `3: truck`. The app automatically switches its inference class mapping when it finds the trained checkpoint. Do not add unrelated classes unless you also update that mapping.

Expected layout:

```text
dataset/
  data.yaml
  images/train/...
  images/val/...
  labels/train/...
  labels/val/...
```

`data.yaml` example:

```yaml
path: C:/path/to/dataset
train: images/train
val: images/val
names:
  0: car
  1: motorcycle
  2: bus
  3: truck
```

Install dependencies from `requirements.txt`, then run:

```powershell
python train_model.py --data dataset/data.yaml --epochs 50 --imgsz 640 --batch 8
```

The best checkpoint is written to `instance/models/traffic_custom.pt` and selected automatically on the next app start. Keep a copy of your dataset and trained weights: `instance` is local app data and should not be committed publicly. Start with a small training run and evaluate precision/recall on held-out videos before presenting results as real detections. Speed values are estimates and require camera geometry/distance calibration.
