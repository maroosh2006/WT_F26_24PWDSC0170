"""Local video analysis for vehicle counting, plate OCR, and calibrated speed checks."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
CUSTOM_MODEL_PATH = ROOT / "instance" / "models" / "traffic_custom.pt"
USING_CUSTOM_MODEL = CUSTOM_MODEL_PATH.is_file()
MODEL_PATH = CUSTOM_MODEL_PATH if USING_CUSTOM_MODEL else ROOT / "instance" / "models" / "yolo11n.pt"
PLATE_CASCADE_PATH = ROOT / "instance" / "models" / "haarcascade_russian_plate_number.xml"
OCR_PATH = ROOT / "instance" / "easyocr"
VEHICLE_CLASSES = ({0: "Car", 1: "Motorcycle", 2: "Bus", 3: "Truck"}
                   if USING_CUSTOM_MODEL else
                   {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"})
# Speed checks need enough temporal resolution to observe both virtual-line
# crossings.  One frame per second is too sparse for a vehicle to be tracked
# reliably between lines, especially in short clips.
SAMPLE_FPS = 2
MAX_VIDEO_SECONDS = 300

# Keep Ultralytics and EasyOCR configuration / models inside this project.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))
os.environ.setdefault("EASYOCR_MODULE_PATH", str(OCR_PATH))


@lru_cache(maxsize=1)
def vehicle_detector():
    from ultralytics import YOLO

    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Vehicle detection model is missing: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


@lru_cache(maxsize=1)
def plate_reader():
    import easyocr

    user_network = OCR_PATH / "user_network"
    OCR_PATH.mkdir(parents=True, exist_ok=True)
    user_network.mkdir(parents=True, exist_ok=True)
    return easyocr.Reader(
        ["en"],
        gpu=False,
        model_storage_directory=str(OCR_PATH),
        user_network_directory=str(user_network),
        download_enabled=False,
        verbose=False,
    )


def _plate_cascade():
    # Some lightweight/headless OpenCV builds do not include the cascade API.
    # Plate detection is an enhancement, so analysis must continue without it.
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    try:
        cascade = cv2.CascadeClassifier(str(PLATE_CASCADE_PATH))
    except AttributeError:
        return None
    return None if cascade.empty() else cascade


def _read_plate(vehicle_crop: np.ndarray, cascade, reader) -> tuple[str | None, float]:
    """Try to find and OCR a plate inside one vehicle crop."""
    if vehicle_crop.size == 0:
        return None, 0.0

    gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
    candidates = []
    if cascade is not None:
        candidates = cascade.detectMultiScale(
            gray, scaleFactor=1.08, minNeighbors=3, minSize=(24, 10)
        )

    regions = [vehicle_crop[y:y + h, x:x + w] for x, y, w, h in candidates]
    if not regions:
        # Plates are usually in the lower half of a vehicle crop.  Trying that
        # area as well as the full crop improves OCR when the cascade misses a
        # small or angled plate.
        split = max(0, int(vehicle_crop.shape[0] * 0.35))
        regions = [vehicle_crop, vehicle_crop[split:]]

    best_text, best_confidence = None, 0.0
    for region in regions[:4]:
        if region.shape[0] < 12 or region.shape[1] < 24:
            continue
        enlarged = cv2.resize(region, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        gray_region = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
        variants = [enlarged]
        readings = []
        for variant in variants:
            readings.extend(reader.readtext(
                variant,
                detail=1,
                paragraph=False,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                min_size=6,
                mag_ratio=1.0,
            ))
        for _box, raw_text, confidence in readings:
            text = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
            if 5 <= len(text) <= 10 and confidence > best_confidence:
                best_text, best_confidence = text, float(confidence)
    return best_text, best_confidence


def _evidence(frame: np.ndarray, box, label: str, directory: Path, name: str) -> str:
    x1, y1, x2, y2 = [int(value) for value in box]
    image = frame.copy()
    cv2.rectangle(image, (x1, y1), (x2, y2), (40, 70, 245), 3)
    cv2.putText(image, label[:80], (max(4, x1), max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 70, 245), 2, cv2.LINE_AA)
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / name), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return f"evidence/{name}"


def analyse_video(
    video_path: str | Path,
    *,
    video_key: str,
    road_distance_m: float | None = None,
    speed_limit_kmh: float = 60.0,
    movement_axis: str = "vertical",
    evidence_directory: str | Path,
) -> dict:
    """Sample a video, track vehicles, read visible plates, and estimate speeds.

    Speed uses two virtual lines placed at 35% and 70% of the selected image
    axis. The user supplies the actual distance between those lines.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Video could not be opened. Try MP4, MOV, AVI, or MKV.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count <= 0:
        capture.release()
        raise RuntimeError("Video duration or frame rate could not be read.")
    duration = frame_count / fps
    if duration > MAX_VIDEO_SECONDS:
        capture.release()
        raise RuntimeError(f"Video is {duration:.0f} seconds long. Maximum is {MAX_VIDEO_SECONDS} seconds.")

    detector = vehicle_detector()
    reader = plate_reader()
    cascade = _plate_cascade()
    frame_step = max(1, round(fps / SAMPLE_FPS))
    records: dict[str, dict] = {}
    violations: list[dict] = []
    seen_violation_keys: set[tuple[str, str]] = set()
    counts = {name: 0 for name in VEHICLE_CLASSES.values()}
    evidence_root = Path(evidence_directory)
    sample_index = 0
    frame_index = 0
    line_start, line_end = 0.35, 0.70

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            current_frame_index = frame_index
            frame_index += 1
            if current_frame_index % frame_step:
                continue

            timestamp = current_frame_index / fps
            height, width = frame.shape[:2]
            dimension = height if movement_axis == "vertical" else width
            first_line, second_line = dimension * line_start, dimension * line_end
            result = detector.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=list(VEHICLE_CLASSES),
                # Fast or distant vehicles are often only a few dozen pixels
                # wide.  A lower threshold plus a larger inference image keeps
                # them alive long enough for the tracker to see both lines.
                conf=0.20,
                iou=0.50,
                imgsz=416,
                verbose=False,
            )[0]
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                sample_index += 1
                continue

            xyxy = boxes.xyxy.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()
            ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy)

            for box, class_id, confidence, raw_track_id in zip(xyxy, class_ids, confidences, ids):
                vehicle_type = VEHICLE_CLASSES.get(int(class_id))
                if not vehicle_type:
                    continue
                x1, y1, x2, y2 = [int(value) for value in box]
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
                axis_position = center[1] if movement_axis == "vertical" else center[0]
                track_id = str(raw_track_id) if raw_track_id is not None else f"untracked-{sample_index}-{len(records)}"
                record = records.get(track_id)
                if record is None:
                    record = {
                        "track_id": track_id,
                        "vehicle_type": vehicle_type,
                        "plate_number": None,
                        "plate_confidence": None,
                        "confidence": float(confidence),
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "max_speed_kmh": None,
                        "speed_checked": False,
                        "previous_axis_position": None,
                        "speed_start_time": None,
                        "speed_direction": None,
                        "last_ocr_attempt": -100.0,
                        "ocr_attempts": 0,
                        "last_box": [x1, y1, x2, y2],
                        "evidence_image": None,
                    }
                    records[track_id] = record
                    counts[vehicle_type] += 1
                record["last_seen"] = timestamp
                record["confidence"] = max(record["confidence"], float(confidence))
                record["last_box"] = [x1, y1, x2, y2]

                previous = record["previous_axis_position"]
                if previous is not None and road_distance_m and road_distance_m > 0:
                    # A vehicle can travel in either direction.  Start timing
                    # when it crosses the first line in that direction, then
                    # finish at the other line.  The old implementation mixed
                    # the line names and missed reverse/fast crossings.
                    if previous < first_line <= axis_position:
                        record["speed_start_time"] = timestamp
                        record["speed_direction"] = "forward"
                    elif previous > second_line >= axis_position:
                        record["speed_start_time"] = timestamp
                        record["speed_direction"] = "reverse"
                    started_at = record["speed_start_time"]
                    speed_direction = record["speed_direction"]
                    finished = (
                        speed_direction == "forward" and previous < second_line <= axis_position
                    ) or (
                        speed_direction == "reverse" and previous > first_line >= axis_position
                    )
                    if started_at is not None and finished:
                        elapsed = timestamp - started_at
                        if elapsed > 0:
                            speed = road_distance_m / elapsed * 3.6
                            record["max_speed_kmh"] = max(record["max_speed_kmh"] or 0, round(speed, 1))
                            record["speed_checked"] = True
                            if speed > speed_limit_kmh:
                                key = (track_id, "Overspeeding")
                                if key not in seen_violation_keys:
                                    evidence_name = f"{video_key}_{track_id}_speed.jpg"
                                    record["evidence_image"] = _evidence(
                                        frame, box, f"{speed:.1f} km/h", evidence_root, evidence_name
                                    )
                                    violations.append({
                                        "type": "Overspeeding",
                                        "track_id": track_id,
                                        "vehicle_type": vehicle_type,
                                        "plate_number": record["plate_number"],
                                        "speed": round(speed, 1),
                                        "speed_limit": speed_limit_kmh,
                                        "timestamp": timestamp,
                                        "evidence_image": record["evidence_image"],
                                    })
                                    seen_violation_keys.add(key)
                        record["speed_start_time"] = None
                        record["speed_direction"] = None
                record["previous_axis_position"] = axis_position

                # OCR is expensive, but one blurry frame is not enough to
                # reject a plate. Retry a few times as the vehicle approaches.
                if (record["plate_number"] is None
                        and record["ocr_attempts"] < 1
                        and timestamp - record["last_ocr_attempt"] >= 1.0
                        and timestamp - record["first_seen"] >= 0.3):
                    record["last_ocr_attempt"] = timestamp
                    record["ocr_attempts"] += 1
                    crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                    plate, plate_confidence = _read_plate(crop, cascade, reader)
                    if plate:
                        record["plate_number"] = plate
                        record["plate_confidence"] = round(plate_confidence, 3)

            sample_index += 1
    finally:
        capture.release()

    detections = []
    for record in records.values():
        record.pop("previous_axis_position", None)
        record.pop("speed_start_time", None)
        record.pop("speed_direction", None)
        record.pop("last_ocr_attempt", None)
        record.pop("ocr_attempts", None)
        detections.append(record)

    for event in violations:
        event["plate_number"] = records[event["track_id"]]["plate_number"]

    plates = sorted({item["plate_number"] for item in detections if item["plate_number"]})
    notes = []
    if not cascade:
        notes.append("The bundled plate locator was unavailable; OCR used full vehicle crops and may miss small plates.")
    if not road_distance_m:
        notes.append("Speed was not calculated. Set the measured distance between the two speed lines to check speeding.")
    if not plates:
        notes.append("No readable number plates were found. Results depend on plate size, focus, lighting, and camera angle.")
    notes.append("This general vehicle model does not detect every offence (for example helmets, red-light running, or lane-rule violations).")

    return {
        "duration_seconds": round(duration, 2),
        "sampled_frames": sample_index,
        "total_vehicles": len(records),
        "counts_by_type": counts,
        "plates": plates,
        "detections": detections,
        "violations": violations,
        "notes": notes,
        "road_distance_m": road_distance_m,
        "speed_limit_kmh": speed_limit_kmh,
        "movement_axis": movement_axis,
    }
