"""
counter.py - Core vehicle counting engine (bikes vs cars), refactored from the
original console script so it can be driven by a web backend.

Same detection + tracking + line-crossing + track-continuity-bridge logic as
before; the only change is that it's wrapped in a function that reports
progress via a callback instead of printing to a terminal, and takes its
tuning knobs as a plain dict instead of argparse flags.
"""

from pathlib import Path

import cv2
from ultralytics import YOLO

BIKE_CLASS_IDS = {1, 3}   # bicycle, motorcycle
CAR_CLASS_IDS = {2, 5, 7}  # car, bus, truck
TRACKED_CLASS_IDS = BIKE_CLASS_IDS | CAR_CLASS_IDS

TRACKER_CONFIG = str(Path(__file__).resolve().parent / "custom_tracker.yaml")

DEFAULT_PARAMS = {
    "model": "yolov8n.pt",
    "conf": 0.35,
    "imgsz": 640,
    "orientation": "horizontal",   # "horizontal" or "vertical"
    "line_pos": 0.7,               # fraction of frame size, 0-1
    "bridge_max_frames": 45,
    "bridge_max_dist": 120.0,
    "bike_bridge_max_frames": 70,
    "bike_bridge_max_dist": 180.0,
}


def category_for(class_id: int):
    if class_id in BIKE_CLASS_IDS:
        return "Bike"
    if class_id in CAR_CLASS_IDS:
        return "Car"
    return None


def process_video(video_path, output_path, params=None, progress_cb=None):
    """
    Run detection + tracking + counting over `video_path`, write an annotated
    copy to `output_path`, and return the final counts dict.

    progress_cb(frame_count, total_frames, counts) is called after every
    processed frame so a caller (e.g. a Flask job) can report live progress.
    """
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    model = YOLO(p["model"])

    probe = cv2.VideoCapture(str(video_path))
    if not probe.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = probe.get(cv2.CAP_PROP_FPS) or 25
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    probe.release()

    if p["orientation"] == "horizontal":
        line_y = int(height * p["line_pos"])
        line_pts = ((0, line_y), (width, line_y))
    else:
        line_x = int(width * p["line_pos"])
        line_pts = ((line_x, 0), (line_x, height))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    counts = {"Bike": 0, "Car": 0}
    counted_ids = set()
    prev_side = {}
    track_category = {}
    track_last_pos = {}
    track_velocity = {}
    lost_tracks = []
    prev_frame_ids = set()

    def side_of_line(cx, cy):
        if p["orientation"] == "horizontal":
            return cy - line_y
        return cx - line_x

    def try_bridge(track_id, cx, cy, category, frame_count):
        max_frames = p["bike_bridge_max_frames"] if category == "Bike" else p["bridge_max_frames"]
        max_dist = p["bike_bridge_max_dist"] if category == "Bike" else p["bridge_max_dist"]

        best_idx = None
        best_dist = None
        for i, lt in enumerate(lost_tracks):
            if lt["category"] != category:
                continue
            gap = frame_count - lt["last_frame"]
            if gap > max_frames:
                continue
            predicted_x = lt["cx"] + lt["vx"] * gap
            predicted_y = lt["cy"] + lt["vy"] * gap
            dist = ((cx - predicted_x) ** 2 + (cy - predicted_y) ** 2) ** 0.5
            if dist > max_dist:
                continue
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_idx = i

        if best_idx is not None:
            lt = lost_tracks.pop(best_idx)
            prev_side[track_id] = lt["side"]
            if lt["counted"]:
                counted_ids.add(track_id)
            return True
        return False

    results_generator = model.track(
        source=str(video_path),
        classes=list(TRACKED_CLASS_IDS),
        conf=p["conf"],
        imgsz=p["imgsz"],
        persist=True,
        tracker=TRACKER_CONFIG,
        stream=True,
        verbose=False,
    )

    frame_count = 0
    for result in results_generator:
        frame_count += 1
        frame = result.orig_img.copy()
        cv2.line(frame, line_pts[0], line_pts[1], (0, 255, 255), 2)

        current_frame_ids = set()
        boxes = result.boxes

        if boxes is not None and boxes.id is not None:
            for box, track_id, cls_id in zip(boxes.xyxy, boxes.id, boxes.cls):
                x1, y1, x2, y2 = map(int, box.tolist())
                track_id = int(track_id.item())
                cls_id = int(cls_id.item())
                category = category_for(cls_id)
                if category is None:
                    continue

                current_frame_ids.add(track_id)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                current_side = side_of_line(cx, cy)

                color = (255, 140, 0) if category == "Bike" else (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{category} #{track_id}", (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.circle(frame, (cx, cy), 3, color, -1)

                if track_id not in prev_side:
                    try_bridge(track_id, cx, cy, category, frame_count)

                if track_id in track_last_pos:
                    old_cx, old_cy = track_last_pos[track_id]
                    inst_vx, inst_vy = cx - old_cx, cy - old_cy
                    if track_id in track_velocity:
                        old_vx, old_vy = track_velocity[track_id]
                        alpha = 0.5
                        track_velocity[track_id] = (
                            alpha * inst_vx + (1 - alpha) * old_vx,
                            alpha * inst_vy + (1 - alpha) * old_vy,
                        )
                    else:
                        track_velocity[track_id] = (inst_vx, inst_vy)

                track_category[track_id] = category
                track_last_pos[track_id] = (cx, cy)
                last_side = prev_side.get(track_id)
                if last_side is not None and track_id not in counted_ids:
                    if (last_side < 0 and current_side >= 0) or (last_side > 0 and current_side <= 0):
                        counts[category] += 1
                        counted_ids.add(track_id)
                prev_side[track_id] = current_side

        disappeared = prev_frame_ids - current_frame_ids
        for tid in disappeared:
            if tid in prev_side and tid in track_category and tid in track_last_pos:
                last_cx, last_cy = track_last_pos[tid]
                vx, vy = track_velocity.get(tid, (0.0, 0.0))
                lost_tracks.append({
                    "track_id": tid,
                    "cx": last_cx,
                    "cy": last_cy,
                    "vx": vx,
                    "vy": vy,
                    "side": prev_side[tid],
                    "category": track_category[tid],
                    "counted": tid in counted_ids,
                    "last_frame": frame_count,
                })
        prev_frame_ids = current_frame_ids

        lost_tracks[:] = [lt for lt in lost_tracks if frame_count - lt["last_frame"] <= p["bridge_max_frames"]]

        cv2.rectangle(frame, (0, 0), (230, 70), (0, 0, 0), -1)
        cv2.putText(frame, f"Bikes: {counts['Bike']}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 140, 0), 2)
        cv2.putText(frame, f"Cars:  {counts['Car']}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

        writer.write(frame)

        if progress_cb:
            progress_cb(frame_count, total_frames, dict(counts))

    writer.release()
    return counts
