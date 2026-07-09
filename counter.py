"""
counter.py - Core vehicle counting engine (bikes vs cars).

Counts against one or more arbitrary counting lines, not a single
full-width horizontal/vertical line. This matters at junctions with
several approaches (e.g. a 4-5 way intersection, or a 360/panoramic
shot) where one straight line across the frame can never intersect
every road a vehicle might drive down.

Each line is a 2-point segment in the video's native pixel coordinates,
drawn by the user on the actual first frame in the browser. A vehicle
is counted the first time its tracked center crosses ANY of the lines;
after that it's not recounted even if its path grazes another line.
Per-line breakdowns are also returned, which is useful for seeing
volume per approach rather than just a single total.
"""

from pathlib import Path

import cv2
from ultralytics import YOLO

BIKE_CLASS_IDS = {1, 3}   # bicycle, motorcycle
CAR_CLASS_IDS = {2, 5, 7}  # car, bus, truck
TRACKED_CLASS_IDS = BIKE_CLASS_IDS | CAR_CLASS_IDS

TRACKER_CONFIG = str(Path(__file__).resolve().parent / "custom_tracker.yaml")

LINE_COLORS_BGR = [
    (0, 255, 255),   # yellow
    (255, 0, 255),   # magenta
    (255, 255, 0),   # cyan
    (0, 140, 255),   # orange
    (180, 105, 255), # pink
    (255, 255, 255), # white
    (0, 165, 255),   # amber
    (255, 0, 0),     # blue
]

DEFAULT_PARAMS = {
    "model": "yolov8n.pt",
    "conf": 0.35,
    "imgsz": 640,
    "lines": [],  # [{"id": "line1", "label": "North", "p1": [x, y], "p2": [x, y]}, ...]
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


def _side_of_line(px, py, p1, p2):
    """Signed perpendicular side of point (px,py) relative to line p1->p2."""
    return (p2[0] - p1[0]) * (py - p1[1]) - (p2[1] - p1[1]) * (px - p1[0])


def _crossed(last_side, current_side):
    return (last_side < 0 and current_side >= 0) or (last_side > 0 and current_side <= 0)


def process_video(video_path, output_path, params=None, progress_cb=None):
    """
    Run detection + tracking + multi-line counting over `video_path`, write
    an annotated copy to `output_path`, and return
    {"counts": {...}, "by_line": {line_id: {...}}}.

    progress_cb(frame_count, total_frames, counts, by_line) is called after
    every processed frame so a caller can report live progress.
    """
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    lines = p["lines"]
    if not lines:
        raise ValueError("At least one counting line is required.")

    model = YOLO(p["model"])

    probe = cv2.VideoCapture(str(video_path))
    if not probe.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = probe.get(cv2.CAP_PROP_FPS) or 25
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    probe.release()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    counts = {"Bike": 0, "Car": 0}
    by_line = {line["id"]: {"Bike": 0, "Car": 0} for line in lines}

    counted_ids = set()
    prev_sides = {}         # track_id -> {line_id: signed_side}
    track_category = {}
    track_last_pos = {}
    track_velocity = {}
    lost_tracks = []         # [{track_id, cx, cy, vx, vy, sides, category, counted, last_frame}]
    prev_frame_ids = set()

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
            prev_sides[track_id] = lt["sides"]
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

        for i, line in enumerate(lines):
            color = LINE_COLORS_BGR[i % len(LINE_COLORS_BGR)]
            p1, p2 = tuple(line["p1"]), tuple(line["p2"])
            cv2.line(frame, p1, p2, color, 3)
            label = line.get("label") or line["id"]
            cv2.putText(frame, label, (p1[0] + 6, p1[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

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

                color = (255, 140, 0) if category == "Bike" else (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{category} #{track_id}", (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.circle(frame, (cx, cy), 3, color, -1)

                if track_id not in prev_sides:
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

                sides = prev_sides.setdefault(track_id, {})
                if track_id not in counted_ids:
                    for line in lines:
                        line_id = line["id"]
                        current_side = _side_of_line(cx, cy, line["p1"], line["p2"])
                        last_side = sides.get(line_id)
                        if last_side is not None and _crossed(last_side, current_side):
                            counts[category] += 1
                            by_line[line_id][category] += 1
                            counted_ids.add(track_id)
                            sides[line_id] = current_side
                            break
                        sides[line_id] = current_side
                else:
                    for line in lines:
                        sides[line["id"]] = _side_of_line(cx, cy, line["p1"], line["p2"])

        disappeared = prev_frame_ids - current_frame_ids
        for tid in disappeared:
            if tid in prev_sides and tid in track_category and tid in track_last_pos:
                last_cx, last_cy = track_last_pos[tid]
                vx, vy = track_velocity.get(tid, (0.0, 0.0))
                lost_tracks.append({
                    "track_id": tid,
                    "cx": last_cx,
                    "cy": last_cy,
                    "vx": vx,
                    "vy": vy,
                    "sides": dict(prev_sides[tid]),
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
            progress_cb(frame_count, total_frames, dict(counts), {k: dict(v) for k, v in by_line.items()})

    writer.release()
    return {"counts": counts, "by_line": by_line}