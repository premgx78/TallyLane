"""
app.py - Flask web app wrapping the vehicle counter.

Flow:
  1. Browser uploads a video to POST /api/upload -> gets back a job_id.
  2. A single background worker thread processes jobs one at a time (the
     tracker keeps state across frames, so we don't run two videos through
     one model concurrently).
  3. Browser polls GET /api/status/<job_id> for progress + live counts.
  4. When status is "done", browser can preview/download the annotated
     video from /api/preview/<job_id> and /api/download/<job_id>.

Run with:  python app.py
Then open http://localhost:5000
"""

import os
import json
import time
import uuid
import queue
import shutil
import threading
import subprocess
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory, render_template

from counter import process_video, DEFAULT_PARAMS

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_CONTENT_LENGTH = 3 * 1024 * 1024 * 1024  # 3 GB, videos can be long

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

jobs = {}
jobs_lock = threading.Lock()
job_queue = queue.Queue()


def worker_loop():
    while True:
        job_id = job_queue.get()
        try:
            run_job(job_id)
        finally:
            job_queue.task_done()


def run_job(job_id):
    with jobs_lock:
        job = jobs[job_id]
        job["status"] = "processing"

    try:
        def on_progress(frame_count, total_frames, counts, by_line):
            with jobs_lock:
                job["frame_count"] = frame_count
                job["total_frames"] = total_frames
                job["progress"] = round((frame_count / total_frames) * 100, 1) if total_frames else min(
                    99.0, job.get("progress", 0) + 0.2
                )
                job["counts"] = counts
                job["by_line"] = by_line

        process_video(
            video_path=job["input_path"],
            output_path=job["output_path"],
            params=job["params"],
            progress_cb=on_progress,
        )

        # OpenCV's mp4v codec isn't reliably playable in browsers. Re-encode
        # to H.264 with ffmpeg if it's available; otherwise fall back to the
        # raw OpenCV output (still fine to download and play in VLC etc).
        final_path = job["output_path"]
        if shutil.which("ffmpeg"):
            web_path = job["output_path"].with_name(job["output_path"].stem + "_web.mp4")
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(job["output_path"]),
                     "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart", str(web_path)],
                    check=True, capture_output=True,
                )
                final_path = web_path
            except subprocess.CalledProcessError:
                pass

        with jobs_lock:
            job["status"] = "done"
            job["progress"] = 100
            job["result_path"] = final_path

    except Exception as e:
        with jobs_lock:
            job["status"] = "error"
            job["error"] = str(e)


threading.Thread(target=worker_loop, daemon=True).start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    job_id = uuid.uuid4().hex[:12]
    input_path = UPLOAD_DIR / f"{job_id}{ext}"
    output_path = OUTPUT_DIR / f"{job_id}_annotated.mp4"
    file.save(input_path)

    raw_lines = request.form.get("lines", "[]")
    try:
        parsed_lines = json.loads(raw_lines)
    except json.JSONDecodeError:
        return jsonify({"error": "Malformed lines payload"}), 400

    if not isinstance(parsed_lines, list) or len(parsed_lines) == 0:
        return jsonify({"error": "Draw at least one counting line before starting."}), 400

    lines = []
    for i, ln in enumerate(parsed_lines):
        try:
            p1 = [int(ln["p1"][0]), int(ln["p1"][1])]
            p2 = [int(ln["p2"][0]), int(ln["p2"][1])]
        except (KeyError, IndexError, TypeError, ValueError):
            return jsonify({"error": f"Malformed line at index {i}"}), 400
        lines.append({
            "id": f"line{i + 1}",
            "label": str(ln.get("label") or f"Line {i + 1}")[:40],
            "p1": p1,
            "p2": p2,
        })

    params = dict(DEFAULT_PARAMS)
    params["model"] = request.form.get("model", params["model"])
    params["conf"] = float(request.form.get("conf", params["conf"]))
    params["imgsz"] = int(request.form.get("imgsz", params["imgsz"]))
    params["lines"] = lines

    with jobs_lock:
        jobs[job_id] = {
            "status": "queued",
            "progress": 0,
            "frame_count": 0,
            "total_frames": 0,
            "counts": {"Bike": 0, "Car": 0},
            "by_line": {ln["id"]: {"Bike": 0, "Car": 0} for ln in lines},
            "line_labels": {ln["id"]: ln["label"] for ln in lines},
            "input_path": input_path,
            "output_path": output_path,
            "params": params,
            "error": None,
            "result_path": None,
            "created_at": time.time(),
        }

    job_queue.put(job_id)
    return jsonify({"job_id": job_id, "queue_position": job_queue.qsize()})


@app.route("/api/status/<job_id>")
def status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Unknown job id"}), 404
        return jsonify({
            "status": job["status"],
            "progress": job["progress"],
            "frame_count": job["frame_count"],
            "total_frames": job["total_frames"],
            "counts": job["counts"],
            "by_line": job["by_line"],
            "line_labels": job["line_labels"],
            "error": job["error"],
        })


@app.route("/api/download/<job_id>")
def download(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["status"] != "done":
            return jsonify({"error": "Result not ready"}), 404
        result_path = job["result_path"]
    return send_from_directory(result_path.parent, result_path.name, as_attachment=True)


@app.route("/api/preview/<job_id>")
def preview(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["status"] != "done":
            return jsonify({"error": "Result not ready"}), 404
        result_path = job["result_path"]
    return send_from_directory(result_path.parent, result_path.name)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(debug=True, host="0.0.0.0", port=port, threaded=True)