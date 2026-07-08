# TallyLane — Vehicle Counter (web)

A local web app version of your `vc.py` script: upload any video, pick a
counting line, and get bike/car counts plus an annotated video, all through
a browser UI.

## What changed vs. the console script

- `counter.py` — your original detection / BoT-SORT tracking / line-crossing
  / track-continuity-bridge logic, unchanged, wrapped in a `process_video()`
  function that reports progress instead of printing to a terminal.
- `app.py` — a small Flask server: an upload endpoint, a background worker
  thread that processes one video at a time (the tracker keeps state across
  frames, so videos are queued rather than run in parallel), a status
  endpoint the page polls, and download/preview endpoints for the result.
- `templates/` + `static/` — the neumorphic front end.

Nothing about the counting logic itself was changed — same class mapping,
same bridge parameters, same defaults.

## Setup

```bash
cd vehicle-counter-web
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Optional but recommended: install **ffmpeg** and make sure it's on your
PATH. OpenCV's own video writer produces files most browsers won't play
inline; if ffmpeg is present, the app automatically re-encodes the result
to H.264 for smooth in-browser preview. Without it, everything still works
— you'll just need to download the file to play it (e.g. in VLC) rather
than previewing it on the page.

The first run will auto-download whichever YOLOv8 weights you select
(nano/small/medium) via ultralytics, same as your original script.

## Run

```bash
python app.py
```

Open **http://localhost:5000**. Drop in a video, adjust the line
orientation/position and detection settings if you want, hit **Start
counting**, and watch the live progress and counts update. When it's done
you get the final tally, an inline preview, and a download link for the
annotated video.

## Notes on scaling this up

- Long videos: processing runs in a background thread and there's no
  timeout, so multi-hour videos are fine — they'll just take a while.
  Only one video processes at a time by design (see above); uploads
  beyond the first are queued automatically.
- This is a single-process dev setup (`app.run`). For anything beyond
  local/personal use, put it behind `gunicorn`/`waitress` and consider
  moving the job queue to something like Redis + RQ/Celery so jobs
  survive a server restart.
- All the tuning knobs from your CLI (`--conf`, `--imgsz`, `--bridge_max_*`,
  model size) are wired into the UI or the `params` dict in `app.py` — feel
  free to expose more of them as sliders if you want finer control.
