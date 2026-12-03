from __future__ import annotations

import logging
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import cv2
import librosa
import mediapipe as mp
import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from moviepy import VideoFileClip


ROOT = Path(__file__).resolve().parent
STORAGE = ROOT / "web_storage"
UPLOADS = STORAGE / "uploads"
OUTPUTS = STORAGE / "outputs"
MODEL_PATH = ROOT / "pose_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
ALLOWED_INPUTS = {".mp4", ".mov", ".avi", ".webm"}
ALLOWED_OUTPUTS = {"mp4", "webm", "gif"}

UPLOADS.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = FastAPI(title="Mocap Studio", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
jobs: dict[str, dict[str, Any]] = {}
job_locks: dict[str, threading.Event] = {}

SKELETON_GROUPS = {
    "torso": {"connections": [(11, 12), (11, 23), (12, 24), (23, 24)], "color": (0, 255, 255)},
    "arms": {"connections": [(11, 13), (13, 15), (12, 14), (14, 16)], "color": (0, 180, 255)},
    "hands": {"connections": [(15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)], "color": (100, 100, 255)},
    "legs": {"connections": [(23, 25), (24, 26), (25, 27), (26, 28)], "color": (0, 255, 120)},
    "feet": {"connections": [(27, 29), (27, 31), (28, 30), (28, 32)], "color": (180, 255, 80)},
}


def smooth_landmarks(history: list, window: int = 5) -> list:
    if not history:
        return []
    if len(history) == 1:
        return history[0]
    weights = np.exp(np.linspace(-1, 0, min(window, len(history))))
    weights /= weights.sum()
    recent = history[-len(weights):]
    smoothed = []
    for i in range(len(recent[0])):
        xs = np.array([landmark[i].x for landmark in recent])
        ys = np.array([landmark[i].y for landmark in recent])
        visibilities = np.array([landmark[i].visibility for landmark in recent])
        smoothed.append(type("Landmark", (), {
            "x": float(np.dot(weights, xs)),
            "y": float(np.dot(weights, ys)),
            "visibility": float(np.dot(weights, visibilities)),
        })())
    return smoothed


def draw_glow(canvas: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thickness: int) -> None:
    for radius, alpha in ((thickness + 6, 0.12), (thickness + 3, 0.25)):
        overlay = canvas.copy()
        cv2.line(overlay, p1, p2, color, radius)
        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    cv2.line(canvas, p1, p2, color, thickness)


def draw_person(canvas: np.ndarray, landmarks: list, width: int, height: int,
                thickness: int, joint_radius: int, bg_mode: str,
                beat_flash: bool, visibility_threshold: float) -> None:
    flash = 1.4 if beat_flash else 1.0
    nose = landmarks[0]
    if nose.visibility > visibility_threshold:
        left_shoulder, right_shoulder = landmarks[11], landmarks[12]
        if left_shoulder.visibility > visibility_threshold and right_shoulder.visibility > visibility_threshold:
            shoulder_distance = np.hypot(
                (left_shoulder.x - right_shoulder.x) * width,
                (left_shoulder.y - right_shoulder.y) * height,
            )
            head_radius = max(12, int(shoulder_distance * 0.28))
        else:
            head_radius = 18
        center = (int(nose.x * width), int(nose.y * height) - int(head_radius * 0.5))
        color = tuple(min(255, int(value * flash)) for value in (255, 255, 255))
        if bg_mode != "original":
            draw_glow(canvas, center, center, color, head_radius * 2)
        cv2.circle(canvas, center, head_radius, color, 2)

    for group in SKELETON_GROUPS.values():
        color = tuple(min(255, int(value * flash)) for value in group["color"])
        for start_index, end_index in group["connections"]:
            start, end = landmarks[start_index], landmarks[end_index]
            if start.visibility > visibility_threshold and end.visibility > visibility_threshold:
                p1 = (int(start.x * width), int(start.y * height))
                p2 = (int(end.x * width), int(end.y * height))
                if bg_mode != "original":
                    draw_glow(canvas, p1, p2, color, thickness)
                else:
                    cv2.line(canvas, p1, p2, color, thickness)

    joint_color = tuple(min(255, int(value * flash)) for value in (255, 220, 0))
    for landmark in landmarks:
        if landmark.visibility > visibility_threshold:
            cv2.circle(canvas, (int(landmark.x * width), int(landmark.y * height)), joint_radius, joint_color, -1)


def set_job(job_id: str, **values: Any) -> None:
    if job_id in jobs:
        jobs[job_id].update(values)


def ensure_model(job_id: str) -> None:
    if MODEL_PATH.exists():
        return
    set_job(job_id, status="downloading_model", message="Preparing the pose model…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def find_beats(input_path: Path, fps: float, job_id: str) -> set[int]:
    audio_path = UPLOADS / f"{job_id}_audio.wav"
    try:
        with VideoFileClip(str(input_path)) as clip:
            if clip.audio is None:
                return set()
            clip.audio.write_audiofile(str(audio_path), logger=None, fps=22050)
        samples, sample_rate = librosa.load(str(audio_path), mono=True, sr=22050)
        _, beat_frames = librosa.beat.beat_track(y=samples, sr=sample_rate)
        beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate)
        return {int(float(seconds) * fps) for seconds in beat_times}
    except Exception:
        logging.info("Beat detection skipped for %s", input_path.name, exc_info=True)
        return set()
    finally:
        audio_path.unlink(missing_ok=True)


def process_job(job_id: str) -> None:
    job = jobs[job_id]
    input_path = Path(job["input_path"])
    output_path = Path(job["output_path"])
    temp_path = OUTPUTS / f"{job_id}_render.mp4"
    cancel_event = job_locks[job_id]
    capture = writer = None
    animated = original = final = None
    try:
        ensure_model(job_id)
        set_job(job_id, status="processing", message="Reading your video…", progress=0)
        capture = cv2.VideoCapture(str(input_path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if width <= 0 or height <= 0 or not capture.isOpened():
            raise ValueError("This video could not be opened. Try an MP4, MOV, AVI, or WebM file.")

        beats = find_beats(input_path, fps, job_id)
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=int(job["num_poses"]),
            min_pose_detection_confidence=float(job["detection_confidence"]),
            min_pose_presence_confidence=0.1,
            min_tracking_confidence=0.1,
        )
        writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("The video encoder could not be started on this device.")

        histories: dict[int, list] = {}
        frame_count = 0
        bg_mode = job["background"]
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                if cancel_event.is_set():
                    set_job(job_id, status="cancelled", message="Processing cancelled.")
                    return
                ok, frame = capture.read()
                if not ok:
                    break
                on_beat = frame_count in beats
                if bg_mode == "black":
                    canvas = np.zeros((height, width, 3), dtype=np.uint8)
                elif bg_mode == "gradient":
                    rows = np.linspace(20, 5, height, dtype=np.uint8)[:, None]
                    canvas = np.zeros((height, width, 3), dtype=np.uint8)
                    canvas[:, :, 0] = rows
                    canvas[:, :, 1] = np.linspace(5, 20, height, dtype=np.uint8)[:, None]
                    canvas[:, :, 2] = np.linspace(40, 10, height, dtype=np.uint8)[:, None]
                else:
                    canvas = frame.copy()

                if on_beat and bg_mode != "original":
                    overlay = canvas.copy()
                    cv2.rectangle(overlay, (0, 0), (width, height), (40, 40, 80), -1)
                    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)

                scale = min(1.0, 720 / width)
                resized = cv2.resize(frame, (int(width * scale), int(height * scale)))
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
                )
                result = landmarker.detect_for_video(mp_image, int((frame_count / fps) * 1000))
                if result.pose_landmarks:
                    for person_id, landmarks in enumerate(result.pose_landmarks):
                        history = histories.setdefault(person_id, [])
                        history.append(landmarks)
                        if len(history) > 8:
                            history.pop(0)
                        draw_person(
                            canvas, smooth_landmarks(history), width, height,
                            int(job["thickness"]), int(job["joint_radius"]), bg_mode,
                            on_beat, float(job["visibility"]),
                        )
                writer.write(canvas)
                frame_count += 1
                if frame_count % 5 == 0 or frame_count >= total_frames:
                    progress = min(95, int(frame_count / total_frames * 95))
                    set_job(job_id, progress=progress, message=f"Capturing motion · frame {frame_count:,} of {total_frames:,}")

        capture.release()
        capture = None
        writer.release()
        writer = None
        if cancel_event.is_set():
            set_job(job_id, status="cancelled", message="Processing cancelled.")
            return

        set_job(job_id, status="finalizing", progress=97, message="Finishing your export…")
        animated = VideoFileClip(str(temp_path))
        original = VideoFileClip(str(input_path))
        if original.audio is not None and job["format"] != "gif":
            audio = original.audio.with_duration(animated.duration)
            final = animated.with_audio(audio)
        else:
            final = animated

        if job["format"] == "gif":
            final.write_gif(str(output_path), fps=min(fps, 15), program="ffmpeg", logger=None)
        elif job["format"] == "webm":
            final.write_videofile(
                str(output_path), codec="libvpx", audio=final.audio is not None,
                audio_codec="libvorbis" if final.audio is not None else None, logger=None,
            )
        else:
            final.write_videofile(
                str(output_path), codec="libx264", audio=final.audio is not None,
                audio_codec="aac" if final.audio is not None else None, logger=None,
            )
        set_job(job_id, status="complete", progress=100, message="Your stickman video is ready.",
                download_url=f"/api/jobs/{job_id}/download", output_size=output_path.stat().st_size)
    except Exception as error:
        logging.exception("Mocap job %s failed", job_id)
        set_job(job_id, status="failed", message=str(error) or "Video processing failed.")
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        for clip in (final, original, animated):
            if clip is not None:
                try:
                    clip.close()
                except Exception:
                    logging.debug("Could not close video clip", exc_info=True)
        temp_path.unlink(missing_ok=True)
        input_path.unlink(missing_ok=True)
        job_locks.pop(job_id, None)


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
    return HTMLResponse((ROOT / "static" / "index.html").read_text(encoding="utf-8"))


@app.post("/api/jobs", status_code=202)
async def create_job(request: Request, background_tasks: BackgroundTasks) -> dict[str, Any]:
    filename = urllib.parse.unquote(request.headers.get("x-file-name", "motion.mp4"))
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_INPUTS:
        raise HTTPException(400, "Choose an MP4, MOV, AVI, or WebM video.")

    params = request.query_params
    output_format = params.get("format", "mp4").lower()
    background = params.get("background", "gradient").lower()
    if output_format not in ALLOWED_OUTPUTS or background not in {"black", "gradient", "original"}:
        raise HTTPException(400, "One or more export settings are not supported.")
    job_id = uuid.uuid4().hex
    input_path = UPLOADS / f"{job_id}{suffix}"
    received = 0
    try:
        with input_path.open("wb") as destination:
            async for chunk in request.stream():
                received += len(chunk)
                if received > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Videos must be smaller than 500 MB.")
                destination.write(chunk)
        if received == 0:
            raise HTTPException(400, "The selected video is empty.")
    except Exception:
        input_path.unlink(missing_ok=True)
        raise

    settings: dict[str, Any] = {
        "background": background,
        "format": output_format,
        "thickness": min(10, max(1, int(params.get("thickness", "4")))),
        "joint_radius": min(14, max(2, int(params.get("joint_radius", "5")))),
        "visibility": min(0.9, max(0.1, float(params.get("visibility", "0.3")))),
        "detection_confidence": min(0.9, max(0.1, float(params.get("confidence", "0.25")))),
        "num_poses": min(10, max(1, int(params.get("people", "4")))),
    }
    output_path = OUTPUTS / f"stickman_{job_id}.{output_format}"
    jobs[job_id] = {
        **settings, "id": job_id, "status": "queued", "progress": 0,
        "message": "Video received · waiting to begin", "input_path": str(input_path),
        "output_path": str(output_path), "filename": Path(filename).name,
        "created_at": time.time(),
    }
    job_locks[job_id] = threading.Event()
    background_tasks.add_task(process_job, job_id)
    return {"id": job_id, "status": "queued", "message": jobs[job_id]["message"]}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "This processing session could not be found.")
    return {key: value for key, value in job.items() if key not in {"input_path", "output_path"}}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, str]:
    if job_id not in jobs:
        raise HTTPException(404, "This processing session could not be found.")
    event = job_locks.get(job_id)
    if event:
        event.set()
    set_job(job_id, status="cancelling", message="Stopping the render…")
    return {"status": "cancelling"}


@app.get("/api/jobs/{job_id}/download")
async def download_job(job_id: str) -> FileResponse:
    job = jobs.get(job_id)
    if job is None or job["status"] != "complete":
        raise HTTPException(404, "The finished export is not available yet.")
    path = Path(job["output_path"])
    if not path.is_file():
        raise HTTPException(404, "The finished export has expired or was removed.")
    return FileResponse(path, filename=f"stickman-{Path(job['filename']).stem}.{job['format']}")
