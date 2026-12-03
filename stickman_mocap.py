import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from moviepy import VideoFileClip
import threading
import os
import tim
import urllib.request
import logging
import librosa
import queue
from PIL import Image, ImageTk

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    filename="stickman_mocap.log",
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)
MODEL_PATH = os.path.join(os.getcwd(), "pose_landmarker.task")

# Segment groups for color-coded skeleton
SKELETON_GROUPS = {
    "head":   {"connections": [],                                           "color": (255, 255, 255)},
    "torso":  {"connections": [(11,12),(11,23),(12,24),(23,24)],            "color": (0,   255, 255)},
    "arms":   {"connections": [(11,13),(13,15),(12,14),(14,16)],            "color": (0,   180, 255)},
    "hands":  {"connections": [(15,17),(15,19),(15,21),(16,18),(16,20),(16,22)], "color": (100, 100, 255)},
    "legs":   {"connections": [(23,25),(24,26),(25,27),(26,28)],            "color": (0,   255, 120)},
    "feet":   {"connections": [(27,29),(27,31),(28,30),(28,32)],            "color": (180, 255,  80)},
}

# Head landmark indices
HEAD_LANDMARKS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
HEAD_CENTER_IDX = 0  # nose

JOINT_COLOR  = (255, 220, 0)   # gold joints
HEAD_COLOR   = (255, 255, 255) # white head circle

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def download_model(progress_cb=None):
    """Download pose_landmarker.task with progress reporting."""
    logging.info("Downloading model from %s", MODEL_URL)

    def reporthook(count, block_size, total_size):
        if total_size > 0 and progress_cb:
            pct = min(100, int(count * block_size * 100 / total_size))
            progress_cb(pct)

    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook)
    logging.info("Model downloaded to %s", MODEL_PATH)


def smooth_landmarks(history: list, window: int = 5) -> list:
    """Exponential weighted average over the last `window` landmark sets."""
    if not history:
        return []
    if len(history) == 1:
        return history[0]

    weights = np.exp(np.linspace(-1, 0, min(window, len(history))))
    weights /= weights.sum()
    smoothed = []
    recent = history[-len(weights):]
    num_lms = len(recent[0])
    for i in range(num_lms):
        xs = np.array([lm[i].x for lm in recent])
        ys = np.array([lm[i].y for lm in recent])
        vs = np.array([lm[i].visibility for lm in recent])

        sx = float(np.dot(weights, xs))
        sy = float(np.dot(weights, ys))
        sv = float(np.dot(weights, vs))
        smoothed.append(type('LM', (), {'x': sx, 'y': sy, 'visibility': sv})())
    return smoothed

def detect_beats(audio_path: str, fps: float) -> set:
    """Return a set of frame indices that fall on a beat."""
    try:
        y, sr = librosa.load(audio_path, mono=True)
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        return set(int(t * fps) for t in beat_times)
    except Exception as e:
        logging.warning("Beat detection failed: %s", e)
        return set()


def draw_glow(canvas, p1, p2, color, thickness):
    """Draw a line with a soft glow halo."""
    for r, alpha in [(thickness + 6, 0.12), (thickness + 3, 0.25)]:
        overlay = canvas.copy()
        cv2.line(overlay, p1, p2, color, r)
        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    cv2.line(canvas, p1, p2, color, thickness)


def draw_person(canvas, landmarks, orig_w, orig_h, line_thickness, joint_radius,
                bg_mode, beat_flash=False, visibility_threshold=0.3):
    """Draw one person's skeleton with color coding, head circle, glow, beat flash."""

    flash_mult = 1.4 if beat_flash else 1.0

    # ── Head circle ──────────────────────────────────────
    nose = landmarks[HEAD_CENTER_IDX]
    if nose.visibility > visibility_threshold:
        # Estimate head size from shoulder distance
        ls, rs = landmarks[11], landmarks[12]
        if ls.visibility > visibility_threshold and rs.visibility > visibility_threshold:
            shoulder_dist = np.hypot(
                (ls.x - rs.x) * orig_w,
                (ls.y - rs.y) * orig_h
            )
            head_r = max(12, int(shoulder_dist * 0.28))
        else:
            head_r = 18
        cx = int(nose.x * orig_w)
        cy = int(nose.y * orig_h) - int(head_r * 0.5)
        c = tuple(min(255, int(v * flash_mult)) for v in HEAD_COLOR)
        if bg_mode != "original":
            draw_glow(canvas, (cx, cy), (cx, cy), c, head_r * 2)
        cv2.circle(canvas, (cx, cy), head_r, c, 2)

    # ── Skeleton segments ─────────────────────────────────
    for group_name, group in SKELETON_GROUPS.items():
        base_color = group["color"]
        color = tuple(min(255, int(v * flash_mult)) for v in base_color)
        for conn in group["connections"]:
            a, b = landmarks[conn[0]], landmarks[conn[1]]
            if a.visibility > visibility_threshold and b.visibility > visibility_threshold:
                p1 = (int(a.x * orig_w), int(a.y * orig_h))
                p2 = (int(b.x * orig_w), int(b.y * orig_h))
                if bg_mode != "original":
                    draw_glow(canvas, p1, p2, color, line_thickness)
                else:
                    cv2.line(canvas, p1, p2, color, line_thickness)

    # ── Joints ────────────────────────────────────────────
    for lm in landmarks:
        if lm.visibility > visibility_threshold:
            pt = (int(lm.x * orig_w), int(lm.y * orig_h))
            jc = tuple(min(255, int(v * flash_mult)) for v in JOINT_COLOR)
            cv2.circle(canvas, pt, joint_radius, jc, -1)


# ──────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────

class StickmanApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Mocap Pro")
        self.root.geometry("560x820")
        self.root.configure(bg="#ffffff")

        self._cancel = False
        self._paused = False
        self.preview_queue = queue.Queue(maxsize=2)

        self._setup_styles()
        self._build_scroll_container()
        self._build_ui()
        self._poll_preview()

    def _setup_styles(self):
        """Setup Google-ish Material styles."""
        self.colors = {
            "bg": "#ffffff",
            "fg": "#202124",
            "accent": "#1a73e8",
            "secondary": "#5f6368",
            "border": "#dadce0",
            "success": "#1e8e3e",
            "error": "#d93025",
            "surface": "#f8f9fa"
        }
        self.fonts = {
            "title": ("Segoe UI", 16, "bold"),
            "body": ("Segoe UI", 10),
            "small": ("Segoe UI", 9),
            "btn": ("Segoe UI", 10, "bold")
        }

    def _build_scroll_container(self):
        """Wrap the whole UI in a mousewheel-scrollable canvas."""
        self._outer = tk.Canvas(self.root, bg=self.colors["bg"], highlightthickness=0)
        self._scrollbar = tk.Scrollbar(self.root, orient="vertical", command=self._outer.yview)
        self._outer.configure(yscrollcommand=self._scrollbar.set)
        self._scrollbar.pack(side="right", fill="y")
        self._outer.pack(side="left", fill="both", expand=True)

        self._inner = tk.Frame(self._outer, bg=self.colors["bg"])
        self._inner_id = self._outer.create_window((0, 0), window=self._inner, anchor="nw")

        # Resize scroll region when inner frame changes size
        self._inner.bind("<Configure>", lambda e: self._outer.configure(
            scrollregion=self._outer.bbox("all")))
        # Keep inner frame width in sync with canvas width
        self._outer.bind("<Configure>", lambda e: self._outer.itemconfig(
            self._inner_id, width=e.width))

        # Bind mousewheel — use bind_all AND bind directly on the canvas
        # so child widgets (Combobox, Scale, etc.) don't swallow the event
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.bind_all(seq, self._on_mousewheel, add="+")
            self._outer.bind(seq, self._on_mousewheel, add="+")

    def _on_mousewheel(self, event):
        if event.num == 4:          # Linux scroll up
            self._outer.yview_scroll(-3, "units")
        elif event.num == 5:        # Linux scroll down
            self._outer.yview_scroll(3, "units")
        else:
            # Windows/Mac: delta is a multiple of 120; clamp to avoid huge jumps
            units = max(1, abs(event.delta) // 120)
            direction = -1 if event.delta > 0 else 1
            self._outer.yview_scroll(direction * units, "units")

    def _build_ui(self):
        r = self._inner  # pack into the scrollable inner frame
        PAD = {"padx": 20, "pady": 5}

        tk.Label(r, text="AI Mocap Pro", font=self.fonts["title"],
                 bg=self.colors["bg"], fg=self.colors["accent"]).pack(pady=(25, 2))
        tk.Label(r, text="Professional Stickman Generator", font=self.fonts["small"],
                 bg=self.colors["bg"], fg=self.colors["secondary"]).pack(pady=(0, 15))

        # ── Status ──
        self.status_label = tk.Label(r, text="● Ready to process", font=self.fonts["body"],
                                     bg=self.colors["bg"], fg=self.colors["success"])
        self.status_label.pack(**PAD)

        # ── Preview canvas ──
        self.preview_canvas = tk.Canvas(r, width=480, height=200,
                                        bg=self.colors["surface"], highlightthickness=1,
                                        highlightbackground=self.colors["border"])
        self.preview_canvas.pack(pady=10)
        self.preview_canvas.create_text(240, 100, text="preview appears here",
                                        fill=self.colors["secondary"], font=self.fonts["small"])

        # ── Options frame ──
        opt_frame = tk.Frame(r, bg=self.colors["bg"])
        opt_frame.pack(fill="x", padx=40, pady=10)

        tk.Label(opt_frame, text="Background", font=self.fonts["small"],
                 bg=self.colors["bg"], fg=self.colors["secondary"]).grid(row=0, column=0, sticky="w")
        self.bg_var = tk.StringVar(value="black")
        bg_menu = ttk.Combobox(opt_frame, textvariable=self.bg_var,
                               values=["black", "gradient", "original"],
                               state="readonly", width=12)
        bg_menu.grid(row=1, column=0, padx=5, pady=5)

        tk.Label(opt_frame, text="Format", font=self.fonts["small"],
                 bg=self.colors["bg"], fg=self.colors["secondary"]).grid(row=0, column=1, sticky="w")
        self.fmt_var = tk.StringVar(value="mp4")
        fmt_menu = ttk.Combobox(opt_frame, textvariable=self.fmt_var,
                                values=["mp4", "webm", "gif"],
                                state="readonly", width=8)
        fmt_menu.grid(row=1, column=1, padx=5, pady=5)


        # ── Sliders ──
        slider_frame = tk.Frame(r, bg=self.colors["bg"])
        slider_frame.pack(fill="x", padx=40, pady=5)

        def add_slider(label, var, row, col, from_, to_, res=1):
            tk.Label(slider_frame, text=label, font=self.fonts["small"],
                     bg=self.colors["bg"], fg=self.colors["secondary"]).grid(row=row, column=col, sticky="w")
            tk.Scale(slider_frame, from_=from_, to=to_, resolution=res, orient="horizontal",
                     variable=var, bg=self.colors["bg"], fg=self.colors["accent"],
                     highlightthickness=0, length=220).grid(row=row+1, column=col, padx=10, pady=(0, 10))

        self.thickness_var = tk.IntVar(value=3)
        self.joint_var = tk.IntVar(value=5)
        self.vis_var = tk.DoubleVar(value=0.3)
        self.conf_var = tk.DoubleVar(value=0.25)
        self.num_poses_var = tk.IntVar(value=4)

        add_slider("Line Thickness", self.thickness_var, 0, 0, 1, 10)
        add_slider("Joint Radius", self.joint_var, 0, 1, 2, 14)
        add_slider("Visibility Filter", self.vis_var, 2, 0, 0.1, 0.9, 0.05)
        add_slider("Max People Detect", self.num_poses_var, 2, 1, 1, 10)
        add_slider("Detection Confidence", self.conf_var, 4, 0, 0.1, 0.9, 0.05)

        # ── Progress & ETA ──
        self.progress = ttk.Progressbar(r, orient="horizontal", length=440, mode="determinate")
        self.progress.pack(pady=10)
        self.eta_label = tk.Label(r, text="", font=self.fonts["small"], bg=self.colors["bg"], fg=self.colors["secondary"])
        self.eta_label.pack(pady=(0, 10))

        btn_frame = tk.Frame(r, bg=self.colors["bg"])
        btn_frame.pack(pady=10)

        self.select_btn = tk.Button(
            btn_frame, text="Select Video", command=self.start_thread,
            bg=self.colors["accent"], fg="white", font=self.fonts["btn"], width=18,
            relief="flat", cursor="hand2")
        self.select_btn.grid(row=0, column=0, padx=6)

        self.pause_btn = tk.Button(
            btn_frame, text="Pause", command=self.toggle_pause,
            bg="#f1f3f4", fg=self.colors["fg"], font=self.fonts["btn"], width=10,
            relief="flat", cursor="hand2", state="disabled")
        self.pause_btn.grid(row=0, column=1, padx=6)

        self.cancel_btn = tk.Button(
            btn_frame, text="Cancel", command=self.cancel,
            bg="#ffffff", fg=self.colors["error"], font=self.fonts["btn"], width=10,
            relief="flat", borderwidth=1, highlightthickness=1, cursor="hand2", state="disabled")
        self.cancel_btn.grid(row=0, column=2, padx=6)

    # ── Preview polling ─────────────────────────────────
    def _poll_preview(self):
        try:
            frame = self.preview_queue.get_nowait()
            h, w = frame.shape[:2]
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img = img.resize((480, 270), Image.Resampling.LANCZOS)
            self._tk_img = ImageTk.PhotoImage(img)
            self.preview_canvas.create_image(0, 0, anchor="nw", image=self._tk_img)
        except queue.Empty:
            pass
        self.root.after(33, self._poll_preview)  # ~30fps polling

    def toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            self.pause_btn.config(text="Resume", bg=self.colors["success"], fg="white")
            self._set_status("Paused", self.colors["secondary"])
        else:
            self.pause_btn.config(text="Pause", bg="#f1f3f4", fg=self.colors["fg"])
            self._set_status("Processing...", self.colors["accent"])

    def cancel(self):
        self._cancel = True
        self._set_status("Cancelling...", "#cc3333")

    def _set_status(self, text, color="#00cc77"):
        self.status_label.config(text=f"● {text}", fg=color if color else self.colors["accent"])

    def start_thread(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.mov *.avi *.webm")])
        if not file_path:
            return
        ext = self.fmt_var.get()
        save_path = filedialog.asksaveasfilename(
            defaultextension=f".{ext}",
            filetypes=[(ext.upper(), f"*.{ext}")])
        if not save_path:
            return

        self._cancel = False
        self._paused = False
        self.select_btn.config(state="disabled")
        self.pause_btn.config(state="normal")
        self.cancel_btn.config(state="normal")
        self._set_status("Initializing...", self.colors["accent"])
        threading.Thread(target=self.process_video,
                         args=(file_path, save_path), daemon=True).start()

    def process_video(self, input_path, output_path):
        temp_video = "temp_stickman.mp4"
        try:
            # ── Ensure model exists ──────────────────────
            if not os.path.exists(MODEL_PATH):
                self._set_status("Downloading model...", "#ffaa00")
                def dl_progress(pct):
                    self.progress['value'] = pct
                    self.root.update_idletasks()
                download_model(dl_progress)
                self.progress['value'] = 0

            self._set_status("Analysing audio beats...", self.colors["accent"])
            cap_probe = cv2.VideoCapture(input_path)
            fps = cap_probe.get(cv2.CAP_PROP_FPS) or 30
            cap_probe.release()
            beat_frames = detect_beats(input_path, fps)

            det_conf  = self.conf_var.get()
            num_poses = int(self.num_poses_var.get())
            base_opts = python.BaseOptions(model_asset_path=MODEL_PATH)
            options   = vision.PoseLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=num_poses,
                min_pose_detection_confidence=0.2, # Lowered to catch multiple people more easily
                min_pose_presence_confidence=0.1,
                min_tracking_confidence=0.1,
            )
            self._set_status("Capturing motion...", self.colors["accent"])

            with vision.PoseLandmarker.create_from_options(options) as landmarker:
                cap       = cv2.VideoCapture(input_path)
                orig_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                orig_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total     = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

                scale     = min(1.0, 720 / orig_w)
                proc_w    = int(orig_w * scale)
                proc_h    = int(orig_h * scale)

                fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
                out       = cv2.VideoWriter(temp_video, fourcc, fps, (orig_w, orig_h))

                # Per-person landmark history for smoothing
                histories = {}

                count     = 0
                t_start   = time.time()
                bg_mode   = self.bg_var.get()
                thickness = self.thickness_var.get()
                joint_r   = self.joint_var.get()
                vis_thr   = self.vis_var.get()

                while cap.isOpened():
                    if self._cancel:
                        break
                    while self._paused:
                        time.sleep(0.1)

                    ret, frame = cap.read()
                    if not ret:
                        break

                    small = cv2.resize(frame, (proc_w, proc_h))
                    mp_img = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                    result = landmarker.detect_for_video(mp_img, int((count / fps) * 1000))

                    # ── Build canvas ──
                    if bg_mode == "black":
                        canvas = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
                    elif bg_mode == "gradient":
                        base = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
                        for y in range(orig_h):
                            t = y / orig_h
                            base[y, :] = (
                                int(20 * (1-t) + 5 * t),
                                int(5  * (1-t) + 20 * t),
                                int(40 * (1-t) + 10 * t)
                            )
                        canvas = base
                    else:  # original
                        canvas = frame.copy()

                    # ── Beat flash overlay ──
                    on_beat = count in beat_frames
                    if on_beat and bg_mode != "original":
                        overlay = canvas.copy()
                        cv2.rectangle(overlay, (0,0), (orig_w, orig_h), (40, 40, 80), -1)
                        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)

                    # ── Draw all detected people ──
                    if result.pose_landmarks:
                        for pid, raw_lms in enumerate(result.pose_landmarks):
                            if pid not in histories:
                                histories[pid] = []
                            histories[pid].append(raw_lms)
                            if len(histories[pid]) > 8:
                                histories[pid].pop(0)
                            smoothed = smooth_landmarks(histories[pid])
                            draw_person(canvas, smoothed, orig_w, orig_h,
                                        thickness, joint_r, bg_mode,
                                        beat_flash=on_beat,
                                        visibility_threshold=vis_thr)

                    out.write(canvas)

                    # ── Preview (every 5th frame) ──
                    if count % 5 == 0:
                        try:
                            self.preview_queue.put_nowait(canvas.copy())
                        except queue.Full:
                            pass

                    # ── Progress & ETA ──
                    count += 1
                    if count % 15 == 0:
                        pct = count / total * 100
                        elapsed = time.time() - t_start
                        eta = (elapsed / count) * (total - count) if count else 0
                        self.progress['value'] = pct
                        m, s = divmod(int(eta), 60)
                        self.eta_label.config(text=f"ETA  {m:02d}:{s:02d}  —  frame {count}/{total}")
                        self.root.update_idletasks()

                cap.release()
                out.release()

            if self._cancel:
                self._set_status("Cancelled", self.colors["error"])
                return

            self._set_status("Merging audio tracks...", self.colors["accent"])
            fmt = self.fmt_var.get()

            # Load clips separately so audio is not closed before write finishes
            anim = VideoFileClip(temp_video)
            orig = VideoFileClip(input_path)
            try:
                if orig.audio is not None:
                    # Support both MoviePy 1.x (set_audio) and 2.x (with_audio)
                    target_audio = orig.audio

                    # Match duration to ensure the audio track fits the generated video
                    if hasattr(target_audio, "with_duration"):
                        target_audio = target_audio.with_duration(anim.duration)
                    else:
                        target_audio = target_audio.set_duration(anim.duration)

                    # Attach audio to the animation
                    if hasattr(anim, "with_audio"):
                        final = anim.with_audio(target_audio)
                    else:
                        final = anim.set_audio(target_audio)
                else:
                    final = anim

                has_audio = (final.audio is not None)
                if fmt == "gif":
                    final.write_gif(output_path, fps=min(fps, 15), program='ffmpeg')
                elif fmt == "webm":
                    final.write_videofile(
                        output_path, codec="libvpx",
                        audio=has_audio, audio_codec="libvorbis" if has_audio else None,
                        temp_audiofile="temp_audio.ogg" if has_audio else None,
                        remove_temp=True, logger=None)
                else:
                    final.write_videofile(
                        output_path, codec="libx264",
                        audio=has_audio, audio_codec="aac" if has_audio else None,
                        temp_audiofile="temp_audio.m4a" if has_audio else None,
                        remove_temp=True, logger=None)
            finally:
                anim.close()
                orig.close()

            self._set_status("Processing Complete!", self.colors["success"])
            self.eta_label.config(text="")
            messagebox.showinfo("Done", f"Saved to:\n{output_path}")
            logging.info("Saved: %s", output_path)

        except Exception as e:
            logging.exception("Processing error")
            messagebox.showerror("Error", str(e))
            self._set_status("Failed", "#cc3333")

        finally:
            if os.path.exists(temp_video):
                os.remove(temp_video)
            self.select_btn.config(state="normal")
            self.pause_btn.config(state="disabled")
            self.cancel_btn.config(state="disabled")
            self.progress['value'] = 0


# ──────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = StickmanApp(root)
    root.mainloop()