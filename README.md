# Mocap Studio

Turn video into motion. Mocap Studio is a browser-based tool for transforming a person’s movement into a glowing, color-coded stick-figure animation. Upload a clip, tune the look, and export the result as MP4, WebM, or GIF.

The interface is served by a FastAPI application. Video analysis and rendering run in Python on the machine hosting the app.

## Features

- Tracks up to 10 people with MediaPipe Pose Landmarker.
- Draws a smoothed, color-coded skeleton with adjustable line glow and joint size.
- Offers gradient, black, and original-video backgrounds.
- Detects audio beats for beat-synced visual flashes when audio is available.
- Exports animations as MP4, WebM, or GIF.
- Shows render progress, supports cancellation, and provides an in-browser preview.

## Quick start

### Requirements

- Python 3.10 or later, using a version supported by the installed MediaPipe release.
- A Windows, macOS, or Linux machine with enough memory and disk space for the source and rendered video.
- An internet connection on the first render if the MediaPipe model is not already present; the app downloads it automatically.

### Windows PowerShell

From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the application:

```powershell
python -m uvicorn web_app:app --reload
```

Alternatively, double-click `start_web.bat` to start the development server.

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn web_app:app --reload
```

Open **http://127.0.0.1:8000** in your browser. Keep the server running while you use the studio. The interactive API reference is available at **http://127.0.0.1:8000/api/docs**.

## Using the studio

1. Select or drop in an MP4, MOV, AVI, or WebM video (up to 500 MB).
2. Choose a background and export format, then tune the visual settings.
3. Start the render. Progress appears in the studio; you can cancel an active job.
4. Preview and download the completed animation.

## API overview

| Method | Endpoint                      | Purpose                                                                       |
| ------ | ----------------------------- | ----------------------------------------------------------------------------- |
| `GET`  | `/`                           | Serves the Mocap Studio interface.                                            |
| `POST` | `/api/jobs`                   | Uploads a video and starts a render. Settings are passed as query parameters. |
| `GET`  | `/api/jobs/{job_id}`          | Returns the current status and progress for a render.                         |
| `POST` | `/api/jobs/{job_id}/cancel`   | Requests cancellation of a render.                                            |
| `GET`  | `/api/jobs/{job_id}/download` | Downloads a completed animation.                                              |
| `GET`  | `/api/docs`                   | Opens the interactive FastAPI documentation.                                  |

The upload endpoint accepts the original filename in the `X-File-Name` header. Supported query parameters include `background` (`gradient`, `black`, or `original`), `format` (`mp4`, `webm`, or `gif`), `thickness`, `joint_radius`, `visibility`, `confidence`, and `people`.

## Project layout

```text
.
├── static/                 # Browser interface (HTML, CSS, JavaScript)
├── web_app.py              # FastAPI routes and video-processing jobs
├── stickman_mocap.py       # Original desktop motion-capture application
├── requirements.txt        # Python dependencies
├── start_web.bat           # Windows development launcher
└── README.md
```

At runtime, the app creates `web_storage/uploads/` and `web_storage/outputs/`. The pose model is downloaded as `pose_landmarker.task` when needed. These generated files are excluded from Git.

## Storage and deployment notes

- Uploaded source videos are processed by the machine running the backend. The app removes the temporary source after processing; completed exports are written to `web_storage/outputs/` and are not automatically deleted.
- Job state is held in process memory, and rendering runs as a background task in the web process. Restarting the server loses active job state. This is suitable for local use and demos, not a durable production queue.
- The upload limit is 500 MB. Video processing can be CPU- and memory-intensive, and output files require additional disk space.
- The app does not include user accounts, authentication, rate limiting, durable job storage, or managed cloud storage. Do not expose it directly to the public internet as-is.
- Free serverless hosting may time out during renders or discard local files. A hosted deployment needs a persistent Python service and appropriate storage; production use also needs security and resource controls.

## Troubleshooting

- **A dependency will not install:** Check that your Python version is supported by MediaPipe, then recreate the virtual environment and reinstall `requirements.txt`.
- **The first render cannot prepare the pose model:** Confirm that the server has internet access and that its project directory is writable.
- **A video will not process:** Try a smaller, standard MP4 or WebM clip and confirm the server has enough free disk space and memory.
- **The page cannot reach the backend:** Keep the Uvicorn terminal open and check that the browser is using `http://127.0.0.1:8000`.

## License

No license has been selected for this project yet. Add a license before redistributing the code or accepting external contributions.
