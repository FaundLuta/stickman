const $ = (selector) => document.querySelector(selector);
const fileInput = $("#video-input");
const dropZone = $("#drop-zone");
const selectedFile = $("#selected-file");
const processButton = $("#process-button");
const processLabel = $("#process-label");
const progressPanel = $("#progress-panel");
const resultPanel = $("#result-panel");
const errorMessage = $("#error-message");
const progressBar = $("#progress-bar");
const progressPercent = $("#progress-percent");
const progressMessage = $("#progress-message");
let currentFile = null;
let activeJobId = null;
let uploadRequest = null;
let pollTimer = null;
let previewUrl = null;

const sizeLabel = (bytes) => {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

function hideResults() {
  progressPanel.hidden = true;
  resultPanel.hidden = true;
  errorMessage.hidden = true;
}

function selectFile(file) {
  if (!file) return;
  const allowed = /\.(mp4|mov|avi|webm)$/i.test(file.name);
  if (!allowed) {
    showError(
      "That file type is not supported. Choose an MP4, MOV, AVI or WebM video.",
    );
    return;
  }
  if (file.size > 500 * 1024 * 1024) {
    showError(
      "This video is larger than 500 MB. Choose a smaller clip to continue.",
    );
    return;
  }
  currentFile = file;
  $("#file-name").textContent = file.name;
  $("#file-size").textContent = sizeLabel(file.size);
  $("#upload-title").textContent = "Your clip is ready to move";
  $("#upload-hint").textContent =
    "Looking good. Adjust your style below, then make it move.";
  $(".file-limit").textContent =
    "Your original stays right here on your device";
  selectedFile.hidden = false;
  processButton.disabled = false;
  processLabel.textContent = "Create my animation";
  $("#status-text").textContent = "VIDEO LOADED";
  hideResults();
}

function resetFile() {
  currentFile = null;
  fileInput.value = "";
  selectedFile.hidden = true;
  $("#upload-title").textContent = "Drop your video right here";
  $("#upload-hint").innerHTML =
    'or <button type="button" class="browse-button" id="browse-button">browse files</button> from your device';
  $("#upload-hint")
    .querySelector("button")
    .addEventListener("click", () => fileInput.click());
  $(".file-limit").innerHTML = "MP4, MOV, AVI or WEBM <i>·</i> Up to 500 MB";
  processButton.disabled = true;
  processLabel.textContent = "Choose a video to begin";
  $("#status-text").textContent = "STUDIO READY";
  hideResults();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  $("#status-text").textContent = "NEEDS ANOTHER LOOK";
  progressPanel.hidden = true;
}

$("#browse-button").addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});
dropZone.addEventListener("click", (event) => {
  if (event.target.closest("button")) return;
  fileInput.click();
});
dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
$("#remove-file").addEventListener("click", resetFile);

for (const [inputId, outputId, decimals] of [
  ["thickness", "thickness-value", 0],
  ["joint-radius", "joint-value", 0],
  ["visibility", "visibility-value", 2],
  ["people", "people-value", 0],
]) {
  const input = $(`#${inputId}`);
  const output = $(`#${outputId}`);
  const update = () => {
    const value = Number(input.value);
    output.value = value.toFixed(decimals);
    output.textContent = value.toFixed(decimals);
    const percent =
      ((value - Number(input.min)) / (Number(input.max) - Number(input.min))) *
      100;
    input.style.background = `linear-gradient(90deg, #86a88e ${percent}%, #dce4dc ${percent}%)`;
  };
  input.addEventListener("input", update);
  update();
}

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", (event) =>
  selectFile(event.dataTransfer.files[0]),
);

function updateProgress(percent, message) {
  const safePercent = Math.min(100, Math.max(0, Math.round(percent)));
  progressBar.style.width = `${safePercent}%`;
  progressPercent.textContent = `${safePercent}%`;
  progressMessage.textContent = message;
}

function settingsQuery() {
  const values = new URLSearchParams({
    background: $("#background").value,
    format: $("#format").value,
    thickness: $("#thickness").value,
    joint_radius: $("#joint-radius").value,
    visibility: $("#visibility").value,
    confidence: "0.25",
    people: $("#people").value,
  });
  return values.toString();
}

async function checkJob() {
  if (!activeJobId) return;
  try {
    const response = await fetch(`/api/jobs/${activeJobId}`);
    const job = await response.json();
    if (!response.ok)
      throw new Error(job.detail || "Could not check the render status.");
    $("#status-text").textContent =
      job.status === "downloading_model"
        ? "GETTING THE STUDIO READY"
        : "MOTION IN PROGRESS";
    const combinedProgress = 12 + Number(job.progress || 0) * 0.88;
    updateProgress(combinedProgress, job.message || "Following the movement…");
    if (job.status === "complete") {
      finishJob(job);
      return;
    }
    if (job.status === "failed") {
      activeJobId = null;
      processButton.disabled = false;
      processLabel.textContent = "Try this video again";
      showError(
        job.message || "Something interrupted the render. Please try again.",
      );
      $("#status-text").textContent = "RENDER PAUSED";
      return;
    }
    if (job.status === "cancelled") {
      activeJobId = null;
      progressPanel.hidden = true;
      processButton.disabled = !currentFile;
      processLabel.textContent = currentFile
        ? "Create my animation"
        : "Choose a video to begin";
      $("#status-text").textContent = "RENDER CANCELLED";
      return;
    }
    pollTimer = window.setTimeout(checkJob, 1100);
  } catch (error) {
    activeJobId = null;
    processButton.disabled = false;
    processLabel.textContent = "Try this video again";
    showError(error.message);
  }
}

function finishJob(job) {
  activeJobId = null;
  progressPanel.hidden = true;
  resultPanel.hidden = false;
  processButton.disabled = false;
  processLabel.textContent = "Create another animation";
  $("#status-text").textContent = "ANIMATION READY";
  $("#session-id").textContent = job.id.slice(0, 7).toUpperCase();
  $("#result-meta").textContent =
    `${$("#format").selectedOptions[0].text} · ${(job.output_size / (1024 * 1024)).toFixed(1)} MB`;
  $("#download-button").href = job.download_url;
  const video = $("#result-video");
  if (job.format === "gif") {
    video.hidden = true;
    let gif = $("#result-gif");
    if (!gif) {
      gif = document.createElement("img");
      gif.id = "result-gif";
      gif.alt = "Preview of your finished stickman animation";
      gif.style.cssText =
        "display:block;width:100%;max-height:300px;object-fit:contain;background:#161c19;border-radius:5px";
      video.insertAdjacentElement("afterend", gif);
    }
    gif.hidden = false;
    gif.src = job.download_url;
  } else {
    const gif = $("#result-gif");
    if (gif) gif.hidden = true;
    video.hidden = false;
    video.src = job.download_url;
    video.load();
  }
  resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function startUpload() {
  if (!currentFile) return;
  hideResults();
  activeJobId = null;
  if (pollTimer) window.clearTimeout(pollTimer);
  processButton.disabled = true;
  processLabel.textContent = "Uploading your clip…";
  progressPanel.hidden = false;
  $("#session-id").textContent = "IN PROGRESS";
  $("#status-text").textContent = "SENDING YOUR VIDEO";
  updateProgress(0, "Sending your video to the studio…");

  const request = new XMLHttpRequest();
  uploadRequest = request;
  request.open("POST", `/api/jobs?${settingsQuery()}`);
  request.setRequestHeader("X-File-Name", encodeURIComponent(currentFile.name));
  request.setRequestHeader(
    "Content-Type",
    currentFile.type || "application/octet-stream",
  );
  request.upload.addEventListener("progress", (event) => {
    if (event.lengthComputable) {
      const percent = Math.round((event.loaded / event.total) * 12);
      updateProgress(percent, "Sending your video to the studio…");
    }
  });
  request.addEventListener("load", () => {
    uploadRequest = null;
    let response;
    try {
      response = JSON.parse(request.responseText);
    } catch {
      showError(
        "The studio returned an unexpected response. Please try again.",
      );
      processButton.disabled = false;
      return;
    }
    if (request.status < 200 || request.status >= 300) {
      showError(
        response.detail ||
          "Your video could not be uploaded. Please try again.",
      );
      processButton.disabled = false;
      processLabel.textContent = "Try this video again";
      return;
    }
    activeJobId = response.id;
    $("#session-id").textContent = response.id.slice(0, 7).toUpperCase();
    $("#status-text").textContent = "MOTION IN PROGRESS";
    processLabel.textContent = "Rendering your animation…";
    updateProgress(12, "Video received · finding the movement…");
    checkJob();
  });
  request.addEventListener("error", () => {
    uploadRequest = null;
    showError(
      "Could not reach the studio. Make sure the web app is running and try again.",
    );
    processButton.disabled = false;
    processLabel.textContent = "Try this video again";
  });
  request.addEventListener("abort", () => {
    uploadRequest = null;
    progressPanel.hidden = true;
    processButton.disabled = !currentFile;
    processLabel.textContent = currentFile
      ? "Create my animation"
      : "Choose a video to begin";
    $("#status-text").textContent = "UPLOAD CANCELLED";
  });
  request.send(currentFile);
}

processButton.addEventListener("click", () => {
  if (resultPanel.hidden) startUpload();
  else resetFile();
});
$("#cancel-button").addEventListener("click", async () => {
  if (uploadRequest) {
    uploadRequest.abort();
    return;
  }
  if (!activeJobId) return;
  const jobId = activeJobId;
  try {
    await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" });
  } catch {
    /* The next status check will report connection issues. */
  }
  updateProgress(
    Number.parseInt(progressPercent.textContent, 10),
    "Stopping the render…",
  );
});
$("#new-video-button").addEventListener("click", resetFile);
