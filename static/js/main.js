(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const filePickLabel = document.getElementById("filePickLabel");
  const startBtn = document.getElementById("startBtn");

  const orientationToggle = document.getElementById("orientationToggle");
  const modelToggle = document.getElementById("modelToggle");
  const linePos = document.getElementById("linePos");
  const linePosVal = document.getElementById("linePosVal");
  const conf = document.getElementById("conf");
  const confVal = document.getElementById("confVal");

  const uploadPanel = document.getElementById("uploadPanel");
  const settingsPanel = document.getElementById("settingsPanel");
  const progressPanel = document.getElementById("progressPanel");
  const resultsPanel = document.getElementById("resultsPanel");
  const errorPanel = document.getElementById("errorPanel");

  const progressStatus = document.getElementById("progressStatus");
  const progressFill = document.getElementById("progressFill");
  const progressPct = document.getElementById("progressPct");
  const progressFrames = document.getElementById("progressFrames");
  const liveBike = document.getElementById("liveBike");
  const liveCar = document.getElementById("liveCar");

  const finalBike = document.getElementById("finalBike");
  const finalCar = document.getElementById("finalCar");
  const previewVideo = document.getElementById("previewVideo");
  const downloadBtn = document.getElementById("downloadBtn");
  const resetBtn = document.getElementById("resetBtn");
  const errorMsg = document.getElementById("errorMsg");
  const errorResetBtn = document.getElementById("errorResetBtn");

  let selectedFile = null;
  let orientation = "horizontal";
  let model = "yolov8n.pt";
  let pollTimer = null;

  const pad3 = (n) => String(n).padStart(3, "0");

  // ---- File selection ----

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });

  ["dragenter", "dragover"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) setFile(e.target.files[0]);
  });

  function setFile(file) {
    selectedFile = file;
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    filePickLabel.textContent = `${file.name} · ${sizeMb} MB`;
    startBtn.disabled = false;
  }

  // ---- Settings toggles ----

  orientationToggle.addEventListener("click", (e) => {
    const btn = e.target.closest(".toggle__opt");
    if (!btn) return;
    orientation = btn.dataset.value;
    [...orientationToggle.children].forEach((c) => c.classList.toggle("is-active", c === btn));
  });

  modelToggle.addEventListener("click", (e) => {
    const btn = e.target.closest(".toggle__opt");
    if (!btn) return;
    model = btn.dataset.value;
    [...modelToggle.children].forEach((c) => c.classList.toggle("is-active", c === btn));
  });

  linePos.addEventListener("input", () => (linePosVal.textContent = `${linePos.value}%`));
  conf.addEventListener("input", () => (confVal.textContent = (conf.value / 100).toFixed(2)));

  // ---- Start ----

  startBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    const form = new FormData();
    form.append("video", selectedFile);
    form.append("orientation", orientation);
    form.append("model", model);
    form.append("line_pos", (linePos.value / 100).toFixed(2));
    form.append("conf", (conf.value / 100).toFixed(2));

    showPanel("progress");
    progressStatus.textContent = "Uploading…";
    progressFill.style.width = "0%";
    progressPct.textContent = "0%";
    liveBike.textContent = "0";
    liveCar.textContent = "0";

    try {
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      pollStatus(data.job_id);
    } catch (err) {
      showError(err.message);
    }
  });

  function pollStatus(jobId) {
    pollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/api/status/${jobId}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Status check failed");

        if (data.status === "error") {
          clearInterval(pollTimer);
          showError(data.error || "Processing failed.");
          return;
        }

        progressStatus.textContent =
          data.status === "queued" ? "Queued…" : "Detecting and tracking vehicles…";
        progressFill.style.width = `${data.progress}%`;
        progressPct.textContent = `${data.progress}%`;
        progressFrames.textContent = data.total_frames
          ? `frame ${data.frame_count} / ${data.total_frames}`
          : `frame ${data.frame_count}`;
        liveBike.textContent = data.counts.Bike;
        liveCar.textContent = data.counts.Car;

        if (data.status === "done") {
          clearInterval(pollTimer);
          finalBike.textContent = pad3(data.counts.Bike);
          finalCar.textContent = pad3(data.counts.Car);
          previewVideo.src = `/api/preview/${jobId}`;
          downloadBtn.href = `/api/download/${jobId}`;
          showPanel("results");
        }
      } catch (err) {
        clearInterval(pollTimer);
        showError(err.message);
      }
    }, 1200);
  }

  // ---- Panel switching ----

  function showPanel(name) {
    const map = { upload: uploadPanel, progress: progressPanel, results: resultsPanel, error: errorPanel };
    Object.values(map).forEach((p) => p.classList.add("is-hidden"));
    settingsPanel.classList.add("is-hidden");
    if (name === "upload") {
      uploadPanel.classList.remove("is-hidden");
      settingsPanel.classList.remove("is-hidden");
    } else {
      map[name].classList.remove("is-hidden");
    }
  }

  function showError(message) {
    errorMsg.textContent = message;
    showPanel("error");
  }

  function resetAll() {
    if (pollTimer) clearInterval(pollTimer);
    selectedFile = null;
    fileInput.value = "";
    filePickLabel.textContent = "";
    startBtn.disabled = true;
    showPanel("upload");
  }

  resetBtn.addEventListener("click", resetAll);
  errorResetBtn.addEventListener("click", resetAll);
})();
