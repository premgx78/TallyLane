(() => {
  const LINE_COLORS = ["#ffd400", "#ff2ec4", "#00e5ff", "#ff8c42", "#7cffb2", "#c792ff", "#ff6f91", "#4d9dff"];

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const filePickLabel = document.getElementById("filePickLabel");
  const startBtn = document.getElementById("startBtn");

  const sourceVideo = document.getElementById("sourceVideo");
  const canvas = document.getElementById("frameCanvas");
  const ctx = canvas.getContext("2d");
  const canvasWrap = document.getElementById("canvasWrap");
  const linesHint = document.getElementById("linesHint");
  const linesListEl = document.getElementById("linesList");
  const undoLineBtn = document.getElementById("undoLineBtn");
  const clearLinesBtn = document.getElementById("clearLinesBtn");

  const modelToggle = document.getElementById("modelToggle");
  const conf = document.getElementById("conf");
  const confVal = document.getElementById("confVal");

  const uploadPanel = document.getElementById("uploadPanel");
  const linesPanel = document.getElementById("linesPanel");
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
  const byLineEl = document.getElementById("byLine");
  const previewVideo = document.getElementById("previewVideo");
  const downloadBtn = document.getElementById("downloadBtn");
  const resetBtn = document.getElementById("resetBtn");
  const errorMsg = document.getElementById("errorMsg");
  const errorResetBtn = document.getElementById("errorResetBtn");

  let selectedFile = null;
  let objectUrl = null;
  let frameReady = false;
  let baseImageData = null;
  let lines = [];          // {label, p1:[x,y], p2:[x,y], color}
  let pendingPoint = null; // [x,y] while drawing a line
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
    filePickLabel.textContent = `${file.name} · ${sizeMb} MB · extracting a frame…`;

    frameReady = false;
    lines = [];
    pendingPoint = null;
    renderLineChips();
    updateStartEnabled();

    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    sourceVideo.src = objectUrl;
  }

  sourceVideo.addEventListener("loadedmetadata", () => {
    canvas.width = sourceVideo.videoWidth;
    canvas.height = sourceVideo.videoHeight;
    const seekTo = Math.min(0.3, (sourceVideo.duration || 1) / 2);
    sourceVideo.currentTime = seekTo;
  });

  sourceVideo.addEventListener("seeked", () => {
    captureFrame();
  });

  sourceVideo.addEventListener("error", () => {
    filePickLabel.textContent = "Couldn't read that video file — try a different one.";
  });

  function waitPainted() {
    // Some browsers (notably Safari) fire "seeked" before the decoded
    // frame is actually available to drawImage. A couple of animation
    // frames is enough for it to catch up.
    return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  }

  function isLikelyBlank(imageData) {
    const data = imageData.data;
    const samples = 200;
    const step = Math.max(4, Math.floor(data.length / 4 / samples) * 4);
    let first = null;
    for (let i = 0; i < data.length; i += step) {
      const px = [data[i], data[i + 1], data[i + 2]];
      if (first === null) {
        first = px;
        continue;
      }
      if (Math.abs(px[0] - first[0]) > 6 || Math.abs(px[1] - first[1]) > 6 || Math.abs(px[2] - first[2]) > 6) {
        return false;
      }
    }
    return true;
  }

  async function captureFrame() {
    await waitPainted();
    ctx.drawImage(sourceVideo, 0, 0, canvas.width, canvas.height);
    let data = ctx.getImageData(0, 0, canvas.width, canvas.height);

    if (isLikelyBlank(data)) {
      // Fallback: seeking gave us nothing decoded yet. Briefly play the
      // video (muted, so autoplay is allowed) and grab a frame from live
      // playback instead, which is far more reliably decoded.
      try {
        sourceVideo.muted = true;
        await sourceVideo.play();
        await new Promise((r) => setTimeout(r, 200));
        sourceVideo.pause();
      } catch (e) {
        // Autoplay blocked or similar — fall through and use whatever we have.
      }
      await waitPainted();
      ctx.drawImage(sourceVideo, 0, 0, canvas.width, canvas.height);
      data = ctx.getImageData(0, 0, canvas.width, canvas.height);
    }

    baseImageData = data;
    frameReady = true;
    filePickLabel.textContent = `${selectedFile.name} · ${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB`;
    linesPanel.classList.remove("is-hidden");
    settingsPanel.classList.remove("is-hidden");
    redraw();
  }

  // ---- Canvas line drawing ----

  function canvasPointFromEvent(e) {
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return [Math.round((clientX - rect.left) * scaleX), Math.round((clientY - rect.top) * scaleY)];
  }

  canvas.addEventListener("click", (e) => {
    if (!frameReady) return;
    const point = canvasPointFromEvent(e);

    if (!pendingPoint) {
      pendingPoint = point;
      linesHint.textContent = "Click the other end of this line.";
    } else {
      const color = LINE_COLORS[lines.length % LINE_COLORS.length];
      lines.push({ label: `Line ${lines.length + 1}`, p1: pendingPoint, p2: point, color });
      pendingPoint = null;
      linesHint.textContent = "Click a point to start another line.";
      renderLineChips();
      updateStartEnabled();
    }
    redraw();
  });

  function redraw() {
    if (!baseImageData) return;
    ctx.putImageData(baseImageData, 0, 0);

    const lineWidth = Math.max(2, canvas.width / 220);
    lines.forEach((line, i) => {
      ctx.strokeStyle = line.color;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      ctx.moveTo(line.p1[0], line.p1[1]);
      ctx.lineTo(line.p2[0], line.p2[1]);
      ctx.stroke();

      [line.p1, line.p2].forEach((pt) => {
        ctx.fillStyle = line.color;
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], lineWidth * 1.4, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.font = `${Math.max(14, canvas.width / 32)}px Inter, sans-serif`;
      ctx.fillStyle = line.color;
      ctx.strokeStyle = "rgba(0,0,0,0.65)";
      ctx.lineWidth = 3;
      const tx = line.p1[0] + 8;
      const ty = line.p1[1] - 8;
      ctx.strokeText(line.label, tx, ty);
      ctx.fillText(line.label, tx, ty);
    });

    if (pendingPoint) {
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(pendingPoint[0], pendingPoint[1], lineWidth * 1.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function renderLineChips() {
    linesListEl.innerHTML = "";
    lines.forEach((line, i) => {
      const chip = document.createElement("div");
      chip.className = "line-chip";

      const swatch = document.createElement("span");
      swatch.className = "line-chip__swatch";
      swatch.style.background = line.color;

      const label = document.createElement("input");
      label.className = "line-chip__label";
      label.value = line.label;
      label.maxLength = 40;
      label.addEventListener("input", () => {
        lines[i].label = label.value || `Line ${i + 1}`;
        redraw();
      });

      chip.appendChild(swatch);
      chip.appendChild(label);
      linesListEl.appendChild(chip);
    });
  }

  undoLineBtn.addEventListener("click", () => {
    if (pendingPoint) {
      pendingPoint = null;
      linesHint.textContent = "Click a point to start a line.";
    } else {
      lines.pop();
      linesHint.textContent = lines.length
        ? "Click a point to start another line."
        : "Click a point to start a line.";
    }
    renderLineChips();
    updateStartEnabled();
    redraw();
  });

  clearLinesBtn.addEventListener("click", () => {
    lines = [];
    pendingPoint = null;
    linesHint.textContent = "Click a point to start a line.";
    renderLineChips();
    updateStartEnabled();
    redraw();
  });

  function updateStartEnabled() {
    startBtn.disabled = !(selectedFile && frameReady && lines.length > 0);
  }

  // ---- Settings ----

  modelToggle.addEventListener("click", (e) => {
    const btn = e.target.closest(".toggle__opt");
    if (!btn) return;
    model = btn.dataset.value;
    [...modelToggle.children].forEach((c) => c.classList.toggle("is-active", c === btn));
  });

  conf.addEventListener("input", () => (confVal.textContent = (conf.value / 100).toFixed(2)));

  // ---- Start ----

  startBtn.addEventListener("click", async () => {
    if (!selectedFile || lines.length === 0) return;

    const form = new FormData();
    form.append("video", selectedFile);
    form.append("model", model);
    form.append("conf", (conf.value / 100).toFixed(2));
    form.append("lines", JSON.stringify(lines.map((l) => ({ label: l.label, p1: l.p1, p2: l.p2 }))));

    showStage("progress");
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
          renderByLine(data.by_line, data.line_labels);
          previewVideo.src = `/api/preview/${jobId}`;
          downloadBtn.href = `/api/download/${jobId}`;
          showStage("results");
        }
      } catch (err) {
        clearInterval(pollTimer);
        showError(err.message);
      }
    }, 1200);
  }

  function renderByLine(byLine, lineLabels) {
    byLineEl.innerHTML = "";
    if (!byLine) return;
    const ids = Object.keys(byLine).sort(
      (a, b) => parseInt(a.replace("line", ""), 10) - parseInt(b.replace("line", ""), 10)
    );
    ids.forEach((id, i) => {
      const counts = byLine[id];
      const row = document.createElement("div");
      row.className = "by-line__row";
      const color = LINE_COLORS[i % LINE_COLORS.length];
      row.innerHTML = `
        <span class="by-line__name">
          <span class="by-line__swatch" style="background:${color}"></span>
          ${lineLabels && lineLabels[id] ? lineLabels[id] : id}
        </span>
        <span class="by-line__nums"><b>${counts.Bike}</b> bikes · <em>${counts.Car}</em> cars</span>
      `;
      byLineEl.appendChild(row);
    });
  }

  // ---- Stage switching ----

  function showStage(stage) {
    uploadPanel.classList.add("is-hidden");
    linesPanel.classList.add("is-hidden");
    settingsPanel.classList.add("is-hidden");
    progressPanel.classList.add("is-hidden");
    resultsPanel.classList.add("is-hidden");
    errorPanel.classList.add("is-hidden");

    if (stage === "setup") {
      uploadPanel.classList.remove("is-hidden");
      if (frameReady) {
        linesPanel.classList.remove("is-hidden");
        settingsPanel.classList.remove("is-hidden");
      }
    } else if (stage === "progress") {
      progressPanel.classList.remove("is-hidden");
    } else if (stage === "results") {
      resultsPanel.classList.remove("is-hidden");
    } else if (stage === "error") {
      errorPanel.classList.remove("is-hidden");
    }
  }

  function showError(message) {
    errorMsg.textContent = message;
    showStage("error");
  }

  function resetAll() {
    if (pollTimer) clearInterval(pollTimer);
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    selectedFile = null;
    frameReady = false;
    baseImageData = null;
    lines = [];
    pendingPoint = null;
    fileInput.value = "";
    filePickLabel.textContent = "";
    linesHint.textContent = "Click a point to start a line.";
    renderLineChips();
    startBtn.disabled = true;
    showStage("setup");
  }

  resetBtn.addEventListener("click", resetAll);
  errorResetBtn.addEventListener("click", resetAll);
})();