(() => {
  "use strict";

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const previewWrap = document.getElementById("previewWrap");
  const previewImg = document.getElementById("previewImg");
  const scanSweep = document.getElementById("scanSweep");

  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeLabel = document.getElementById("analyzeLabel");
  const analyzeSpinner = document.getElementById("analyzeSpinner");
  const resetBtn = document.getElementById("resetBtn");

  const metaRow = document.getElementById("metaRow");
  const metaDims = document.getElementById("metaDims");
  const metaTime = document.getElementById("metaTime");

  const statusPill = document.getElementById("statusPill");
  const statusText = document.getElementById("statusText");

  const readoutEmpty = document.getElementById("readoutEmpty");
  const readoutContent = document.getElementById("readoutContent");
  const resultName = document.getElementById("resultName");
  const resultDesc = document.getElementById("resultDesc");
  const metersEl = document.getElementById("meters");

  const gaugeFill = document.getElementById("gaugeFill");
  const gaugeValue = document.getElementById("gaugeValue");
  const severityLevel = document.getElementById("severityLevel");

  const toast = document.getElementById("toast");

  const GAUGE_CIRCUMFERENCE = 188.5; // matches the SVG arc path length approximation
  const MAX_FILE_MB = 15;

  let currentFile = null;
  let toastTimer = null;

  // -------------------------------------------------------------
  // File selection (click, drag/drop, keyboard)
  // -------------------------------------------------------------
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files && files[0]) handleFile(files[0]);
  });

  resetBtn.addEventListener("click", resetAll);
  analyzeBtn.addEventListener("click", runAnalysis);

  function handleFile(file) {
    if (!file.type.startsWith("image/")) {
      showToast("Please upload an image file (JPG, PNG, or BMP).");
      return;
    }
    if (file.size > MAX_FILE_MB * 1024 * 1024) {
      showToast(`File too large — max ${MAX_FILE_MB}MB.`);
      return;
    }

    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      dropzoneEmpty.hidden = true;
      previewWrap.hidden = false;
      analyzeBtn.disabled = false;
      resetReadout();

      const img = new Image();
      img.onload = () => {
        metaDims.textContent = `${img.width}×${img.height}px`;
        metaRow.hidden = false;
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }

  function resetAll() {
    currentFile = null;
    fileInput.value = "";
    previewImg.src = "";
    dropzoneEmpty.hidden = false;
    previewWrap.hidden = true;
    analyzeBtn.disabled = true;
    resetBtn.hidden = true;
    metaRow.hidden = true;
    resetReadout();
    setStatus("SYSTEM READY", false);
  }

  function resetReadout() {
    readoutContent.hidden = true;
    readoutEmpty.hidden = false;
    metersEl.innerHTML = "";
    gaugeFill.style.strokeDashoffset = GAUGE_CIRCUMFERENCE;
  }

  // -------------------------------------------------------------
  // Analysis
  // -------------------------------------------------------------
  async function runAnalysis() {
    if (!currentFile) return;

    setBusy(true);
    setStatus("ANALYZING…", true);
    scanSweep.hidden = false;

    const formData = new FormData();
    formData.append("image", currentFile);

    const startedAt = performance.now();

    try {
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json();

      if (!res.ok || !data.ok) {
        throw new Error(data.error || "Analysis failed. Please try again.");
      }

      const clientMs = Math.round(performance.now() - startedAt);
      renderResult(data, clientMs);
      setStatus(data.demo_mode ? "READY · DEMO MODE" : "SYSTEM READY", false);
    } catch (err) {
      showToast(err.message || "Something went wrong contacting the server.");
      setStatus("ERROR", false, true);
    } finally {
      setBusy(false);
      scanSweep.hidden = true;
      resetBtn.hidden = false;
    }
  }

  function setBusy(isBusy) {
    analyzeBtn.disabled = isBusy;
    analyzeLabel.hidden = isBusy;
    analyzeSpinner.hidden = !isBusy;
  }

  function setStatus(text, busy, error = false) {
    statusText.textContent = text;
    statusPill.classList.toggle("busy", busy);
    statusPill.style.borderColor = error ? "var(--danger)" : "";
  }

  // -------------------------------------------------------------
  // Render
  // -------------------------------------------------------------
  function renderResult(data, clientMs) {
    const { prediction, probabilities, severity, meta } = data;

    readoutEmpty.hidden = true;
    readoutContent.hidden = false;

    resultName.textContent = `${prediction.display_name} — ${prediction.confidence.toFixed(1)}%`;
    resultDesc.textContent = prediction.description;

    // Meters, sorted highest confidence first
    metersEl.innerHTML = "";
    const sorted = [...probabilities].sort((a, b) => b.confidence - a.confidence);

    sorted.forEach((p, i) => {
      const isWinner = p.label === prediction.label;
      const row = document.createElement("div");
      row.className = "meter-row" + (isWinner ? " is-winner" : "");
      row.innerHTML = `
        <div class="meter-top">
          <span class="label">${p.display_name}</span>
          <span class="val">${p.confidence.toFixed(1)}%</span>
        </div>
        <div class="meter-track">
          <div class="meter-fill" style="width:0%"></div>
        </div>
      `;
      metersEl.appendChild(row);

      const fill = row.querySelector(".meter-fill");
      setTimeout(() => { fill.style.width = `${p.confidence}%`; }, 60 + i * 90);
    });

    // Severity gauge
    const level = severity.level || "none";
    const score = severity.score || 0;
    severityLevel.textContent = level === "none" ? "No tumor signal" : level;
    severityLevel.className = `severity-label level-${level}`;
    gaugeValue.textContent = level === "none" ? "—" : `${score.toFixed(0)} / 100`;

    const colorMap = {
      none: "var(--success)",
      low: "var(--success)",
      moderate: "var(--amber)",
      high: "var(--danger)",
    };
    gaugeFill.style.stroke = colorMap[level] || "var(--text-muted)";

    const offset = GAUGE_CIRCUMFERENCE - (GAUGE_CIRCUMFERENCE * Math.min(score, 100)) / 100;
    requestAnimationFrame(() => {
      gaugeFill.style.strokeDashoffset = level === "none" ? GAUGE_CIRCUMFERENCE : offset;
    });

    // Meta
    metaDims.textContent = meta.image_dims;
    metaTime.textContent = `${meta.inference_ms}ms server · ${clientMs}ms round-trip`;
    metaRow.hidden = false;
  }

  // -------------------------------------------------------------
  // Toast
  // -------------------------------------------------------------
  function showToast(message) {
    toast.textContent = message;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 4200);
  }
})();
