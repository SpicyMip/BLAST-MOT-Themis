import { api } from "./api.js";
import { Overlay } from "./overlay.js";
import { Panels } from "./panels.js";
import { Player } from "./player.js";
import { fmt, loadBundle, loadLabels, state } from "./state.js";

const $ = (selector) => document.querySelector(selector);

const video = $("#video");
const canvas = $("#overlay");
const overlay = new Overlay(canvas, video);
const player = new Player(video, onFrameChanged);

const panels = new Panels({
  onSelect: selectTrack,
  onSeekFrame: (frame) => player.seekToFrame(frame),
  onChanged: render,
  onNotify: notify,
});

let renderQueued = false;

function render() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    overlay.render();
  });
}

function onFrameChanged(frame) {
  state.frame = frame;
  followSelected();
  $("#scrub").value = String(frame);
  $("#frame-readout").textContent = `cuadro ${frame}`;
  $("#time-readout").textContent = `${fmt(frame / player.fps, 3)} s`;
  panels.refreshForFrame();
  render();
}

function selectTrack(trackId) {
  state.selectedId = state.selectedId === trackId ? null : trackId;
  followSelected();
  panels.refresh();
  render();
}

const MAX_ZOOM = 16;

/**
 * Re-centre the view on the selected track's detection at the current frame.
 *
 * Does nothing while follow is off, nothing is selected, or the track has no
 * detection on this frame — in that last case the view holds its last position
 * rather than snapping to the frame centre, so a fragment that blinks out
 * behind dust does not throw the viewport around.
 */
function followSelected() {
  if (!state.followSelected || state.selectedId === null) return;
  const track = state.tracksById.get(state.selectedId);
  if (!track) return;
  const detection = track.detections.find(
    (d) => d.f - track.frameOffset === state.frame
  );
  if (!detection) return;
  state.focusX = detection.x;
  state.focusY = detection.y;
  overlay.applyView();
}

/**
 * Change the zoom level, optionally holding a screen point fixed.
 *
 * While following, the anchor is ignored: the tracked fragment stays centred,
 * which is the whole point of the mode.
 */
function setZoom(zoom, anchor = null) {
  const next = Math.min(MAX_ZOOM, Math.max(1, zoom));
  if (anchor && !state.followSelected) {
    const [sx, sy] = overlay.toSource(anchor.x, anchor.y);
    state.zoom = next;
    overlay.applyView();
    state.focusX = sx - (anchor.x - overlay.hostWidth / 2) / overlay.scale;
    state.focusY = sy - (anchor.y - overlay.hostHeight / 2) / overlay.scale;
  } else {
    state.zoom = next;
  }
  if (next === 1 && !state.followSelected) {
    state.focusX = null;
    state.focusY = null;
  }
  overlay.applyView();
  syncViewControls();
  render();
}

function setFollow(enabled) {
  state.followSelected = enabled;
  if (enabled) followSelected();
  syncViewControls();
  overlay.applyView();
  render();
}

function resetView() {
  state.zoom = 1;
  state.focusX = null;
  state.focusY = null;
  overlay.applyView();
  syncViewControls();
  render();
}

function syncViewControls() {
  const zoomOut = $("#zoom-out");
  if (zoomOut) zoomOut.textContent = `${fmt(state.zoom, 1)}×`;
  const follow = $("#follow-selected");
  if (follow) follow.checked = state.followSelected;
  const viewport = $("#viewport");
  if (viewport) viewport.classList.toggle("zoomed", state.zoom > 1);
}

/** Muestra un mensaje sobre el video, con un botón opcional para reintentar. */
function showHint(message, retry = null) {
  const hint = $("#stage-hint");
  hint.hidden = false;
  hint.replaceChildren(document.createTextNode(message));
  if (retry) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn";
    button.textContent = "Reintentar";
    button.addEventListener("click", retry);
    hint.appendChild(button);
  }
}

/** Aviso breve abajo a la izquierda; los errores quedan hasta que se cierran. */
let toastTimer = null;
function notify(message, kind = "ok") {
  const toast = $("#toast");
  clearTimeout(toastTimer);
  toast.className = `toast ${kind}`;
  const close = document.createElement("button");
  close.type = "button";
  close.className = "btn ghost";
  close.textContent = "Cerrar";
  close.addEventListener("click", () => (toast.hidden = true));
  toast.replaceChildren(document.createTextNode(message), close);
  toast.hidden = false;
  if (kind !== "error") toastTimer = setTimeout(() => (toast.hidden = true), 6000);
}

async function loadRun(runId) {
  showHint(`Cargando ${runId}…`);

  const [bundle, labels] = await Promise.all([
    api.getRun(runId),
    api.getLabels(runId),
  ]);
  loadBundle(runId, bundle);
  loadLabels(labels);

  renderWarnings(bundle.warnings || [], bundle.georef, bundle.extrapolation);
  const anchoredRun = !!(bundle.extrapolation && bundle.extrapolation.origin_mode === "anchored");
  $("#show-anchored-row").hidden = !anchoredRun;
  $("#show-truth-row").hidden = !bundle.tracks.some((t) => t.truth);
  $("#show-origin-zone-row").hidden = !(anchoredRun && state.originZone);
  overlay.setSource(bundle.video.width, bundle.video.height);

  await player.load(
    api.videoUrl(runId),
    bundle.playback.effective_fps || bundle.video.fps,
    bundle.video.n_frames
  );

  const scrub = $("#scrub");
  scrub.max = String(Math.max(player.frameCount - 1, 0));
  scrub.value = String(state.firstFrame);
  player.seekToFrame(state.firstFrame);

  resetView();
  overlay.resize();
  panels.refresh();
  panels.setProgress({
    n_tracks: bundle.tracks.length,
    n_labeled: labels.filter((r) => r.label !== "unlabeled").length,
    n_correct: labels.filter((r) => r.label === "correct").length,
    n_incorrect: labels.filter((r) => r.label === "incorrect").length,
  });
  panels.refreshConfusion();

  $("#stage-hint").hidden = true;
  render();
}

function renderWarnings(warnings, georef, extrapolation) {
  const host = $("#warnings");
  const lines = warnings.map((w) => `<p>Aviso: ${w}</p>`);
  host.hidden = lines.length === 0;
  host.innerHTML = lines.join("");
}

function bindTransport() {
  $("#play").addEventListener("click", () => {
    $("#play").textContent = player.togglePlay() ? "Pausar" : "Reproducir";
  });
  video.addEventListener("play", () => ($("#play").textContent = "Pausar"));
  video.addEventListener("pause", () => ($("#play").textContent = "Reproducir"));

  $("#prev-frame").addEventListener("click", () => player.step(-1));
  $("#next-frame").addEventListener("click", () => player.step(1));
  $("#scrub").addEventListener("input", (event) => {
    video.pause();
    player.seekToFrame(Number(event.target.value));
  });
  $("#speed").addEventListener("change", (event) =>
    player.setSpeed(Number(event.target.value))
  );
}

function bindRenderControls() {
  document.querySelectorAll("[data-class]").forEach((input) => {
    input.addEventListener("change", () => {
      const name = input.dataset.class;
      if (input.checked) state.visibleClasses.add(name);
      else state.visibleClasses.delete(name);
      panels.refresh();
      render();
    });
  });

  document.querySelectorAll("[name=tail-mode]").forEach((input) => {
    input.addEventListener("change", () => {
      state.tailMode = input.value;
      render();
    });
  });
  $("#tail-frames").addEventListener("input", (event) => {
    state.tailFrames = Math.max(1, Number(event.target.value) || 1);
    render();
  });

  $("#opacity").addEventListener("input", (event) => {
    state.opacity = Number(event.target.value);
    $("#opacity-out").textContent = fmt(state.opacity, 2);
    render();
  });

  const toggles = {
    "#show-boxes": "showBoxes",
    "#show-smoothed": "showSmoothed",
    "#show-extrapolation": "showExtrapolation",
    "#show-monte-carlo": "showMonteCarlo",
    "#show-impact": "showImpact",
    "#show-anchored": "showAnchored",
    "#show-origin-zone": "showOriginZone",
    "#show-truth": "showTruth",
    "#show-ids": "showIds",
    "#isolate": "isolate",
  };
  for (const [selector, key] of Object.entries(toggles)) {
    $(selector).addEventListener("change", (event) => {
      state[key] = event.target.checked;
      render();
    });
  }

  $("#zoom-in-btn").addEventListener("click", () => setZoom(state.zoom * 1.5));
  $("#zoom-out-btn").addEventListener("click", () => setZoom(state.zoom / 1.5));
  $("#zoom-reset").addEventListener("click", resetView);
  $("#follow-selected").addEventListener("change", (event) =>
    setFollow(event.target.checked)
  );
  syncViewControls();
}

function bindCanvas() {
  let drag = null;

  canvas.addEventListener("click", (event) => {
    if (drag && drag.moved) return;
    const rect = canvas.getBoundingClientRect();
    const hit = overlay.hitTest(event.clientX - rect.left, event.clientY - rect.top);
    if (hit !== null) selectTrack(hit);
    else if (state.selectedId !== null) selectTrack(state.selectedId);
  });

  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const factor = Math.exp(-event.deltaY * 0.0015);
    setZoom(state.zoom * factor, {
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
    });
  }, { passive: false });

  canvas.addEventListener("pointerdown", (event) => {
    if (state.zoom <= 1) return;
    drag = { x: event.clientX, y: event.clientY, moved: false };
    canvas.setPointerCapture(event.pointerId);
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;

    // Dragging is a deliberate override: hand-panning while locked would fight
    // the follow on the very next frame.
    if (state.followSelected) setFollow(false);
    drag.moved = true;
    drag.x = event.clientX;
    drag.y = event.clientY;
    state.focusX = overlay.focusX - dx / overlay.scale;
    state.focusY = overlay.focusY - dy / overlay.scale;
    overlay.applyView();
    render();
  });

  const endDrag = (event) => {
    if (!drag) return;
    if (canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
    setTimeout(() => { drag = null; }, 0);
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  const observer = new ResizeObserver(() => {
    overlay.resize();
    render();
  });
  observer.observe(canvas.parentElement);
  video.addEventListener("loadedmetadata", () => {
    overlay.resize();
    render();
  });
}

function bindKeyboard() {
  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target;
    const tag = target.tagName;
    const type = target.type;
    const typing = tag === "TEXTAREA" || tag === "SELECT" ||
      (tag === "INPUT" && !["checkbox", "radio", "range", "button"].includes(type));
    if (typing) return;

    // Espacio y Enter activan el botón, el resumen o la casilla con foco.
    const activates = tag === "BUTTON" || tag === "SUMMARY" ||
      (tag === "INPUT" && ["checkbox", "radio"].includes(type));
    // Las flechas mueven el control deslizante cuando tiene el foco.
    const onSlider = tag === "INPUT" && type === "range";

    const step = event.shiftKey ? 10 : 1;
    switch (event.key) {
      case " ":
        if (activates) return;
        event.preventDefault();
        $("#play").click();
        break;
      case "ArrowLeft": if (onSlider) return; event.preventDefault(); player.step(-step); break;
      case "ArrowRight": if (onSlider) return; event.preventDefault(); player.step(step); break;
      case "c": case "C": panels.applyLabel("correct"); break;
      case "x": case "X": panels.applyLabel("incorrect"); break;
      case "u": case "U": panels.applyLabel("unlabeled"); break;
      case "n": case "N": panels.cycleSelection(1); break;
      case "p": case "P": panels.cycleSelection(-1); break;
      case "i": case "I":
        $("#isolate").checked = !$("#isolate").checked;
        $("#isolate").dispatchEvent(new Event("change"));
        break;
      case "f": case "F": {
        const track = state.tracksById.get(state.selectedId);
        if (track) player.seekToFrame(track.firstFrameIdx);
        break;
      }
      case "+": case "=":
        event.preventDefault();
        setZoom(state.zoom * 1.5);
        break;
      case "-": case "_":
        event.preventDefault();
        setZoom(state.zoom / 1.5);
        break;
      case "0":
        event.preventDefault();
        resetView();
        break;
      case "l": case "L":
        setFollow(!state.followSelected);
        break;
      case "Escape": {
        const openMenu = document.querySelector("details.menu[open]");
        if (openMenu) {
          openMenu.open = false;
          openMenu.querySelector("summary").focus();
        } else if (!$("#help").open) {
          state.selectedId = null;
          panels.refresh();
          render();
        }
        break;
      }
      default: break;
    }
  });
}

/** Descarga la exportación; si el servidor falla, lo dice en pantalla en vez de navegar. */
async function downloadExport(format) {
  const names = { xlsx: "Excel", csv: "CSV", json: "JSON" };
  document.querySelector("#export-menu").open = false;
  try {
    const response = await fetch(api.exportUrl(state.runId, format));
    if (!response.ok) {
      let detail = response.statusText;
      try { detail = (await response.json()).detail || detail; } catch (error) { /* sin cuerpo JSON */ }
      throw new Error(detail);
    }
    const blob = await response.blob();
    const match = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") || "");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = match ? match[1] : `auditoria_${state.runId}.${format}`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    notify(`Se descargó ${link.download}.`, "ok");
  } catch (error) {
    notify(`No se pudo exportar a ${names[format]}: ${error.message}`, "error");
  }
}

function applyTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("#theme-toggle").setAttribute("aria-checked", String(dark));
}

function bindChrome() {
  $("#export-xlsx").addEventListener("click", () => downloadExport("xlsx"));
  $("#export-csv").addEventListener("click", () => downloadExport("csv"));
  $("#export-json").addEventListener("click", () => downloadExport("json"));
  $("#help-toggle").addEventListener("click", () => $("#help").showModal());
  $("#run-select").addEventListener("change", (event) => {
    const runId = event.target.value;
    loadRun(runId).catch((error) =>
      showHint(`No se pudo cargar la corrida: ${error.message}`, () => loadRun(runId)));
  });

  applyTheme(document.documentElement.dataset.theme === "dark");
  $("#theme-toggle").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme !== "dark";
    applyTheme(dark);
    try { localStorage.setItem("audit-theme", dark ? "dark" : "light"); } catch (error) { /* sin almacenamiento */ }
  });

  // Un menú abierto se cierra al hacer clic fuera de él.
  document.addEventListener("click", (event) => {
    document.querySelectorAll("details.menu[open]").forEach((menu) => {
      if (!menu.contains(event.target)) menu.open = false;
    });
  });
}

function option(value, label) {
  const item = document.createElement("option");
  item.value = value;
  item.textContent = label;
  return item;
}

async function loadVideoChoices() {
  const select = $("#evaluation-video");
  const videos = await api.listVideos();
  select.replaceChildren(...videos.map((video) => option(
    video.video_id, `${video.video_id} · ${video.kind} · ${video.filename}`
  )));
  select.disabled = videos.length === 0;
  if (!videos.length) {
    select.append(option("", "No hay videos compatibles"));
    $("#evaluation-sample").replaceChildren(option("", "Sin muestras"));
    $("#evaluation-sample").disabled = true;
    $("#evaluation-submit").disabled = true;
    $("#evaluation-status").textContent = "Agrega un video compatible a datos/raw/<id>/ o datos/blasts/<id>/preprocessed/.";
    return;
  }
  await loadSampleChoices(select.value);
}

async function loadSampleChoices(videoId) {
  const select = $("#evaluation-sample");
  const status = $("#evaluation-status");
  try {
    const samples = await api.listSamples(videoId);
    select.replaceChildren(...samples.map((sample) => option(
      sample.sample_id, `${sample.sample_id} · ${sample.filename}`
    )));
    select.disabled = samples.length === 0;
    $("#evaluation-submit").disabled = samples.length === 0;
    if (!samples.length) {
      select.append(option("", "No hay muestras MOT"));
      status.textContent = "Agrega archivos .txt MOT a datos/blasts/<id>/tracks/.";
    } else {
      status.textContent = "";
    }
  } catch (error) {
    select.replaceChildren(option("", "No se pudieron cargar las muestras"));
    select.disabled = true;
    $("#evaluation-submit").disabled = true;
    status.textContent = error.message;
  }
}

async function refreshRuns(selectedRunId = null) {
  const runs = await api.listRuns();
  const select = $("#run-select");
  select.replaceChildren(...runs.map((run) => {
    const videoName = run.video_id || run.video_name || "Video sin nombre";
    const sample = run.blind ? "corrida ciega" : (run.sample_id || run.run_id);
    const algorithm = run.algorithm && run.algorithm !== sample ? ` · ${run.algorithm}` : "";
    return option(run.run_id, `${videoName} · ${sample}${algorithm} · ${run.n_tracks} trayectorias`);
  }));
  if (!runs.length) {
    select.append(option("", "Sin evaluaciones disponibles"));
    select.disabled = true;
    return runs;
  }
  select.disabled = false;
  const target = selectedRunId || state.runId;
  select.value = runs.some((run) => run.run_id === target) ? target : runs[0].run_id;
  return runs;
}

function wait(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

async function trackEvaluation(job) {
  const status = $("#evaluation-status");
  while (true) {
    await wait(1200);
    const current = await api.getEvaluation(job.job_id);
    status.textContent = current.message;
    if (current.status === "failed") throw new Error(current.message);
    if (current.status === "succeeded") {
      await refreshRuns(current.run_id);
      await loadRun(current.run_id);
      $("#evaluation-menu").open = false;
      notify(`Terminó la evaluación de ${current.run_id}.`);
      return;
    }
  }
}

function bindEvaluationForm() {
  $("#evaluation-video").addEventListener("change", (event) => {
    loadSampleChoices(event.target.value);
  });
  $("#evaluation-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const submit = $("#evaluation-submit");
    const status = $("#evaluation-status");
    submit.disabled = true;
    status.textContent = "Validando video y muestra…";
    try {
      const seedText = $("#evaluation-seed").value.trim();
      const job = await api.startEvaluation({
        video_id: $("#evaluation-video").value,
        sample_id: $("#evaluation-sample").value,
        algorithm: $("#evaluation-algorithm").value.trim(),
        min_track_length: Number($("#evaluation-min-length").value),
        frame_offset: Number($("#evaluation-frame-offset").value),
        seed: seedText ? Number(seedText) : null,
        with_estimators: $("#evaluation-estimators").checked,
      });
      status.textContent = job.message;
      await trackEvaluation(job);
    } catch (error) {
      status.textContent = error.message;
      notify(`No se pudo completar la evaluación: ${error.message}`, "error");
    } finally {
      submit.disabled = $("#evaluation-sample").disabled;
    }
  });
}

async function boot() {
  bindTransport();
  bindRenderControls();
  bindCanvas();
  bindKeyboard();
  bindChrome();
  bindEvaluationForm();

  const [runs] = await Promise.all([refreshRuns(), loadVideoChoices()]);
  if (!runs.length) {
    showHint("Elige un video y una muestra en «Nueva evaluación» para ejecutar el evaluador.");
    return;
  }
  await loadRun($("#run-select").value);
}

function start() {
  boot().catch((error) => showHint(`No se pudo iniciar: ${error.message}`, start));
}
start();
