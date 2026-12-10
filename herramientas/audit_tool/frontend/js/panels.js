import { api } from "./api.js";
import {
  CLASS_LABELS,
  HUMAN_LABELS,
  M1_LABELS,
  TAG_PRESETS,
  fmt,
  isDisagreement,
  labelOf,
  state,
} from "./state.js";

const $ = (selector) => document.querySelector(selector);
const MAX_RENDERED_ROWS = 400;
const M1_LEVEL = { valid: "good", false_alarm: "bad", id_switch: "bad" };

/**
 * Controlador del panel lateral: lista de trayectorias, detalle y veredicto.
 */
export class Panels {
  /**
   * @param {{onSelect: Function, onSeekFrame: Function, onChanged: Function,
   *          onNotify: Function}} handlers
   *   Avisos hacia main.js: elegir una trayectoria, saltar a un cuadro, cambiar
   *   algo que afecta al dibujo, y mostrar un mensaje a la persona.
   */
  constructor(handlers) {
    this.handlers = handlers;
    this.filtered = [];
    this.detailsOpen = false;
    this._buildEmptyState();
    this._bindLabelBar();
    this._bindFilters();
    this._bindList();
    this._renderTagPresets();
  }

  /** Reconstruye el panel cuando cambia la corrida o las etiquetas. */
  refresh() {
    this._applyFilters();
    this._renderList();
    this._renderDetail();
    this._renderAnnotation();
    this._renderCounts();
    this._renderBlindMode();
  }

  /** En una corrida ciega no queda nada que adelante el juicio de los módulos. */
  _renderBlindMode() {
    const blind = Boolean(state.bundle && state.bundle.blind);
    const option = document.querySelector('#label-filter option[value="disagree"]');
    option.hidden = blind;
    option.disabled = blind;
    $("#min-frames-hint").hidden = blind;
    if (blind && state.labelFilter === "disagree") {
      state.labelFilter = "all";
      $("#label-filter").value = "all";
    }
  }

  /** Actualiza solo lo que depende del cuadro actual. */
  refreshForFrame() {
    if (state.onlyActive) {
      this._applyFilters();
      this._renderList();
    }
    this._renderDetail();
  }

  /**
   * Mueve la selección por la lista filtrada.
   *
   * @param {number} delta Filas a avanzar, con signo.
   */
  cycleSelection(delta) {
    if (!this.filtered.length) return;
    const current = this.filtered.findIndex((t) => t.track_id === state.selectedId);
    const next = current < 0
      ? (delta > 0 ? 0 : this.filtered.length - 1)
      : (current + delta + this.filtered.length) % this.filtered.length;
    this.handlers.onSelect(this.filtered[next].track_id);
  }

  /** Pide y muestra el resumen de acuerdo entre la persona y M2. */
  async refreshConfusion() {
    const host = $("#confusion");
    const section = document.querySelector(".agreement");
    if (!state.runId) return;
    if (state.bundle && state.bundle.blind) {
      section.hidden = true;
      return;
    }
    section.hidden = false;
    try {
      const summary = await api.getConfusion(state.runId);
      const decided =
        summary.true_positive + summary.false_positive +
        summary.true_negative + summary.false_negative;
      const agreement = decided
        ? `${fmt(((summary.true_positive + summary.true_negative) / decided) * 100, 1)} %`
        : "sin datos todavía";
      host.innerHTML =
        `M2 válida y la das por correcta: <b>${summary.true_positive}</b><br>` +
        `M2 válida y la das por incorrecta: <b>${summary.false_positive}</b><br>` +
        `M2 mala y la das por incorrecta: <b>${summary.true_negative}</b><br>` +
        `M2 mala y la das por correcta: <b>${summary.false_negative}</b><br>` +
        `M2 dudosa: <b>${summary.ambiguous_correct + summary.ambiguous_incorrect}</b><br>` +
        `Coincidencia en las que M2 se comprometió: <b>${agreement}</b>`;
    } catch (error) {
      host.textContent = `No se pudo calcular el acuerdo: ${error.message}`;
    }
  }

  /**
   * Guarda el veredicto de la trayectoria elegida, con sus etiquetas y notas.
   *
   * @param {string} label correct, incorrect o unlabeled.
   */
  async applyLabel(label) {
    if (state.selectedId === null) return;
    const trackId = state.selectedId;
    const payload = {
      label,
      tags: this._collectTags(),
      notes: $("#notes").value,
      labeled_by: "local",
    };
    this._setStatus("Guardando…");
    try {
      const response = await api.putLabel(state.runId, trackId, payload);
      if (response.record) state.labels.set(trackId, response.record);
      else state.labels.delete(trackId);
      this._renderProgress(response.progress);
    } catch (error) {
      this._setStatus("");
      this.handlers.onNotify(`No se pudo guardar el veredicto: ${error.message}`, "error");
      return;
    }
    this.refresh();
    this.refreshConfusion();
    this.handlers.onChanged();
    // refresh() limpia la línea de estado, así que el aviso va al final.
    this._setStatus("Guardado");
  }

  /** Guarda notas y etiquetas sin cambiar el veredicto actual. */
  _saveAnnotations() {
    if (state.selectedId === null) return;
    return this.applyLabel(labelOf(state.selectedId));
  }

  _setStatus(text) {
    $("#save-status").textContent = text;
  }

  _buildEmptyState() {
    this.emptyEl = document.createElement("div");
    this.emptyEl.className = "empty-list";
    this.emptyEl.hidden = true;
    this.emptyEl.innerHTML =
      "<p>Ninguna trayectoria coincide con los filtros.</p>" +
      '<button type="button" class="btn" id="clear-filters">Quitar los filtros</button>';
    $("#track-list").after(this.emptyEl);
    this.emptyEl.querySelector("button").addEventListener("click", () => this._clearFilters());
  }

  _clearFilters() {
    state.search = "";
    state.labelFilter = "all";
    state.onlyActive = false;
    state.minFrames = 1;
    $("#search").value = "";
    $("#label-filter").value = "all";
    $("#only-active").checked = false;
    $("#min-frames").value = "1";
    document.querySelectorAll("[data-class]").forEach((input) => {
      input.checked = true;
      state.visibleClasses.add(input.dataset.class);
    });
    this.refresh();
    this.handlers.onChanged();
  }

  _bindLabelBar() {
    $("#mark-correct").addEventListener("click", () => this.applyLabel("correct"));
    $("#mark-incorrect").addEventListener("click", () => this.applyLabel("incorrect"));
    $("#mark-unlabeled").addEventListener("click", () => this.applyLabel("unlabeled"));
    $("#notes").addEventListener("change", () => this._saveAnnotations());
    $("#tags").addEventListener("change", () => this._saveAnnotations());
  }

  _bindFilters() {
    $("#search").addEventListener("input", (event) => {
      state.search = event.target.value.trim();
      this.refresh();
    });
    $("#label-filter").addEventListener("change", (event) => {
      state.labelFilter = event.target.value;
      this.refresh();
    });
    $("#only-active").addEventListener("change", (event) => {
      state.onlyActive = event.target.checked;
      this.refresh();
    });
    $("#min-frames").addEventListener("input", (event) => {
      state.minFrames = Math.max(1, Number(event.target.value) || 1);
      this.refresh();
    });
  }

  _bindList() {
    $("#track-list").addEventListener("keydown", (event) => {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        this.cycleSelection(1);
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        this.cycleSelection(-1);
      } else if (event.key === "Home" && this.filtered.length) {
        event.preventDefault();
        this.handlers.onSelect(this.filtered[0].track_id);
      } else if (event.key === "End" && this.filtered.length) {
        event.preventDefault();
        this.handlers.onSelect(this.filtered[this.filtered.length - 1].track_id);
      }
    });
  }

  _renderTagPresets() {
    const host = $("#tag-presets");
    host.innerHTML = "";
    for (const preset of TAG_PRESETS) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "tag-chip";
      chip.dataset.value = preset.value;
      chip.textContent = preset.label;
      chip.setAttribute("aria-pressed", "false");
      chip.addEventListener("click", () => {
        chip.setAttribute(
          "aria-pressed",
          chip.getAttribute("aria-pressed") === "true" ? "false" : "true"
        );
        this._saveAnnotations();
      });
      host.appendChild(chip);
    }
  }

  _collectTags() {
    const chosen = [...document.querySelectorAll("#tag-presets [aria-pressed=true]")]
      .map((chip) => chip.dataset.value);
    const custom = $("#tags").value.split(",").map((t) => t.trim()).filter(Boolean);
    return [...new Set([...chosen, ...custom])];
  }

  _applyFilters() {
    const query = state.search.toLowerCase();
    this.filtered = state.tracks.filter((track) => {
      if (!state.visibleClasses.has(track.classification)) return false;
      if (track.n_frames < state.minFrames) return false;
      if (query && !String(track.track_id).includes(query)) return false;
      if (state.onlyActive) {
        if (state.frame < track.firstFrameIdx || state.frame > track.lastFrameIdx) {
          return false;
        }
      }
      const label = labelOf(track.track_id);
      switch (state.labelFilter) {
        case "unlabeled": return label === "unlabeled";
        case "correct": return label === "correct";
        case "incorrect": return label === "incorrect";
        case "disagree": return isDisagreement(track);
        default: return true;
      }
    });
  }

  _renderList() {
    const list = $("#track-list");
    const fragment = document.createDocumentFragment();
    for (const track of this.filtered.slice(0, MAX_RENDERED_ROWS)) {
      fragment.appendChild(this._buildRow(track));
    }
    if (this.filtered.length > MAX_RENDERED_ROWS) {
      const notice = document.createElement("li");
      notice.className = "list-note";
      notice.setAttribute("role", "presentation");
      notice.textContent =
        `Faltan ${this.filtered.length - MAX_RENDERED_ROWS} filas: acota los filtros para verlas.`;
      fragment.appendChild(notice);
    }
    list.replaceChildren(fragment);
    this.emptyEl.hidden = this.filtered.length > 0 || state.tracks.length === 0;
    list.hidden = this.filtered.length === 0 && state.tracks.length > 0;
    $("#track-count").textContent = `${this.filtered.length} de ${state.tracks.length}`;

    const selected = list.querySelector('[aria-selected="true"]');
    if (selected) {
      list.setAttribute("aria-activedescendant", selected.id);
      // Solo se desplaza la lista; scrollIntoView movería también el panel entero.
      const top = selected.offsetTop;
      const bottom = top + selected.offsetHeight;
      if (top < list.scrollTop) list.scrollTop = top;
      else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
    } else {
      list.removeAttribute("aria-activedescendant");
    }
  }

  _buildRow(track) {
    const blind = Boolean(state.bundle && state.bundle.blind);
    const item = document.createElement("li");
    item.className = "track";
    item.id = `track-${track.track_id}`;
    item.setAttribute("role", "option");
    item.setAttribute("aria-selected", track.track_id === state.selectedId ? "true" : "false");

    const title = document.createElement("span");
    title.className = "title";
    title.textContent = `#${track.track_id}`;

    const marks = document.createElement("span");
    marks.className = "marks";
    if (!blind) {
      const badge = document.createElement("span");
      badge.className = `badge ${track.classification}`;
      badge.textContent = CLASS_LABELS[track.classification] || track.classification;
      marks.appendChild(badge);
    }
    const verdict = labelOf(track.track_id);
    if (verdict !== "unlabeled") {
      const human = document.createElement("span");
      human.className = `mark-human ${verdict}`;
      if (isDisagreement(track)) human.classList.add("disagree");
      human.textContent = `${verdict === "correct" ? "✓" : "✗"} ${HUMAN_LABELS[verdict]}`;
      marks.appendChild(human);
    }

    const meta = document.createElement("span");
    meta.className = "meta";
    const span = `c${track.firstFrameIdx} a c${track.lastFrameIdx}`;
    meta.textContent = track.metrics
      ? `Puntaje ${fmt(track.phys_score, 2)} · ${track.n_frames} cuadros (${span}) · ` +
        `${fmt(track.metrics.initial_speed_m_s, 0)} m/s`
      : `${track.n_frames} cuadros (${span})`;

    item.append(title, marks, meta);
    item.addEventListener("click", () => this.handlers.onSelect(track.track_id));
    item.addEventListener("dblclick", () => this.handlers.onSeekFrame(track.firstFrameIdx));
    return item;
  }

  /** Detalle de la trayectoria elegida; depende del cuadro actual. */
  _renderDetail() {
    const host = $("#inspector");
    const track = state.tracksById.get(state.selectedId);
    const enabled = Boolean(track);
    for (const id of ["#mark-correct", "#mark-incorrect", "#mark-unlabeled",
                      "#tags", "#notes"]) {
      $(id).disabled = !enabled;
    }
    const current = track ? labelOf(track.track_id) : null;
    for (const [id, name] of [["#mark-correct", "correct"], ["#mark-incorrect", "incorrect"],
                              ["#mark-unlabeled", "unlabeled"]]) {
      $(id).setAttribute("aria-pressed", String(current === name));
    }
    document.querySelectorAll("#tag-presets button").forEach((chip) => {
      chip.disabled = !enabled;
    });
    if (!track) {
      host.innerHTML = '<p class="muted">Elige una trayectoria en la lista o en el video.</p>';
      return;
    }

    const blind = Boolean(state.bundle && state.bundle.blind);
    const metrics = track.metrics;
    const smoothed = track.smoothedByFrame.get(state.frame);
    const detection = track.detections.find(
      (d) => d.f - track.frameOffset === state.frame
    );
    const span = `c${track.firstFrameIdx} a c${track.lastFrameIdx}`;

    if (blind || !metrics) {
      const rows = [["Cuadros", `${track.n_frames} (${span})`]];
      if (detection) {
        rows.push(["Posición en este cuadro", `(${fmt(detection.x, 0)}, ${fmt(detection.y, 0)}) px`]);
      }
      host.innerHTML =
        `<div class="head"><strong>Trayectoria #${track.track_id}</strong></div>` +
        `<dl class="facts">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
      return;
    }

    const m1 = track.m1;
    const badges =
      `<span class="badge ${track.classification}">M2: ${CLASS_LABELS[track.classification]}</span>` +
      (m1 ? `<span class="badge ${M1_LEVEL[m1.verdict] || "none"}">M1: ${M1_LABELS[m1.verdict] || m1.verdict}</span>` : "");

    const facts = [
      ["Cuadros", `${track.n_frames} (${span})`],
      ["Velocidad inicial", `${fmt(metrics.initial_speed_m_s, 1)} m/s`],
      ["Puntaje físico", fmt(track.phys_score, 2)],
    ];
    if (detection) {
      facts.push(["En este cuadro",
        detection.nis === null
          ? "sin NIS"
          : `NIS ${fmt(detection.nis, 2)}${detection.violation ? ' <span class="flag">fuera de rango</span>' : ""}`]);
    }

    const rows = [];
    if (track.truth) {
      rows.push(["Verdad (sintética)",
        `<b>${track.truth.label === "good" ? "buena" : "mala"} · ${track.truth.kind}</b>`],
        ["", track.truth.note]);
    }
    rows.push(
      ["Tasa de violaciones", fmt(metrics.violation_rate, 3)],
      ["NIS suavizado medio", fmt(metrics.mean_nis, 2)],
      ["β estimado", `${fmt(metrics.estimated_beta, 5)} 1/m`],
      ["Velocidad de lanzamiento", `[${metrics.initial_velocity_m_s.map((v) => fmt(v, 1)).join(", ")}] m/s`],
      ["Atípicos iniciales", fmt(metrics.initial_outlier_rate, 2)],
      ["Veredicto de M2", metrics.detail],
    );
    if (m1) {
      rows.push(["Veredicto de M1", m1.detail],
        ["σ y Δμ de M1", `${fmt(m1.sigma, 3)} y ${fmt(m1.delta_mu, 3)}`]);
    }
    if (!metrics.velocity_bound_ok) {
      rows.push(["Cota", '<span class="flag">la velocidad de lanzamiento supera el límite físico</span>']);
    }
    if (detection) {
      rows.push(["Detección", `(${fmt(detection.x, 0)}, ${fmt(detection.y, 0)}) px · confianza ${fmt(detection.conf, 2)}`]);
      rows.push(["NIS causal", detection.nis_causal === null ? "—" : fmt(detection.nis_causal, 2)]);
    }
    if (smoothed) {
      rows.push(["Posición suavizada", `(${fmt(smoothed.x, 0)}, ${fmt(smoothed.y, 0)}) px`]);
      rows.push(["Velocidad", `${fmt(smoothed.speed, 1)} m/s · β ${fmt(smoothed.beta, 5)}`]);
    }
    rows.push(...this._extrapolationRows(track));
    const record = state.labels.get(track.track_id);
    if (record) {
      rows.push(["Tu etiqueta", `<b>${HUMAN_LABELS[record.label]}</b> · ${record.labeled_at}`]);
    }

    host.innerHTML =
      `<div class="head"><strong>Trayectoria #${track.track_id}</strong>${badges}</div>` +
      `<dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>` +
      `<details${this.detailsOpen ? " open" : ""}><summary>Todos los datos</summary><table>` +
      rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("") +
      "</table></details>";
    host.querySelector("details").addEventListener("toggle", (event) => {
      this.detailsOpen = event.target.open;
    });
  }

  _extrapolationRows(track) {
    const extra = track.extrapolation;
    if (!extra) return [];
    const rows = [["— Truncamiento (4.12) —", ""]];
    rows.push(["FN al inicio (β fijo)",
      `[${extra.start_fn_frames[0]}, ${extra.start_fn_frames[1]}] cuadros · ${extra.start_exit_reason}`]);
    if (extra.mc && extra.mc.start_fn_p10_p90) {
      rows.push(["FN al inicio (β Monte Carlo)",
        `[${extra.mc.start_fn_p10_p90[0]}, ${extra.mc.start_fn_p10_p90[1]}] cuadros · ${extra.mc.n_samples} muestras`]);
    }
    rows.push(["FN al final", `[${extra.end_fn_frames[0]}, ${extra.end_fn_frames[1]}] cuadros · ${extra.end_exit_reason}`]);
    if (extra.pivot_miss_m != null) {
      rows.push(["Error respecto del pivote (2D)", `${fmt(extra.pivot_miss_m, 1)} m`]);
    }
    const origin = extra.origin;
    if (origin) {
      const verdict = origin.mode === "anchored"
        ? "anclado y consistente"
        : origin.consistent === false
          ? "<b>inconsistente con la voladura</b>, se usa el ajuste libre"
          : "no aplicable, se usa el ajuste libre";
      rows.push(["Origen 3D", verdict + (origin.delta_chi2 != null ? ` · Δχ² ${fmt(origin.delta_chi2, 1)}` : "")]);
      if (origin.launch_offset_m != null) {
        rows.push(["Lanzamiento", `${fmt(origin.launch_offset_m, 1)} m del pivote`
          + ` · +${fmt(origin.launch_delay_s, 2)} s · ${fmt(origin.launch_speed_m_s, 0)} m/s`
          + (origin.mode === "anchored" ? ` · β ${fmt(origin.beta_1_m, 4)}` : "")]);
      }
      if (origin.start_fn_frames_2d) {
        rows.push(["FN al inicio (2D)", `[${origin.start_fn_frames_2d[0]}, ${origin.start_fn_frames_2d[1]}] cuadros`]);
      }
      if (extra.alt_free) {
        const free = extra.alt_free;
        rows.push(["Ajuste libre", `FN al final [${free.end_fn_frames[0]}, ${free.end_fn_frames[1]}] · ${free.end_exit_reason}`
          + (free.impact ? ` · impacto c${fmt(free.impact.frame, 0)}` : "")]);
      }
    }
    if (extra.impact) {
      const impact = extra.impact;
      rows.push(["Impacto 3D", `c${fmt(impact.frame, 0)} · t+${fmt(impact.time_s, 1)} s`
        + (impact.x != null ? ` · (${fmt(impact.x, 0)}, ${fmt(impact.y, 0)}) px` : " · fuera del cuadro")]);
      rows.push(["Impacto en el terreno", `${impact.world_m.map((v) => fmt(v, 0)).join(", ")} m`]);
      if (extra.fit_reproj_px != null) {
        rows.push(["Ajuste 3D", `reproyección ${fmt(extra.fit_reproj_px, 1)} px`]);
      }
      if (extra.mc && extra.mc.impact_frame_p10_p90) {
        const [low, high] = extra.mc.impact_frame_p10_p90;
        rows.push(["Impacto (Monte Carlo)", low == null ? "—" : `c${low} a c${high} (p10 a p90)`]);
      }
      if (extra.tracker_3d && extra.tracker_3d.landing_distance_m != null) {
        const t3 = extra.tracker_3d;
        rows.push(["Diferencia de aterrizaje M2 y tracker",
          `${fmt(t3.landing_distance_m, 0)} m`
          + (t3.frame_diff != null ? ` · Δc ${fmt(t3.frame_diff, 0)}` : "")]);
      }
    }
    return rows;
  }

  /** Rellena etiquetas y notas; solo cuando cambia la selección o el registro. */
  _renderAnnotation() {
    const track = state.tracksById.get(state.selectedId);
    const record = track ? state.labels.get(track.track_id) : null;
    const tags = record ? record.tags : [];
    const presets = new Set(TAG_PRESETS.map((p) => p.value));
    document.querySelectorAll("#tag-presets button").forEach((chip) => {
      chip.setAttribute("aria-pressed", String(tags.includes(chip.dataset.value)));
    });
    $("#tags").value = tags.filter((tag) => !presets.has(tag)).join(", ");
    $("#notes").value = record ? record.notes : "";
    this._setStatus("");
  }

  _renderCounts() {
    const counts = { valid: 0, ambiguous: 0, noise: 0, static: 0, unscored: 0 };
    for (const track of state.tracks) {
      counts[track.classification] = (counts[track.classification] || 0) + 1;
    }
    const blind = Boolean(state.bundle && state.bundle.blind);
    $("#class-chips").hidden = blind;
    for (const [name, value] of Object.entries(counts)) {
      const node = document.querySelector(`#count-${name}`);
      if (node) node.textContent = value;
      const chip = document.querySelector(`[data-chip="${name}"]`);
      if (chip) chip.hidden = value === 0;
    }
  }

  _renderProgress(progress) {
    const total = progress.n_tracks || 0;
    const percent = total ? Math.round((progress.n_labeled / total) * 100) : 0;
    $("#progress-chip").textContent =
      `${progress.n_labeled} de ${total} revisadas · ` +
      `${progress.n_correct} correctas · ${progress.n_incorrect} incorrectas`;
    $("#progress-fill").style.width = `${percent}%`;
    $("#progress-bar").setAttribute("aria-valuenow", String(percent));
  }

  /**
   * Muestra un resumen de avance entregado por quien llama.
   *
   * @param {object} progress Contadores que devuelve la API.
   */
  setProgress(progress) {
    this._renderProgress(progress);
  }
}
