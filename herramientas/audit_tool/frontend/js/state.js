export const CLASS_COLORS = {
  valid: "#2ecc71",
  ambiguous: "#f1c40f",
  noise: "#e74c3c",
  static: "#95a5a6",
  unscored: "#9b59b6",
};

/** Nombre que ve la persona para cada veredicto de M2. */
export const CLASS_LABELS = {
  valid: "Buena",
  ambiguous: "Dudosa",
  noise: "Mala",
  static: "Estática",
  unscored: "Sin evaluar",
};

export const M1_LABELS = {
  valid: "Buena",
  false_alarm: "Falsa alarma",
  id_switch: "Cambio de identidad",
};

export const HUMAN_LABELS = {
  correct: "Correcta",
  incorrect: "Incorrecta",
  unlabeled: "Sin etiquetar",
};

/**
 * Etiquetas frecuentes. `value` es lo que se guarda en audit.json y lo que leen
 * los scripts de verificación (score_no_gt_verification.py); `label` es solo lo
 * que se muestra.
 */
export const TAG_PRESETS = [
  { value: "true ballistic", label: "Vuelo balístico" },
  { value: "rolling on ground", label: "Rueda por el suelo" },
  { value: "unsure", label: "No estoy seguro" },
  { value: "dust artifact", label: "Artefacto de polvo" },
  { value: "id switch", label: "Cambio de identidad" },
  { value: "fragmentation", label: "Fragmentación" },
  { value: "static feature", label: "Elemento estático" },
  { value: "shadow", label: "Sombra" },
  { value: "too short", label: "Demasiado corta" },
  { value: "occluded", label: "Ocluida" },
];

/** Formatea un número con la coma decimal del español. */
export function fmt(value, digits = 1) {
  return Number(value).toLocaleString("es", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

/**
 * Central mutable state of the auditing session.
 *
 * Frame-indexed lookups are precomputed once per run so the render loop never
 * scans the full track list: at 1428 tracks and 60 fps a linear scan per frame
 * would dominate the frame budget.
 */
export const state = {
  runId: null,
  bundle: null,
  tracks: [],
  tracksById: new Map(),
  framesIndex: new Map(),
  labels: new Map(),

  frame: 0,
  firstFrame: 0,
  lastFrame: 0,
  selectedId: null,
  hoverId: null,

  visibleClasses: new Set(["valid", "ambiguous", "noise", "static", "unscored"]),
  hiddenTracks: new Set(),
  isolate: false,
  opacity: 0.85,
  tailMode: "full",
  tailFrames: 20,
  showBoxes: true,
  showSmoothed: false,
  showExtrapolation: false,
  showMonteCarlo: false,
  showImpact: false,
  showOriginZone: true,
  showTruth: true,
  showAnchored: true,
  showIds: false,
  pivot: null,
  originZone: null,
  georef: null,

  // View transform. focusX/focusY are source pixels held at the viewport
  // centre; null means centred on the frame. followSelected re-points them at
  // the selected track every frame, which is what makes a 3-pixel fragment
  // judgeable at 8x without chasing it by hand.
  zoom: 1,
  focusX: null,
  focusY: null,
  followSelected: true,

  search: "",
  labelFilter: "all",
  onlyActive: false,
  minFrames: 1,
};

/**
 * Load a bundle into state and rebuild every derived index.
 *
 * @param {string} runId Identifier of the run.
 * @param {object} bundle Parsed run.json payload.
 */
export function loadBundle(runId, bundle) {
  state.runId = runId;
  state.bundle = bundle;
  state.tracks = bundle.tracks;
  state.tracksById = new Map(bundle.tracks.map((t) => [t.track_id, t]));
  state.selectedId = null;
  state.hiddenTracks.clear();
  state.pivot = bundle.pivot || null;
  state.georef = bundle.georef || null;
  state.originZone = (bundle.extrapolation && bundle.extrapolation.origin_zone) || null;

  const offset = bundle.playback.frame_offset || 0;
  const index = new Map();
  for (const track of bundle.tracks) {
    track.frameOffset = offset;
    track.firstFrameIdx = track.first_frame - offset;
    track.lastFrameIdx = track.last_frame - offset;
    track.detections.forEach((detection, position) => {
      const frame = detection.f - offset;
      let bucket = index.get(frame);
      if (!bucket) index.set(frame, (bucket = []));
      bucket.push({ trackId: track.track_id, position });
    });
    track.smoothedByFrame = new Map(
      (track.smoothed || []).map((s) => [s.f - offset, s])
    );

    const extra = track.extrapolation;
    if (extra) {
      track.extrapBackward = (extra.backward || []).map((p) => ({
        ...p,
        idx: p.f - offset,
      }));
      track.extrapForward = (extra.forward || []).map((p) => ({
        ...p,
        idx: p.f - offset,
      }));
      // anchored 3-D fit (schema 1.3): its launch arc, and the free fit's
      // forward arc kept alongside for comparison
      const withIdx = (points) => (points || []).map((p) => ({ ...p, idx: p.f - offset }));
      track.origin = extra.origin || null;
      track.extrapBackward3d = withIdx(extra.backward_3d);
      track.altFree = extra.alt_free
        ? {
            forward: withIdx(extra.alt_free.forward),
            exitReason: extra.alt_free.end_exit_reason || null,
            impact: extra.alt_free.impact
              ? { ...extra.alt_free.impact, idx: extra.alt_free.impact.frame - offset }
              : null,
          }
        : null;

      const idxs = [
        ...track.extrapBackward, ...track.extrapForward, ...track.extrapBackward3d,
        ...(track.altFree ? track.altFree.forward : []),
      ].map((p) => p.idx);
      if (extra.impact) idxs.push(extra.impact.frame - offset);
      if (track.altFree && track.altFree.impact) idxs.push(track.altFree.impact.idx);
      track.extrapStartIdx = idxs.length ? Math.min(...idxs) : track.firstFrameIdx;
      track.extrapEndIdx = idxs.length ? Math.max(...idxs) : track.lastFrameIdx;

      if (extra.mc) {
        track.mcBackward = extra.mc.backward || [];
        track.mcForward = extra.mc.forward || [];
        track.mcStartFn = extra.mc.start_fn_p10_p90 || null;
        track.mcImpactScatter = extra.mc.impact_scatter_px || null;
        track.mcImpactFrameP10P90 = extra.mc.impact_frame_p10_p90 || null;
      }
      if (extra.impact) {
        track.extrapImpact = { ...extra.impact, idx: extra.impact.frame - offset };
      }
      if (extra.tracker_3d) track.tracker3d = extra.tracker_3d;
      track.forwardKind = extra.forward_kind || "2d_horizon";
      track.forwardExitReason = extra.end_exit_reason || null;
    }
  }
  state.framesIndex = index;
  state.firstFrame = Math.max(bundle.frame_span.first - offset, 0);
  state.lastFrame = Math.max(bundle.frame_span.last - offset, 0);
  state.frame = state.firstFrame;
}

/**
 * Replace the stored labels with a freshly fetched set.
 *
 * @param {Array<object>} records Label records returned by the API.
 */
export function loadLabels(records) {
  state.labels = new Map(records.map((r) => [r.track_id, r]));
}

/**
 * Report whether a track should be drawn under the current filters.
 *
 * @param {object} track Track record.
 * @returns {boolean} True when the track is renderable.
 */
export function isTrackVisible(track) {
  if (state.isolate && state.selectedId !== null) {
    return track.track_id === state.selectedId;
  }
  if (state.hiddenTracks.has(track.track_id)) return false;
  return state.visibleClasses.has(track.classification);
}

/**
 * Return the human verdict stored for a track.
 *
 * @param {number} trackId Track identifier.
 * @returns {string} One of correct, incorrect or unlabeled.
 */
export function labelOf(trackId) {
  return state.labels.get(trackId)?.label ?? "unlabeled";
}

/**
 * Report whether the model and the human disagree about a track.
 *
 * Ambiguous and unscored tracks are excluded: the model made no commitment
 * there, so there is nothing to disagree with.
 *
 * @param {object} track Track record.
 * @returns {boolean} True on a genuine disagreement.
 */
export function isDisagreement(track) {
  const label = labelOf(track.track_id);
  if (label === "unlabeled") return false;
  if (track.classification === "valid") return label === "incorrect";
  if (track.classification === "noise" || track.classification === "static") {
    return label === "correct";
  }
  return false;
}
