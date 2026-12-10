import { CLASS_COLORS, state, isTrackVisible, labelOf } from "./state.js";

const HIT_RADIUS_PX = 14;
const MIN_MARKER_RADIUS = 3;

/**
 * Canvas renderer drawing detections, tails and boxes over the video.
 *
 * The canvas backing store is sized to the displayed video box, and source
 * pixel coordinates are mapped through a single scale factor. Overlays
 * therefore stay aligned whether the browser is fed the 4K source or a
 * downscaled proxy, since the transform is derived from the run's declared
 * source geometry rather than from the media's own resolution.
 */
export class Overlay {
  /**
   * @param {HTMLCanvasElement} canvas Target canvas.
   * @param {HTMLVideoElement} video Video whose display box is tracked.
   */
  constructor(canvas, video) {
    this.canvas = canvas;
    this.video = video;
    this.ctx = canvas.getContext("2d");
    this.sourceWidth = 1;
    this.sourceHeight = 1;
    this.baseScale = 1;
    this.scale = 1;
    this.hostWidth = 1;
    this.hostHeight = 1;
    this.layoutX = 0;
    this.layoutY = 0;
    this.originX = 0;
    this.originY = 0;
    this.focusX = 0;
    this.focusY = 0;
  }

  /**
   * Declare the coordinate system the detections were recorded in.
   *
   * @param {number} width Source frame width in pixels.
   * @param {number} height Source frame height in pixels.
   */
  setSource(width, height) {
    this.sourceWidth = width;
    this.sourceHeight = height;
  }

  /**
   * Recompute the canvas backing store and the source-to-screen transform.
   *
   * Layout geometry is read from ``offsetWidth``/``offsetLeft`` rather than
   * ``getBoundingClientRect``, because the video carries a CSS transform once
   * the view is zoomed and the client rect would report the transformed box,
   * feeding the zoom back into its own input.
   */
  resize() {
    const host = this.canvas.parentElement.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;

    this.canvas.width = Math.round(host.width * ratio);
    this.canvas.height = Math.round(host.height * ratio);
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);

    this.hostWidth = host.width;
    this.hostHeight = host.height;
    this.layoutX = this.video.offsetLeft;
    this.layoutY = this.video.offsetTop;
    const displayWidth = this.video.offsetWidth || host.width;
    this.baseScale = displayWidth / this.sourceWidth;
    this.applyView();
  }

  /**
   * Resolve zoom and focus into the source-to-screen transform, and drive the
   * video's CSS transform from the same numbers.
   *
   * The canvas is never scaled: it stays at the host box and only the mapping
   * changes, so strokes and labels keep their crispness at every zoom level
   * instead of being resampled with the frame.
   */
  applyView() {
    const zoom = Math.max(1, state.zoom || 1);
    this.scale = this.baseScale * zoom;

    const [fx, fy] = this.clampFocus(
      state.focusX == null ? this.sourceWidth / 2 : state.focusX,
      state.focusY == null ? this.sourceHeight / 2 : state.focusY
    );
    this.focusX = fx;
    this.focusY = fy;

    this.originX = this.hostWidth / 2 - fx * this.scale;
    this.originY = this.hostHeight / 2 - fy * this.scale;

    const tx = this.originX - this.layoutX;
    const ty = this.originY - this.layoutY;
    this.video.style.transformOrigin = "0 0";
    this.video.style.transform =
      zoom === 1 && state.focusX == null && state.focusY == null
        ? ""
        : `translate(${tx}px, ${ty}px) scale(${zoom})`;
  }

  /**
   * Keep the visible window inside the frame.
   *
   * When the window is wider than the source on an axis there is nothing to
   * pan along it, so the focus is pinned to the centre rather than drifting
   * into empty letterbox.
   */
  clampFocus(x, y) {
    const halfWidth = this.hostWidth / (2 * this.scale);
    const halfHeight = this.hostHeight / (2 * this.scale);
    const cx =
      2 * halfWidth >= this.sourceWidth
        ? this.sourceWidth / 2
        : Math.min(Math.max(x, halfWidth), this.sourceWidth - halfWidth);
    const cy =
      2 * halfHeight >= this.sourceHeight
        ? this.sourceHeight / 2
        : Math.min(Math.max(y, halfHeight), this.sourceHeight - halfHeight);
    return [cx, cy];
  }

  toScreen(x, y) {
    return [this.originX + x * this.scale, this.originY + y * this.scale];
  }

  /**
   * Inverse of {@link toScreen}: the source pixel under a canvas-relative point.
   *
   * @param {number} screenX Canvas-relative x.
   * @param {number} screenY Canvas-relative y.
   * @returns {number[]} Source coordinates.
   */
  toSource(screenX, screenY) {
    return [
      (screenX - this.originX) / this.scale,
      (screenY - this.originY) / this.scale,
    ];
  }

  /**
   * Find the topmost track whose current-frame detection is near a point.
   *
   * @param {number} clientX Pointer x in canvas-relative pixels.
   * @param {number} clientY Pointer y in canvas-relative pixels.
   * @returns {number|null} Track identifier, or null when nothing is close.
   */
  hitTest(clientX, clientY) {
    const bucket = state.framesIndex.get(state.frame) || [];
    let best = null;
    let bestDistance = HIT_RADIUS_PX;
    for (const entry of bucket) {
      const track = state.tracksById.get(entry.trackId);
      if (!track || !isTrackVisible(track)) continue;
      const detection = track.detections[entry.position];
      const [sx, sy] = this.toScreen(detection.x, detection.y);
      const distance = Math.hypot(sx - clientX, sy - clientY);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = entry.trackId;
      }
    }
    return best;
  }

  /** Redraw the overlay for the current frame. */
  render() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (!state.bundle) return;

    const frame = state.frame;
    const tailStart =
      state.tailMode === "window" ? frame - state.tailFrames + 1 : -Infinity;

    if (state.showExtrapolation) {
      for (const track of state.tracks) {
        if (!track.extrapolation || !isTrackVisible(track)) continue;
        if (frame < track.extrapStartIdx || frame > track.extrapEndIdx) continue;
        this._drawExtrapolation(track, frame);
      }
      this._drawOriginZone();
      this._drawPivot();
    }

    this._drawTruthPath();

    for (const track of state.tracks) {
      if (!isTrackVisible(track)) continue;
      if (frame < track.firstFrameIdx || frame > track.lastFrameIdx) continue;
      this._drawTrack(track, frame, tailStart);
    }
  }

  /**
   * Draw the ballistic extrapolation of a valid track: the dashed backward arc
   * to the blast pivot and the dotted forward arc past the last detection
   * (roadmap 4.12). Both grow as the playhead moves, and stop where the
   * predicted fragment leaves frame.
   */
  _drawExtrapolation(track, frame) {
    const ctx = this.ctx;
    const selected = track.track_id === state.selectedId;
    const alpha =
      (selected ? Math.min(1, state.opacity + 0.15) : state.opacity) * 0.85;

    // A run built with --origin-mode anchored carries two fits: the anchored one
    // (primary, launched from the blast region) and the free window fit. The
    // "Anchored" toggle picks which is drawn; with it on, the selected track
    // also shows the free arcs faintly for comparison.
    const hasAlt = !!track.altFree;
    const anchoredActive =
      state.showAnchored && track.origin && track.origin.mode === "anchored";
    const showFree = hasAlt && !state.showAnchored;
    const backward =
      anchoredActive && track.extrapBackward3d.length
        ? track.extrapBackward3d
        : track.extrapBackward;
    const forward = showFree ? track.altFree.forward : track.extrapForward;
    const exitReason = showFree ? track.altFree.exitReason : track.forwardExitReason;
    const impact = showFree ? track.altFree.impact : track.extrapImpact;

    if (anchoredActive && selected && hasAlt) {
      ctx.save();
      ctx.globalAlpha = alpha * 0.45;
      ctx.strokeStyle = "#9aa0a6";
      ctx.lineWidth = 1.0;
      this._strokeArc(track.extrapBackward, Infinity, [6, 4]);
      this._strokeArc(track.altFree.forward, frame, [2, 3]);
      ctx.restore();
    }

    // Monte Carlo drag-coefficient cloud, only for the selected track so the
    // frame stays legible. Drawn first, under the frozen-drag arc. The forward
    // cloud belongs to the primary fit, so it is hidden while the free one shows.
    if (state.showMonteCarlo && selected && track.mcBackward) {
      ctx.save();
      ctx.globalAlpha = Math.min(0.5, state.opacity) * 0.35;
      ctx.strokeStyle = "#b388ff";
      ctx.lineWidth = 0.8;
      ctx.lineJoin = "round";
      for (const line of track.mcBackward) this._strokeRaw(line);
      if (!showFree) for (const line of track.mcForward) this._strokeRaw(line);
      ctx.restore();

      if (!showFree && track.mcImpactScatter && track.mcImpactScatter.length) {
        ctx.save();
        ctx.globalAlpha = Math.min(0.5, state.opacity) * 0.5;
        ctx.fillStyle = "#ff6b6b";
        for (const [x, y] of track.mcImpactScatter) {
          const [sx, sy] = this.toScreen(x, y);
          ctx.beginPath();
          ctx.arc(sx, sy, 1.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
    }

    // A 3-D forward fit that implied an unphysically long flight is unreliable
    // (single-camera depth ambiguity); draw its arc faint and skip the landing.
    // on_terrain: the fit puts the fragment on the ground at its last detection;
    // there is no flight to draw either
    const forwardUncertain = exitReason === "uncertainty" || exitReason === "on_terrain";

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = "#ff9f43";
    ctx.lineWidth = selected ? 2.2 : 1.3;
    ctx.lineJoin = "round";
    this._strokeArc(backward, Infinity, [6, 4]);
    ctx.restore();

    ctx.save();
    ctx.globalAlpha = forwardUncertain ? alpha * 0.3 : alpha;
    ctx.strokeStyle = forwardUncertain ? "#9aa0a6" : "#ff9f43";
    ctx.lineWidth = selected ? 2.2 : 1.3;
    ctx.lineJoin = "round";
    this._strokeArc(forward, frame, forwardUncertain ? [1, 4] : [2, 3]);
    ctx.restore();

    if (state.showImpact && !forwardUncertain && impact && impact.x != null) {
      this._drawImpact(impact, frame);
    }
    if (
      state.showImpact && selected && track.tracker3d
      && track.tracker3d.x != null && impact && impact.x != null
    ) {
      const ctx = this.ctx;
      const [ax, ay] = this.toScreen(impact.x, impact.y);
      const [bx, by] = this.toScreen(track.tracker3d.x, track.tracker3d.y);
      ctx.save();
      ctx.globalAlpha = 0.7;
      ctx.strokeStyle = "#22d3ee";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(bx, by, 5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  /**
   * Mark where the 3-D forward arc meets the terrain (roadmap 4.12). Dim until
   * the playhead reaches the predicted landing frame, then solid.
   */
  _drawImpact(im, frame) {
    const ctx = this.ctx;
    const [sx, sy] = this.toScreen(im.x, im.y);
    const reached = frame >= im.idx;
    ctx.save();
    ctx.globalAlpha = (reached ? Math.min(1, state.opacity + 0.15) : 0.35) * 0.9;
    ctx.strokeStyle = "#ff6b6b";
    ctx.fillStyle = "#ff6b6b";
    ctx.lineWidth = 1.6;
    // target ring
    ctx.beginPath();
    ctx.arc(sx, sy, 7, 0, Math.PI * 2);
    ctx.stroke();
    // downward triangle
    ctx.beginPath();
    ctx.moveTo(sx - 5, sy - 11);
    ctx.lineTo(sx + 5, sy - 11);
    ctx.lineTo(sx, sy - 3);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  /** Stroke a bare [[x, y], ...] polyline in source coordinates. */
  _strokeRaw(line) {
    if (!line || line.length < 2) return;
    const ctx = this.ctx;
    ctx.beginPath();
    line.forEach(([x, y], index) => {
      const [sx, sy] = this.toScreen(x, y);
      if (index === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();
  }

  /**
   * Stroke one extrapolated arc, ordered from the anchor outward. Points are
   * added until ``revealTo`` is passed or the predicted position drops below a
   * small in-frame probability, so the line never runs off to nowhere.
   */
  _strokeArc(points, revealTo, dash) {
    if (!points || points.length < 2) return;
    const anchor = points[0].idx;
    const direction = Math.sign(points[points.length - 1].idx - anchor) || 1;
    const reveal =
      revealTo === Infinity ? Infinity : Math.max(0, (revealTo - anchor) * direction);

    const marginX = 0.15 * this.sourceWidth;
    const marginY = 0.15 * this.sourceHeight;
    const offFrame = (p) =>
      p.x < -marginX ||
      p.x > this.sourceWidth + marginX ||
      p.y < -marginY ||
      p.y > this.sourceHeight + marginY;

    const ctx = this.ctx;
    ctx.save();
    ctx.setLineDash(dash);
    ctx.beginPath();
    let drawn = 0;
    for (const point of points) {
      if ((point.idx - anchor) * direction > reveal) break;
      if (drawn > 0 && (point.p < 0.05 || offFrame(point))) break;
      const [sx, sy] = this.toScreen(point.x, point.y);
      if (drawn === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
      drawn += 1;
    }
    if (drawn > 1) ctx.stroke();
    ctx.restore();
  }

  /** True full flight of the selected synthetic track (known by construction). */
  _drawTruthPath() {
    const track = state.tracksById.get(state.selectedId);
    if (!state.showTruth || !track || !track.truth || !track.truth.path.length) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = "#4dd0e1";
    ctx.lineWidth = 2;
    ctx.globalAlpha = 0.9;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    track.truth.path.forEach((p, i) => {
      const [sx, sy] = this.toScreen(p.x, p.y);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();
    const last = track.truth.path[track.truth.path.length - 1];
    const [ex, ey] = this.toScreen(last.x, last.y);
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(ex, ey, 5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  /** Outline of the soft-anchor launch zone (1 sigma solid, 2 sigma dashed). */
  _drawOriginZone() {
    const zone = state.originZone;
    if (!zone || !state.showOriginZone || !state.showAnchored) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = "#ffd166";
    ctx.lineWidth = 1.5;
    for (const [ring, dash, alpha] of [
      [zone.ring_1sigma_px, [], 0.9],
      [zone.ring_2sigma_px, [6, 5], 0.6],
    ]) {
      if (!ring || ring.length < 3) continue;
      ctx.globalAlpha = alpha;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ring.forEach(([x, y], i) => {
        const [sx, sy] = this.toScreen(x, y);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.stroke();
    }
    ctx.restore();
  }

  /** Mark the blast pivot the backward arcs converge on. */
  _drawPivot() {
    if (!state.pivot) return;
    const ctx = this.ctx;
    const [sx, sy] = this.toScreen(state.pivot.x, state.pivot.y);
    ctx.save();
    ctx.globalAlpha = Math.min(1, state.opacity + 0.2);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sx - 9, sy);
    ctx.lineTo(sx + 9, sy);
    ctx.moveTo(sx, sy - 9);
    ctx.lineTo(sx, sy + 9);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(sx, sy, 5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  _drawTrack(track, frame, tailStart) {
    const ctx = this.ctx;
    const selected = track.track_id === state.selectedId;
    const color = CLASS_COLORS[track.classification] || "#ffffff";
    const alpha = selected ? Math.min(1, state.opacity + 0.15) : state.opacity;

    const points = [];
    let current = null;
    for (const detection of track.detections) {
      const index = detection.f - track.frameOffset;
      if (index > frame) break;
      if (index < tailStart) continue;
      points.push(detection);
      if (index === frame) current = detection;
    }
    if (!points.length) return;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = selected ? 2.5 : 1.4;
    ctx.lineJoin = "round";

    if (points.length > 1) {
      ctx.beginPath();
      points.forEach((point, index) => {
        const [sx, sy] = this.toScreen(point.x, point.y);
        if (index === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
    }

    if (state.showSmoothed && track.smoothedByFrame.size > 1) {
      ctx.save();
      ctx.globalAlpha = alpha * 0.75;
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#4f9cf9";
      ctx.beginPath();
      let started = false;
      for (const [index, sample] of track.smoothedByFrame) {
        if (index > frame || index < tailStart) continue;
        const [sx, sy] = this.toScreen(sample.x, sample.y);
        if (!started) { ctx.moveTo(sx, sy); started = true; }
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    if (current) {
      const [sx, sy] = this.toScreen(current.x, current.y);
      const radius = Math.max(
        MIN_MARKER_RADIUS,
        (Math.max(current.w, current.h) * this.scale) / 2
      );

      if (state.showBoxes) {
        const boxWidth = Math.max(current.w * this.scale, 8);
        const boxHeight = Math.max(current.h * this.scale, 8);
        ctx.strokeRect(sx - boxWidth / 2, sy - boxHeight / 2, boxWidth, boxHeight);
      }

      ctx.beginPath();
      ctx.arc(sx, sy, radius + 1.5, 0, Math.PI * 2);
      ctx.stroke();

      if (current.violation) {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(sx, sy, 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      if (selected) {
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      if (state.showIds || selected) {
        const verdict = labelOf(track.track_id);
        const mark = verdict === "correct" ? " ✓" : verdict === "incorrect" ? " ✗" : "";
        ctx.save();
        ctx.globalAlpha = Math.min(1, alpha + 0.2);
        ctx.fillStyle = "#ffffff";
        ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(`#${track.track_id}${mark}`, sx + radius + 5, sy - radius - 3);
        ctx.restore();
      }
    }

    ctx.restore();
  }
}
