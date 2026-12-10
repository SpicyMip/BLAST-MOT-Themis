/**
 * Video transport with frame-accurate addressing.
 *
 * HTML5 media exposes time, not frames, and `currentTime` after a seek is only
 * guaranteed to land somewhere inside the target frame. Seeking therefore aims
 * at the middle of a frame's interval, `(frame + 0.5) / fps`, which is robust
 * to the rounding the demuxer applies. When the browser offers
 * `requestVideoFrameCallback` the overlay is driven by the frame actually
 * presented rather than by a repaint clock, which removes the one-frame lag
 * that `requestAnimationFrame` alone produces during playback.
 */
export class Player {
  /**
   * @param {HTMLVideoElement} video Media element to drive.
   * @param {(frame: number) => void} onFrame Called whenever the frame changes.
   */
  constructor(video, onFrame) {
    this.video = video;
    this.onFrame = onFrame;
    this.fps = 30;
    this.frameCount = 0;
    this.currentFrame = 0;
    this._running = false;
    this._handle = null;
    this._useVideoCallback =
      typeof video.requestVideoFrameCallback === "function";
  }

  /**
   * Attach a source and its timing.
   *
   * @param {string} src Video URL.
   * @param {number} fps Effective frame rate of the source.
   * @param {number} frameCount Total frames, zero when unknown.
   * @returns {Promise<void>} Resolves once metadata is available.
   */
  load(src, fps, frameCount) {
    this.fps = fps > 0 ? fps : 30;
    this.frameCount = frameCount;
    this.video.src = src;
    return new Promise((resolve, reject) => {
      const done = () => {
        this.video.removeEventListener("loadedmetadata", done);
        this.video.removeEventListener("error", fail);
        if (!this.frameCount) {
          this.frameCount = Math.round(this.video.duration * this.fps);
        }
        this._start();
        resolve();
      };
      const fail = () => {
        this.video.removeEventListener("loadedmetadata", done);
        this.video.removeEventListener("error", fail);
        reject(new Error("no se pudo cargar el video de la corrida"));
      };
      this.video.addEventListener("loadedmetadata", done);
      this.video.addEventListener("error", fail);
    });
  }

  /** Convert a media timestamp to a frame index. */
  frameAt(time) {
    const frame = Math.floor(time * this.fps + 1e-6);
    const last = Math.max(this.frameCount - 1, 0);
    return Math.min(Math.max(frame, 0), last);
  }

  /** Convert a frame index to the timestamp at the middle of that frame. */
  timeOf(frame) {
    return (frame + 0.5) / this.fps;
  }

  /**
   * Seek to an absolute frame.
   *
   * @param {number} frame Target frame index.
   */
  seekToFrame(frame) {
    const last = Math.max(this.frameCount - 1, 0);
    const target = Math.min(Math.max(Math.round(frame), 0), last);
    this.video.currentTime = this.timeOf(target);
    this._emit(target);
  }

  /**
   * Advance or rewind by a number of frames.
   *
   * @param {number} delta Signed frame count.
   */
  step(delta) {
    this.video.pause();
    this.seekToFrame(this.currentFrame + delta);
  }

  /** Toggle playback, returning the resulting state. */
  togglePlay() {
    if (this.video.paused) this.video.play();
    else this.video.pause();
    return !this.video.paused;
  }

  /** Set the playback rate. */
  setSpeed(rate) {
    this.video.playbackRate = rate;
  }

  /** Whether the media is currently playing. */
  get playing() {
    return !this.video.paused && !this.video.ended;
  }

  _start() {
    if (this._running) return;
    this._running = true;
    if (this._useVideoCallback) {
      const tick = (_now, metadata) => {
        this._emit(this.frameAt(metadata.mediaTime));
        this._handle = this.video.requestVideoFrameCallback(tick);
      };
      this._handle = this.video.requestVideoFrameCallback(tick);
    }
    const poll = () => {
      if (!this._useVideoCallback || !this.playing) {
        this._emit(this.frameAt(this.video.currentTime));
      }
      requestAnimationFrame(poll);
    };
    requestAnimationFrame(poll);
  }

  _emit(frame) {
    if (frame === this.currentFrame) return;
    this.currentFrame = frame;
    this.onFrame(frame);
  }
}
