// Camera preview and on-demand grabs; a 448 px JPEG per 1 s unit adds about 40 KB/s next to 32 KB/s of audio.
import { bytesToBase64 } from "./session.js";

export const CAMERA_CONSTRAINTS = { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 5 } };
// Tried in order until the encoded frame fits the granted max_bytes; then the size shrinks.
export const QUALITY_STEPS = [0.7, 0.5, 0.35];
// The model rescales frames to about 448x448, so a smaller short side would only be upscaled.
const MAX_SHORT_SIDE_PX = 448;

export class Camera {
  constructor(preview) {
    this.preview = preview;
    this.stream = null;
    this.canvas = null;
  }

  get active() {
    return Boolean(this.stream);
  }

  async start() {
    if (this.stream) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error("camera capture needs Chrome on http://localhost or HTTPS");
    const stream = await navigator.mediaDevices.getUserMedia({ video: CAMERA_CONSTRAINTS, audio: false });
    this.stream = stream;
    this.preview.muted = true;
    this.preview.srcObject = stream;
    await this.preview.play().catch(() => {});
  }

  stop() {
    if (this.stream) this.stream.getTracks().forEach((track) => track.stop());
    this.stream = null;
    this.preview.srcObject = null;
  }

  async encode(width, height, format, quality) {
    this.canvas.width = width;
    this.canvas.height = height;
    this.canvas.getContext("2d").drawImage(this.preview, 0, 0, width, height);
    const blob = await new Promise((resolve) => this.canvas.toBlob(resolve, format, quality));
    return blob ? new Uint8Array(await blob.arrayBuffer()) : null;
  }

  // One encoded frame under maxBytes, or null while the camera has no frame yet.
  async grab({ format, maxBytes }) {
    const video = this.preview;
    if (!this.stream || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return null;
    if (!this.canvas) this.canvas = document.createElement("canvas");
    let scale = Math.min(1, MAX_SHORT_SIDE_PX / Math.min(video.videoWidth, video.videoHeight));
    for (let attempt = 0; attempt < 6; attempt += 1) {
      const width = Math.max(1, Math.round(video.videoWidth * scale));
      const height = Math.max(1, Math.round(video.videoHeight * scale));
      for (const quality of QUALITY_STEPS) {
        const bytes = await this.encode(width, height, format, quality);
        if (!bytes || !this.stream) return null;
        if (bytes.byteLength <= maxBytes) return { base64: bytesToBase64(bytes), bytes: bytes.byteLength, width, height, quality };
      }
      scale *= 0.75;
    }
    return null;
  }
}

// One grab per unit of a session's media clock: the first input at or past a unit boundary starts it, and a grab still
// running at the next boundary makes that unit skip its frame; nothing is queued.
export class FrameFeed {
  constructor(grab) {
    this.grab = grab;
    this.busy = false;
    this.generation = 0;
    this.lastUnit = -1;
  }

  // Drops any grab in flight.
  stop() {
    this.generation += 1;
    this.busy = false;
  }

  // onFrame(frame, tMs, unit) gets a null frame when the camera had none.
  tick(clockMs, unitMs, onFrame, onError) {
    const unit = Math.floor(clockMs / unitMs);
    if (this.busy || unit <= this.lastUnit) return;
    this.lastUnit = unit;
    this.busy = true;
    const generation = this.generation;
    const tMs = Math.round(clockMs);
    Promise.resolve()
      .then(() => this.grab())
      .then((frame) => {
        if (generation !== this.generation) return;
        this.busy = false;
        onFrame(frame, tMs, unit);
      })
      .catch((error) => {
        if (generation !== this.generation) return;
        this.busy = false;
        onError(error);
      });
  }
}

// The dock's camera button and self view; while the camera is on, it feeds one session's frames.
export class CameraControl {
  constructor(camera, ui) {
    this.camera = camera;
    this.ui = ui;
    this.starting = false;
    this.feed = null;
  }

  get active() {
    return this.camera.active;
  }

  render(offered) {
    const { cameraBtn, cameraOn, cameraOff, selfView } = this.ui;
    const label = this.active ? "Turn camera off" : "Turn camera on";
    cameraBtn.hidden = !offered;
    cameraBtn.disabled = this.starting;
    cameraBtn.setAttribute("aria-pressed", String(this.active));
    cameraBtn.setAttribute("aria-label", label);
    cameraBtn.title = label;
    // note (wenyao): hidden is an HTML property that SVG elements do not reflect, so the icons toggle the attribute.
    cameraOn.toggleAttribute("hidden", !this.active);
    cameraOff.toggleAttribute("hidden", this.active);
    selfView.hidden = !this.active;
  }

  // True once the camera feeds session; false if it was on or starting, or isCurrent() turned false while it started.
  async start(session, isCurrent) {
    if (this.starting || this.active) return false;
    this.starting = true;
    try {
      await this.camera.start();
      if (!isCurrent()) {
        this.camera.stop();
        return false;
      }
      const params = session.image;
      this.feed = new FrameFeed(() => this.camera.grab(params));
      session.frameFeed = this.feed;
      return true;
    } finally {
      this.starting = false;
    }
  }

  stop(session) {
    this.dropGrab();
    this.feed = null;
    if (session) session.frameFeed = null;
    this.camera.stop();
  }

  dropGrab() {
    if (this.feed) this.feed.stop();
  }
}
