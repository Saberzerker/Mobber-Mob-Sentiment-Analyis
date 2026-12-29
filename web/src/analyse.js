// The whole video pipeline in the browser: the same steps as src/inference.py and src/faces.py, and the
// same output as POST /analyze (except the forecaster, see the end of the file).
// Nothing here touches the network. Resizing is written out because canvas scaling is not OpenCV's.
import { LABELS as EMOTIONS } from './mix.js';

export const MAX_SECONDS = 120; // the page refuses longer videos
const SAMPLE_FPS = 5;
const TREND_FRAMES = 5;
const DRIFT_SECONDS = 3.0;
const STABLE_BAND = 0.02;
// src/emotion_classifier.py VAD_MAP, in EMOTIONS order.
const VALENCE = [-0.43, -0.64, 0.76, 0.0, -0.63, 0.4];
const AROUSAL = [0.67, 0.6, 0.48, 0.0, -0.27, 0.67];
const FACE_BATCH = 8; // as in src/inference.py: bounds memory in dense crowds
const FACE_INPUT = 224;
const MAX_SIDE = 1280;
const MIN_FACE = 16;
const DETECT_THRESHOLD = 0.6;
const NMS_THRESHOLD = 0.3;
const NMS_TOP_K = 5000;
const MEAN = [0.485, 0.456, 0.406].map(Math.fround);
const STD = [0.229, 0.224, 0.225].map(Math.fround);
const f32 = Math.fround;

// ---------- resizing, as OpenCV does it on 8-bit images ----------

/** Round half to even, like cvRound. */
function roundEven(x) {
  const r = Math.round(x);
  return x % 1 === 0.5 && r % 2 === 1 ? r - 1 : r;
}

/** OpenCV's table for INTER_AREA: for each output index the source indices and weights. */
function areaTable(ssize, dsize, scale) {
  const start = [0];
  const index = [];
  const weight = [];
  for (let d = 0; d < dsize; d++) {
    const f1 = d * scale;
    const f2 = f1 + scale;
    const cell = Math.min(scale, ssize - f1);
    let s2 = Math.min(Math.floor(f2), ssize - 1);
    const s1 = Math.min(Math.ceil(f1), s2);
    if (s1 - f1 > 1e-3) {
      index.push(s1 - 1);
      weight.push(f32((s1 - f1) / cell));
    }
    for (let s = s1; s < s2; s++) {
      index.push(s);
      weight.push(f32(1 / cell));
    }
    if (f2 - s2 > 1e-3) {
      index.push(s2);
      weight.push(f32(Math.min(Math.min(f2 - s2, 1), cell) / cell));
    }
    start.push(index.length);
  }
  return { start, index, weight };
}

function resizeAreaFast(src, sw, sh, cn, dw, dh, kx, ky) {
  const out = new Uint8Array(dw * dh * cn);
  const area = kx * ky;
  const inv = f32(1 / area);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      for (let c = 0; c < cn; c++) {
        let sum = 0;
        for (let j = 0; j < ky; j++) {
          let at = ((y * ky + j) * sw + x * kx) * cn + c;
          for (let i = 0; i < kx; i++, at += cn) sum += src[at];
        }
        out[(y * dw + x) * cn + c] = kx === 2 && ky === 2 ? (sum + 2) >> 2 : roundEven(f32(sum * inv));
      }
    }
  }
  return out;
}

/** cv2.resize(..., INTER_AREA) when shrinking in both directions. scaleX/Y = source size per output pixel. */
export function resizeArea(src, sw, sh, cn, dw, dh, scaleX = 1 / (dw / sw), scaleY = 1 / (dh / sh)) {
  const kx = Math.round(scaleX);
  const ky = Math.round(scaleY);
  if (Math.abs(scaleX - kx) < Number.EPSILON && Math.abs(scaleY - ky) < Number.EPSILON) {
    return resizeAreaFast(src, sw, sh, cn, dw, dh, kx, ky);
  }
  const tx = areaTable(sw, dw, scaleX);
  const ty = areaTable(sh, dh, scaleY);
  const rowLen = dw * cn;
  const out = new Uint8Array(dh * rowLen);
  const sum = new Float32Array(rowLen);
  // Horizontal pass of one source row, cached because neighbouring output rows share edge rows.
  const cache = new Map();
  const horizontal = (sy) => {
    let r = cache.get(sy);
    if (r) return r;
    r = new Float32Array(rowLen);
    for (let d = 0; d < dw; d++) {
      for (let c = 0; c < cn; c++) {
        let v = 0;
        for (let k = tx.start[d]; k < tx.start[d + 1]; k++) v = f32(v + f32(src[(sy * sw + tx.index[k]) * cn + c] * tx.weight[k]));
        r[d * cn + c] = v;
      }
    }
    cache.set(sy, r);
    if (cache.size > 4) cache.delete(cache.keys().next().value);
    return r;
  };
  for (let y = 0; y < dh; y++) {
    sum.fill(0);
    for (let k = ty.start[y]; k < ty.start[y + 1]; k++) {
      const r = horizontal(ty.index[k]);
      const b = ty.weight[k];
      for (let i = 0; i < rowLen; i++) sum[i] += f32(b * r[i]);
    }
    for (let i = 0; i < rowLen; i++) out[y * rowLen + i] = Math.min(255, Math.max(0, roundEven(sum[i])));
  }
  return out;
}

/** OpenCV's fixed-point (11 bit) linear weights for one axis: first source index and two weights per output. */
function linearTable(ssize, dsize, scale, horizontal, areaMode) {
  const first = new Int32Array(dsize);
  const w = new Int16Array(dsize * 2);
  for (let d = 0; d < dsize; d++) {
    let fx;
    let sx;
    if (areaMode) {
      // INTER_AREA asked for while one side grows: OpenCV's two-tap stand-in for the area average
      sx = Math.floor(d * scale);
      fx = f32(d + 1 - (sx + 1) / scale);
      fx = fx <= 0 ? 0 : f32(fx - Math.floor(fx));
    } else {
      fx = f32((d + 0.5) * scale - 0.5);
      sx = Math.floor(fx);
      fx = f32(fx - sx);
    }
    if (horizontal && sx < 0) {
      fx = 0;
      sx = 0;
    }
    if (horizontal && sx >= ssize - 1) {
      fx = 0;
      sx = ssize - 1;
    }
    first[d] = sx; // rows keep the fraction at the edges: the outer row is read twice, as OpenCV does
    w[d * 2] = roundEven(f32(f32(1 - fx) * 2048));
    w[d * 2 + 1] = roundEven(f32(fx * 2048));
  }
  return { first, w };
}

/** cv2.resize(..., INTER_LINEAR) on uint8. */
export function resizeLinear(src, sw, sh, cn, dw, dh, scaleX = 1 / (dw / sw), scaleY = 1 / (dh / sh), areaMode = false) {
  const tx = linearTable(sw, dw, scaleX, true, areaMode);
  const ty = linearTable(sh, dh, scaleY, false, areaMode);
  const rowLen = dw * cn;
  const out = new Uint8Array(dh * rowLen);
  const r0 = new Int32Array(rowLen);
  const r1 = new Int32Array(rowLen);
  const horizontal = (sy, r) => {
    const base = Math.min(Math.max(sy, 0), sh - 1) * sw;
    for (let d = 0; d < dw; d++) {
      const s0 = tx.first[d];
      const s1 = Math.min(s0 + 1, sw - 1);
      for (let c = 0; c < cn; c++) {
        r[d * cn + c] = src[(base + s0) * cn + c] * tx.w[d * 2] + src[(base + s1) * cn + c] * tx.w[d * 2 + 1];
      }
    }
  };
  for (let y = 0; y < dh; y++) {
    horizontal(ty.first[y], r0);
    horizontal(ty.first[y] + 1, r1);
    const b0 = ty.w[y * 2];
    const b1 = ty.w[y * 2 + 1];
    for (let i = 0; i < rowLen; i++) {
      // OpenCV's vector code drops 4 bits of each row sum before weighting: (b0*(S0>>4)>>16 + b1*(S1>>4)>>16 + 2) >> 2
      out[y * rowLen + i] = Math.min(255, (((b0 * (r0[i] >> 4)) >> 16) + ((b1 * (r1[i] >> 4)) >> 16) + 2) >> 2);
    }
  }
  return out;
}

/** cv2.cvtColor(BGR2GRAY) of an RGB crop: OpenCV's 15-bit fixed point weights. */
export function cropGray(rgb, width, x, y, w, h) {
  const gray = new Uint8Array(w * h);
  for (let j = 0; j < h; j++) {
    let at = ((y + j) * width + x) * 3;
    for (let i = 0; i < w; i++, at += 3) gray[j * w + i] = (rgb[at + 2] * 3735 + rgb[at + 1] * 19235 + rgb[at] * 9798 + 16384) >> 15;
  }
  return gray;
}

// ---------- face reader input: src/faces.py preprocess ----------

const LUT = MEAN.map((m, c) => Float32Array.from({ length: 256 }, (_, v) => f32(f32(f32(f32(v / 255) - m)) / STD[c])));

/** src/faces.py: INTER_AREA above 224 rows, else INTER_LINEAR. A face taller than 224 but narrower takes OpenCV's mixed path. */
export function resizeFace(gray, w, h) {
  if (h <= FACE_INPUT) return resizeLinear(gray, w, h, 1, FACE_INPUT, FACE_INPUT);
  if (w >= FACE_INPUT) return resizeArea(gray, w, h, 1, FACE_INPUT, FACE_INPUT);
  return resizeLinear(gray, w, h, 1, FACE_INPUT, FACE_INPUT, 1 / (FACE_INPUT / w), 1 / (FACE_INPUT / h), true);
}

/** Gray face (h x w) -> float32 (3, 224, 224), written into out at offset. */
export function preprocessFace(gray, w, h, out, offset = 0) {
  const face = resizeFace(gray, w, h);
  const plane = FACE_INPUT * FACE_INPUT;
  for (let c = 0; c < 3; c++) {
    const lut = LUT[c];
    for (let i = 0; i < plane; i++) out[offset + c * plane + i] = lut[face[i]];
  }
}

export function softmaxRows(logits, n) {
  const probs = [];
  for (let r = 0; r < n; r++) {
    const row = Array.from(logits.subarray(r * 6, r * 6 + 6));
    const max = Math.max(...row);
    const e = row.map((v) => f32(Math.exp(f32(v - max))));
    const total = e.reduce((a, b) => f32(a + b), 0);
    probs.push(Float32Array.from(e, (v) => f32(v / total)));
  }
  return probs;
}

// ---------- face finder: cv2.FaceDetectorYN around the free-size YuNet ----------

/** RGB bytes -> float32 BGR planes, zero padded at the bottom and right to a multiple of 32, as OpenCV does. */
export function detectorInput(rgb, width, height) {
  const pw = Math.ceil(width / 32) * 32;
  const ph = Math.ceil(height / 32) * 32;
  const plane = pw * ph;
  const data = new Float32Array(3 * plane);
  for (let y = 0; y < height; y++) {
    for (let x = 0, at = y * width * 3; x < width; x++, at += 3) {
      const o = y * pw + x;
      data[o] = rgb[at + 2];
      data[plane + o] = rgb[at + 1];
      data[2 * plane + o] = rgb[at];
    }
  }
  return { data, pw, ph };
}

const clip01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

/** YuNet heads -> [x, y, w, h, score] candidates above the threshold, then cv2.dnn.NMSBoxes. */
export function decodeFaces(heads, pw) {
  const boxes = [];
  for (const stride of [8, 16, 32]) {
    const cls = heads[`cls_${stride}`];
    const obj = heads[`obj_${stride}`];
    const bbox = heads[`bbox_${stride}`];
    const cols = pw / stride;
    for (let i = 0; i < cls.length; i++) {
      const score = f32(Math.sqrt(f32(clip01(cls[i]) * clip01(obj[i]))));
      if (score < DETECT_THRESHOLD) continue;
      const row = Math.floor(i / cols);
      const col = i % cols;
      const cx = f32((col + bbox[i * 4]) * stride);
      const cy = f32((row + bbox[i * 4 + 1]) * stride);
      const w = f32(Math.exp(bbox[i * 4 + 2]) * stride);
      const h = f32(Math.exp(bbox[i * 4 + 3]) * stride);
      boxes.push([f32(cx - w / 2), f32(cy - h / 2), w, h, score]);
    }
  }
  const order = boxes.map((_, i) => i).filter((i) => boxes[i][4] > DETECT_THRESHOLD);
  order.sort((a, b) => boxes[b][4] - boxes[a][4] || a - b);
  const kept = [];
  for (const i of order.slice(0, NMS_TOP_K)) {
    const a = boxes[i];
    if (kept.every((k) => overlap(a, boxes[k]) <= NMS_THRESHOLD)) kept.push(i);
  }
  return kept.map((i) => boxes[i]);
}

// OpenCV runs NMS on boxes cut to whole pixels (cv::Rect), so the overlap is measured the same way.
function overlap(a, b) {
  const [ax, ay, aw, ah] = a.slice(0, 4).map(Math.trunc);
  const [bx, by, bw, bh] = b.slice(0, 4).map(Math.trunc);
  const w = Math.min(ax + aw, bx + bw) - Math.max(ax, bx);
  const h = Math.min(ay + ah, by + bh) - Math.max(ay, by);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / (aw * ah + bw * bh - inter);
}

/** src/faces.py FaceDetector.detect: boxes are integer [x, y, w, h] in the frame's own pixels. */
export async function detectBoxes(engine, rgb, width, height) {
  const scale = Math.min(1, MAX_SIDE / Math.max(height, width));
  let small = rgb;
  let sw = width;
  let sh = height;
  if (scale < 1) {
    sw = roundEven(width * scale);
    sh = roundEven(height * scale);
    small = resizeArea(rgb, width, height, 3, sw, sh, 1 / scale, 1 / scale);
  }
  const { data, pw, ph } = detectorInput(small, sw, sh);
  const found = decodeFaces(await engine.detect(data, ph, pw), pw);
  const s32 = f32(scale);
  const boxes = [];
  for (const row of found) {
    const [x, y, w, h] = row.slice(0, 4).map((v) => f32(v / s32));
    const x0 = Math.max(0, Math.trunc(x));
    const y0 = Math.max(0, Math.trunc(y));
    const x1 = Math.min(width, Math.trunc(f32(x + w)));
    const y1 = Math.min(height, Math.trunc(f32(y + h)));
    if (Math.min(x1 - x0, y1 - y0) >= MIN_FACE) boxes.push([x0, y0, x1 - x0, y1 - y0]);
  }
  return boxes;
}

// ---------- reading the faces of one frame, then the clip ----------

/** src/emotion_classifier.py aggregate_group_emotions + the group mix of one frame. */
export function groupMix(probs, boxes) {
  const areas = boxes.map(([, , w, h]) => w * h);
  const total = areas.reduce((a, b) => a + b, 0);
  const group = new Float64Array(6);
  probs.forEach((p, k) => {
    const wt = f32(total === 0 ? 1 / probs.length : areas[k] / total);
    for (let i = 0; i < 6; i++) group[i] += f32(p[i] * wt);
  });
  return group;
}

export function mobScore(group) {
  const valence = dot(group, VALENCE);
  return dot(group, AROUSAL) * 0.6 + Math.abs(Math.min(valence, 0)) * 0.4;
}

const argmax = (a) => a.reduce((best, v, i) => (v > a[best] ? i : best), 0);
const round = (v, digits) => Math.round(v * 10 ** digits) / 10 ** digits;
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

async function readFaces(engine, frame) {
  const { rgb, width, height } = frame;
  const boxes = await detectBoxes(engine, rgb, width, height);
  const probs = [];
  for (let at = 0; at < boxes.length; at += FACE_BATCH) {
    const batch = boxes.slice(at, at + FACE_BATCH);
    const input = new Float32Array(batch.length * 3 * FACE_INPUT * FACE_INPUT);
    batch.forEach(([x, y, w, h], k) => preprocessFace(cropGray(rgb, width, x, y, w, h), w, h, input, k * 3 * FACE_INPUT * FACE_INPUT));
    probs.push(...softmaxRows(await engine.classify(input, batch.length), batch.length));
  }
  return { boxes, probs };
}

/**
 * frames: async iterable of { t, width, height, rgb } (rgb: interleaved bytes, 3 per pixel).
 * Returns what POST /analyze returns. Calls onFrame(count) after each frame; stops at signal.
 */
export async function analyseFrames(frames, engine, { signal, onFrame } = {}) {
  const rows = [];
  const scores = [];
  const groups = [];
  const times = [];
  let opening = null; // mean group mix of the first DRIFT_SECONDS with faces
  for await (const frame of frames) {
    signal?.throwIfAborted();
    const { boxes, probs } = await readFaces(engine, frame);
    const { t, width, height } = frame;
    const row = {
      timestamp: round(t, 3), n_faces: boxes.length, faces: [], mob_score: null, trend_score: null, dominant_emotion: null,
      emotion_probs: null, valence: null, arousal: null, drift: null, latent_z: null, predicted_z: null,
    };
    rows.push(row);
    onFrame?.(rows.length);
    if (!boxes.length) continue;

    const group = groupMix(probs, boxes);
    const mob = mobScore(group);
    scores.push(mob);
    groups.push(group);
    times.push(t);
    if (opening === null && t >= times[0] + DRIFT_SECONDS) {
      opening = meanVectors(groups.filter((_, i) => times[i] < times[0] + DRIFT_SECONDS));
    }
    let drift = null;
    if (opening !== null) {
      const recent = meanVectors(groups.filter((_, i) => times[i] > t - DRIFT_SECONDS));
      drift = Math.min(1, Math.max(0, 0.5 * recent.reduce((s, v, i) => s + Math.abs(v - opening[i]), 0)));
    }
    row.faces = boxes.map(([x, y, w, h], k) => ({
      box: [x / width, y / height, w / width, h / height],
      emotion: EMOTIONS[argmax(probs[k])],
      confidence: Math.max(...probs[k]),
      probs: Array.from(probs[k], (v) => round(v, 4)),
    }));
    row.mob_score = mob;
    row.trend_score = mean(scores.slice(-TREND_FRAMES));
    row.dominant_emotion = EMOTIONS[argmax(group)];
    row.emotion_probs = Object.fromEntries(EMOTIONS.map((e, i) => [e, group[i]]));
    row.valence = dot(group, VALENCE);
    row.arousal = dot(group, AROUSAL);
    row.drift = drift;
  }
  if (!rows.length) throw new Error('No decodable frame in video');
  return { frames: rows, summary: summarise(rows, scores) };
}

const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const meanVectors = (vs) => Array.from({ length: 6 }, (_, i) => mean(vs.map((v) => v[i])));

/** src/inference.py _summary. */
export function summarise(frames, scores) {
  const withFaces = frames.filter((f) => f.n_faces);
  const span = frames.at(-1).timestamp - frames[0].timestamp;
  const summary = {
    total_frames_analyzed: frames.length,
    frames_with_faces: withFaces.length,
    sample_fps: frames.length > 1 && span > 0 ? (frames.length - 1) / span : SAMPLE_FPS,
    peak_mob_score: null, peak_timestamp: null, peak_emotion: null, avg_mob_score: null,
    trajectory_direction: null, max_drift: null, final_drift: null,
  };
  if (!withFaces.length) return summary;
  const peak = withFaces.reduce((best, f) => (f.mob_score > best.mob_score ? f : best));
  Object.assign(summary, {
    peak_mob_score: peak.mob_score, peak_timestamp: peak.timestamp, peak_emotion: peak.dominant_emotion, avg_mob_score: mean(scores),
  });
  if (scores.length >= 3) {
    const third = Math.floor(scores.length / 3);
    const diff = mean(scores.slice(-third)) - mean(scores.slice(0, third));
    summary.trajectory_direction = Math.abs(diff) < STABLE_BAND ? 'stable' : diff > 0 ? 'escalating' : 'de-escalating';
  }
  const drifts = withFaces.map((f) => f.drift).filter((d) => d !== null);
  if (drifts.length) Object.assign(summary, { max_drift: Math.max(...drifts), final_drift: drifts.at(-1) });
  return summary;
}

// ---------- the models, in a worker (engine.worker.js), loaded only when a video is analysed ----------

/** provider: 'auto' (WebGPU if it works, else WASM), 'webgpu' or 'wasm'. Returns { name, detect, classify, release }. */
export async function createEngine(provider = 'auto') {
  if (provider === 'auto' && !globalThis.navigator?.gpu) provider = 'wasm'; // decided here: a worker would see its own navigator
  const worker = new Worker(new URL('./engine.worker.js', import.meta.url), { type: 'module' });
  const waiting = new Map();
  let calls = 0;
  const fail = (message) => {
    for (const { reject } of waiting.values()) reject(new Error(message));
    waiting.clear();
  };
  worker.onmessage = ({ data }) => {
    const call = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.error) call?.reject(new Error(data.error));
    else call?.resolve(data);
  };
  worker.onerror = (e) => fail(e.message || 'The model worker stopped.');
  const call = (message, transfer = []) =>
    new Promise((resolve, reject) => {
      waiting.set(++calls, { resolve, reject });
      worker.postMessage({ id: calls, ...message }, transfer);
    });
  try {
    const { name } = await call({ op: 'create', provider });
    return {
      name,
      detect: async (data, height, width) => (await call({ op: 'detect', data, height, width }, [data.buffer])).heads,
      classify: async (data, n) => (await call({ op: 'classify', data, n }, [data.buffer])).logits,
      release: () => worker.terminate(), // ends the worker and frees both sessions
    };
  } catch (err) {
    worker.terminate();
    throw err;
  }
}

// ---------- reading a video file by seeking ----------

export class VideoError extends Error {}
const CANT_OPEN =
  "This browser can't open this video. Try an MP4 (H.264) or WebM file, or convert the video first.";

// Seeking to exactly t can land on the frame before it (times are floats); a nudge of 2 ms lands on the frame stamped t.
const SEEK_NUDGE = 0.002;

const once = (target, ok, bad, ms) =>
  new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(reject, new VideoError(CANT_OPEN)), ms);
    const finish = (fn, v) => {
      clearTimeout(timer);
      target.removeEventListener(ok, onOk);
      target.removeEventListener(bad, onBad);
      fn(v);
    };
    const onOk = () => finish(resolve);
    const onBad = () => finish(reject, new VideoError(CANT_OPEN));
    target.addEventListener(ok, onOk);
    target.addEventListener(bad, onBad);
  });

/** Shows the frame at time t and returns its own timestamp (the container's, as OpenCV reports it). */
async function seek(video, t) {
  const shown = video.requestVideoFrameCallback
    ? new Promise((resolve) => video.requestVideoFrameCallback((_, meta) => resolve(meta.mediaTime)))
    : null;
  const seeked = once(video, 'seeked', 'error', 10000);
  video.currentTime = t + SEEK_NUDGE;
  await seeked;
  if (!shown) return video.currentTime;
  const stamp = await Promise.race([shown, new Promise((r) => setTimeout(() => r(null), 150))]);
  return stamp ?? video.currentTime;
}

/** src/inference.py sampling: the first frame at 0, then the first frame at or after each 1/fps step. */
async function* videoFrames(video, fps, signal) {
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  try {
    let next = 0; // the next sample time, as in src/inference.py
    let probe = 0; // where we look; steps ahead of next while the video still shows an old frame
    let last = -Infinity;
    for (let first = true; probe < video.duration; first = false) {
      signal?.throwIfAborted();
      const stamp = await seek(video, probe);
      const t = first ? 0 : stamp;
      if (!first && !(t > last + 1e-6 && t >= next - 1e-6)) {
        probe += 1 / fps; // the same frame again, or the last frame before the end
        continue;
      }
      ctx.drawImage(video, 0, 0);
      const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      const rgb = new Uint8Array(canvas.width * canvas.height * 3);
      for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
        rgb[j] = rgba[i];
        rgb[j + 1] = rgba[i + 1];
        rgb[j + 2] = rgba[i + 2];
      }
      last = t;
      next = Math.max(next + 1 / fps, t);
      probe = next;
      yield { t, width: canvas.width, height: canvas.height, rgb };
    }
  } finally {
    canvas.width = canvas.height = 0; // frees the pixel buffer
  }
}

/**
 * Analyse a video file in the browser. provider: 'auto' (WebGPU, else WASM), 'webgpu' or 'wasm'.
 * Returns { result, info } where result is shaped like POST /analyze.
 * onProgress({ phase: 'models' | 'frames', done, total }); signal cancels (AbortError).
 */
export async function analyseVideo(file, { provider = 'auto', signal, onProgress } = {}) {
  const video = document.createElement('video');
  const url = URL.createObjectURL(file);
  let engine;
  try {
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.src = url;
    await once(video, 'loadeddata', 'error', 15000);
    if (!video.videoWidth || !Number.isFinite(video.duration) || video.duration <= 0) throw new VideoError(CANT_OPEN);
    if (video.duration > MAX_SECONDS) {
      throw new VideoError(`This video is ${Math.round(video.duration)} s long. The browser version reads up to ${MAX_SECONDS} s.`);
    }
    signal?.throwIfAborted();
    onProgress?.({ phase: 'models', done: 0, total: 1 });
    engine = await createEngine(provider);
    signal?.throwIfAborted();
    const started = performance.now();
    const total = Math.floor(video.duration * SAMPLE_FPS) + 1;
    const result = await analyseFrames(videoFrames(video, SAMPLE_FPS, signal), engine, {
      signal,
      onFrame: (done) => onProgress?.({ phase: 'frames', done, total: Math.max(total, done) }),
    });
    return { result, info: { provider: engine.name, seconds: (performance.now() - started) / 1000 } };
  } finally {
    engine?.release();
    video.removeAttribute('src');
    video.load(); // lets the decoder go
    URL.revokeObjectURL(url);
  }
}

// The forecaster (VAE + LSTM) is left out: nothing on the page reads latent_z or predicted_z, so they stay null here.
