// Pure helpers, no bundler features, so node can check them against sample.json.
export const LABELS = ['angry', 'fearful', 'happy', 'neutral', 'sad', 'surprised']; // order of every probs array
export const ORDER = ['happy', 'surprised', 'angry', 'sad', 'fearful', 'neutral']; // order shown on the page
export const COLORS = {
  happy: '#f2a600',
  surprised: '#00b894',
  angry: '#ec4647',
  sad: '#257de0',
  fearful: '#ee7fac',
  neutral: '#a4abb1',
};

// Same weighting as aggregate_group_emotions: each face counts by its box area, or equally.
export function groupMix(faces, equal = false) {
  const weights = faces.map((f) => (equal ? 1 : f.box[2] * f.box[3]));
  const total = weights.reduce((a, b) => a + b, 0);
  const mix = Object.fromEntries(LABELS.map((e) => [e, 0]));
  if (!faces.length) return mix;
  faces.forEach((f, i) => {
    const w = total ? weights[i] / total : 1 / faces.length;
    LABELS.forEach((e, k) => {
      mix[e] += f.probs[k] * w;
    });
  });
  return mix;
}

export const pct = (v, digits = 0) => `${(v * 100).toFixed(digits)}%`;

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : null;
};

// Median face width in the video's own pixels, over the given frames.
export const medianFaceWidth = (frames, videoWidth) => median(frames.flatMap((f) => f.faces.map((x) => x.box[2] * videoWidth)));

// The frame a sample opens on: after the first seconds, the one whose face count is nearest the median.
export function startFrame(result, after = 3) {
  const withFaces = result.frames.filter((f) => f.n_faces > 0);
  const late = withFaces.filter((f) => f.timestamp >= after);
  const pool = late.length ? late : withFaces;
  if (!pool.length) return null;
  const mid = median(pool.map((f) => f.n_faces));
  return pool.reduce((best, f) => (Math.abs(f.n_faces - mid) < Math.abs(best.n_faces - mid) ? f : best));
}
