import cv2
import numpy as np
import onnxruntime as ort

from src.emotion_classifier import (
    EMOTION_LABELS,
    VAD_MAP,
    aggregate_group_emotions,
    compute_mob_score,
)
from src.faces import FaceDetector, preprocess

WINDOW = 10  # LSTM context frames
TREND_FRAMES = 5
FACE_BATCH = 8  # bounds memory in dense crowds
DRIFT_SECONDS = 3.0
STABLE_BAND = 0.02
_VALENCE = np.array([VAD_MAP[e]["valence"] for e in EMOTION_LABELS])
_AROUSAL = np.array([VAD_MAP[e]["arousal"] for e in EMOTION_LABELS])


def _session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _source_fps(source_fps, fps):
    """Valid source fps, else assume the requested rate. Some WebM files report 1000."""
    return source_fps if np.isfinite(source_fps) and 1.0 <= source_fps <= 240.0 else float(fps)


class MobberPipeline:
    def __init__(self, student_path, vae_path, lstm_path, detector_path):
        self.student = _session(student_path)
        self.vae = _session(vae_path)
        self.lstm = _session(lstm_path)
        self.detector_path = str(detector_path)

    def _analyse_faces(self, frame, boxes):
        """-> (group vector, per-face probs) for the faces in one frame."""
        logits = []
        for start in range(0, len(boxes), FACE_BATCH):
            crops = [preprocess(frame[y : y + h, x : x + w]) for x, y, w, h in boxes[start : start + FACE_BATCH]]
            logits.append(self.student.run(None, {"input": np.stack(crops)})[0])
        probs = _softmax(np.concatenate(logits))
        group = aggregate_group_emotions(list(probs), [w * h for _, _, w, h in boxes])
        return group, probs

    def analyse_video(self, path, fps=5):
        """Yield (t, (height, width), boxes, group, probs) per sampled frame; group and probs are None without faces."""
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open video")
            src_fps = _source_fps(cap.get(cv2.CAP_PROP_FPS), fps)
            detector = FaceDetector(self.detector_path)  # per call: not thread-safe
            t = next_sample = 0.0
            first = True
            while cap.grab():
                # Container timestamps, because the reported fps can be wrong or variable.
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                t = 0.0 if first else stamp if stamp > t else t + 1 / src_fps
                first = False
                if t < next_sample - 1e-6:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                next_sample = max(next_sample + 1 / fps, t)
                boxes = detector.detect(frame)
                group, probs = self._analyse_faces(frame, boxes) if boxes else (None, None)
                yield t, frame.shape[:2], boxes, group, probs
        finally:
            cap.release()

    def process_video(self, path, fps=5):
        frames = []
        scores, groups, times = [], [], []  # one entry per frame with faces
        window = []  # consecutive latent vectors
        opening = None  # mean group vector of the first DRIFT_SECONDS with faces
        for t, (height, width), boxes, group, probs in self.analyse_video(path, fps):
            row = dict.fromkeys(
                ["mob_score", "trend_score", "dominant_emotion", "emotion_probs", "valence", "arousal",
                 "drift", "latent_z", "predicted_z"]
            )
            row.update(timestamp=round(t, 3), n_faces=len(boxes), faces=[])
            frames.append(row)
            if not boxes:
                window = []
                continue

            mob = compute_mob_score(group)
            scores.append(mob)
            groups.append(group)
            times.append(t)
            z = self.vae.run(None, {"input": group[None].astype(np.float32)})[0][0]
            window.append(z)
            window = window[-WINDOW:]
            predicted = None
            if len(window) == WINDOW:
                x = np.stack(window)[None].astype(np.float32)
                predicted = self.lstm.run(None, {"input": x})[0][0].tolist()

            t0 = times[0]
            if opening is None and t >= t0 + DRIFT_SECONDS:
                opening = np.mean([g for g, ts in zip(groups, times) if ts < t0 + DRIFT_SECONDS], axis=0)
            drift = None
            if opening is not None:
                recent = np.mean([g for g, ts in zip(groups, times) if ts > t - DRIFT_SECONDS], axis=0)
                drift = float(np.clip(0.5 * np.abs(recent - opening).sum(), 0.0, 1.0))

            row.update(
                faces=[
                    {
                        "box": [x / width, y / height, w / width, h / height],
                        "emotion": EMOTION_LABELS[int(p.argmax())],
                        "confidence": float(p.max()),
                        "probs": [round(float(v), 4) for v in p],
                    }
                    for (x, y, w, h), p in zip(boxes, probs)
                ],
                mob_score=mob,
                trend_score=float(np.mean(scores[-TREND_FRAMES:])),
                dominant_emotion=EMOTION_LABELS[int(group.argmax())],
                emotion_probs={e: float(group[i]) for i, e in enumerate(EMOTION_LABELS)},
                valence=float(group @ _VALENCE),
                arousal=float(group @ _AROUSAL),
                drift=drift,
                latent_z=z.tolist(),
                predicted_z=predicted,
            )

        if not frames:
            raise ValueError("No decodable frame in video")
        return {"frames": frames, "summary": self._summary(frames, scores, fps)}

    @staticmethod
    def _summary(frames, scores, fps):
        with_faces = [f for f in frames if f["n_faces"]]
        span = frames[-1]["timestamp"] - frames[0]["timestamp"]
        summary = {
            "total_frames_analyzed": len(frames),
            "frames_with_faces": len(with_faces),
            "sample_fps": float((len(frames) - 1) / span) if len(frames) > 1 and span > 0 else float(fps),
            "peak_mob_score": None,
            "peak_timestamp": None,
            "peak_emotion": None,
            "avg_mob_score": None,
            "trajectory_direction": None,
            "max_drift": None,
            "final_drift": None,
        }
        if not with_faces:
            return summary
        peak = max(with_faces, key=lambda f: f["mob_score"])
        summary.update(
            peak_mob_score=peak["mob_score"],
            peak_timestamp=peak["timestamp"],
            peak_emotion=peak["dominant_emotion"],
            avg_mob_score=float(np.mean(scores)),
        )
        if len(scores) >= 3:
            third = len(scores) // 3
            diff = float(np.mean(scores[-third:]) - np.mean(scores[:third]))
            summary["trajectory_direction"] = (
                "stable" if abs(diff) < STABLE_BAND else "escalating" if diff > 0 else "de-escalating"
            )
        drifts = [f["drift"] for f in with_faces if f["drift"] is not None]
        if drifts:
            summary.update(max_drift=max(drifts), final_drift=drifts[-1])
        return summary
