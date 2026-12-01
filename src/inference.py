import numpy as np
import onnxruntime as ort
import cv2
from deepface import DeepFace
from PIL import Image
from torchvision import transforms
from src.emotion_classifier import EMOTION_LABELS, aggregate_group_emotions, compute_mob_score

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class MobberPipeline:
    def __init__(self, student_path, vae_path, lstm_path):
        self.student = ort.InferenceSession(student_path)
        self.vae = ort.InferenceSession(vae_path)
        self.lstm = ort.InferenceSession(lstm_path)
        self.window_size = 10
        self.z_buffer = []
        self.score_buffer = []
        self.trend_window = 5

    def _compute_trend(self, current_score):
        self.score_buffer.append(current_score)
        if len(self.score_buffer) < 2:
            return {"trend_score": round(current_score, 4), "trend_direction": "stable"}
        recent = self.score_buffer[-self.trend_window:]
        avg = float(np.mean(recent))
        if len(self.score_buffer) >= 3:
            early_avg = float(np.mean(self.score_buffer[-3 * self.trend_window : -self.trend_window])) if len(self.score_buffer) >= 2 * self.trend_window else float(np.mean(self.score_buffer[: len(self.score_buffer) // 2]))
            direction = "escalating" if avg > early_avg * 1.05 else "de-escalating" if avg < early_avg * 0.95 else "stable"
        else:
            direction = "stable"
        return {"trend_score": round(avg, 4), "trend_direction": direction}

    def _extract_faces(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            faces = DeepFace.extract_faces(
                img_path=rgb, detector_backend="retinaface", enforce_detection=False, align=False
            )
        except Exception:
            return [], []
        crops, areas = [], []
        for f in faces:
            fa = f["facial_area"]
            w, h = fa["w"], fa["h"]
            face_img = f["face"]
            if isinstance(face_img, np.ndarray) and face_img.max() <= 1.0:
                face_img = (face_img * 255).astype(np.uint8)
            if not isinstance(face_img, np.ndarray):
                continue
            crops.append(face_img)
            areas.append(w * h)
        return crops, areas

    def _classify_faces(self, crops):
        all_probs = []
        for crop in crops:
            pil = Image.fromarray(crop)
            tensor = TRANSFORM(pil).unsqueeze(0).numpy().astype(np.float32)
            out = self.student.run(None, {"input": tensor})[0]
            exp_out = np.exp(out[0] - np.max(out[0]))
            probs = exp_out / exp_out.sum()
            all_probs.append(probs[:6])
        return all_probs

    def _encode_vae(self, group_emotions):
        # VAE ONNX outputs: [0]=recon, [1]=mu, [2]=logvar, [3]=z
        outputs = self.vae.run(None, {"input": group_emotions.reshape(1, 6).astype(np.float32)})
        z = outputs[3]
        return z[0]

    def _predict_trajectory(self, z_buffer):
        if len(z_buffer) < self.window_size:
            return None
        seq = np.array(z_buffer[-self.window_size:]).reshape(1, self.window_size, -1).astype(np.float32)
        pred = self.lstm.run(None, {"input": seq})[0]
        return pred[0]

    def process_frame(self, frame):
        crops, areas = self._extract_faces(frame)
        if not crops:
            return None

        face_probs = self._classify_faces(crops)
        group_probs = aggregate_group_emotions(face_probs, areas)
        mob_score = compute_mob_score(group_probs)
        dominant_idx = int(np.argmax(group_probs))
        dominant_emotion = EMOTION_LABELS[dominant_idx]

        z = self._encode_vae(group_probs)
        self.z_buffer.append(z)
        predicted_z = self._predict_trajectory(self.z_buffer)

        trend = self._compute_trend(mob_score)

        return {
            "mob_score": round(mob_score, 4),
            "dominant_emotion": dominant_emotion,
            "emotion_probs": {e: round(float(group_probs[i]), 4) for i, e in enumerate(EMOTION_LABELS)},
            "latent_z": z.tolist(),
            "predicted_z": predicted_z.tolist() if predicted_z is not None else None,
            "trend_score": trend["trend_score"],
            "trend_direction": trend["trend_direction"],
            "n_faces": len(crops),
        }

    def process_video(self, video_path, fps=10):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(orig_fps / fps)) if orig_fps > 0 else 1
        self.z_buffer = []
        self.score_buffer = []
        results = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                timestamp = frame_idx / orig_fps if orig_fps > 0 else frame_idx / fps
                result = self.process_frame(frame)
                if result:
                    result["timestamp"] = round(timestamp, 2)
                    results.append(result)
            frame_idx += 1

        cap.release()

        if results:
            peak = max(results, key=lambda r: r["mob_score"])
            summary = {
                "total_frames_analyzed": len(results),
                "peak_mob_score": peak["mob_score"],
                "peak_timestamp": peak["timestamp"],
                "peak_emotion": peak["dominant_emotion"],
                "avg_mob_score": round(np.mean([r["mob_score"] for r in results]), 4),
                "trajectory_direction": (
                    "escalating" if results[-1]["mob_score"] > results[0]["mob_score"] else "de-escalating"
                ),
            }
        else:
            summary = {"error": "No faces detected in any frame"}

        return {"frames": results, "summary": summary}
