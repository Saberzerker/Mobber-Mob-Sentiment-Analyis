# Mobber — Crowd Emotion & Tension Trajectory Analyzer

A three-stage pipeline that transforms video of crowds into real-time mob tension trajectories using knowledge-distilled face classification, variational autoencoding, and LSTM prediction.

## Architecture

```
Video Frame
    │
    ▼
[DeepFace RetinaFace] ── face detection
    │
    ▼
[MobileViT-XXS Student] ── per-face emotion classification (6 classes)
    │
    ▼
[Area-weighted aggregation] ── 6D group emotion vector per frame
    │
    ▼
[GroupVAE] ── compress to z=8 latent state
    │
    ▼
[TrajectoryLSTM] ── predict next latent state from window of 10 frames
    │
    ▼
Mob Score = (arousal × 0.6) + (|negative_valence| × 0.4)
```

### Models

| Model | Purpose | Params | Format |
|-------|---------|--------|--------|
| **GroupVAE** | Compress 6D group emotion → z=8 latent | ~2K | `vae.onnx` |
| **TrajectoryLSTM** | Predict future crowd state | ~10K | `trajectory.onnx` |
| **MobileViT-XXS Student** | Lightweight face emotion classifier | ~1.2M | `student.onnx` |

The student is distilled from a ViT-base teacher (86M params) using soft targets + feature matching, achieving ~70x compression for edge deployment.

## Quick Start

### Prerequisites

- Python 3.9+
- ONNX model files (see Training below)

### Backend

```bash
pip install -r requirements.txt

# Option A: Local ONNX files
cp /path/to/vae.onnx models/
cp /path/to/student.onnx models/
cp /path/to/trajectory.onnx models/

# Option B: Download from HuggingFace Hub
export HF_MODEL_REPO=YOUR_USERNAME/mobber-models

python -m app.main
```

Backend runs at `http://localhost:8000`. Swagger docs at `/docs`.

### Frontend

```bash
cd web
npm install
npm run dev
```

Frontend runs at `http://localhost:5173` and proxies API requests to the backend.

## Training

Open `notebooks/training.ipynb` in Google Colab (free T4 GPU). The notebook:

1. Generates synthetic crowd emotion data (replace with real annotations)
2. Trains GroupVAE with beta-annealed KL loss
3. Trains TrajectoryLSTM on VAE latent sequences
4. Loads your existing ViT teacher (`model2.pth`)
5. Distills into MobileViT-XXS student
6. Validates teacher vs student accuracy/latency
7. Exports all models as ONNX

**To use real data:** Replace `generate_synthetic_vad_sequences()` with your annotated video frames. Replace `SyntheticFERDataset` with FER2013 or AffectNet. See Cell 10 in the notebook for dataset integration points.

### Upload models to HuggingFace Hub

```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli upload YOUR_USERNAME/mobber-models ./models/
```

## Deployment

| Component | Platform | Cost |
|-----------|----------|------|
| Models | HuggingFace Hub | Free |
| Backend | HuggingFace Spaces (CPU Basic) | Free |
| Frontend | Vercel | Free |

### Deploy backend to HF Spaces

Create a `Dockerfile` in your HF Spaces repo:

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV HF_MODEL_REPO=YOUR_USERNAME/mobber-models
CMD ["python", "-m", "app.main"]
```

### Deploy frontend to Vercel

```bash
cd web
npm run build
# Deploy via Vercel CLI or GitHub integration
# Set VITE_API_URL to your HF Spaces URL
```

## API

### POST /analyze

Upload a video file for analysis.

```bash
curl -X POST -F "file=@crowd_video.mp4" http://localhost:8000/analyze
```

Response:

```json
{
  "frames": [
    {
      "timestamp": 0.0,
      "mob_score": 0.2341,
      "dominant_emotion": "neutral",
      "vad": {"angry": 0.05, "fearful": 0.05, "happy": 0.1, "neutral": 0.7, "sad": 0.05, "surprised": 0.05},
      "n_faces": 12,
      "latent_z": [...],
      "predicted_z": [...]
    }
  ],
  "summary": {
    "total_frames_analyzed": 45,
    "peak_mob_score": 0.7821,
    "peak_timestamp": 3.5,
    "peak_emotion": "angry",
    "avg_mob_score": 0.3456,
    "trajectory_direction": "escalating"
  }
}
```

### GET /health

Returns `{"status": "ok"}`.

## VAD Mapping

Standard Valence-Arousal-Dominance values from Russell & Mehrabian (1977):

| Emotion | Valence | Arousal | Dominance |
|---------|---------|---------|-----------|
| angry | -0.43 | 0.67 | 0.34 |
| fearful | -0.64 | 0.60 | -0.43 |
| happy | 0.76 | 0.48 | 0.35 |
| neutral | 0.00 | 0.00 | 0.00 |
| sad | -0.63 | -0.27 | -0.33 |
| surprised | 0.40 | 0.67 | -0.13 |

**Mob score formula:** `(arousal × 0.6) + (|negative_valence| × 0.4)` — range [0, 1]. Higher = more agitated crowd.

## Project Structure

```
├── notebooks/
│   └── training.ipynb          # Colab training notebook
├── src/
│   ├── emotion_classifier.py   # ViT teacher + VAD utilities
│   ├── vae.py                  # GroupVAE model
│   ├── trajectory.py           # TrajectoryLSTM model
│   ├── distillation.py         # KD training loop
│   └── inference.py            # ONNX inference pipeline
├── app/
│   ├── main.py                 # FastAPI server
│   └── inference.py            # Model loading + pipeline init
├── web/
│   ├── src/
│   │   ├── App.jsx             # React frontend
│   │   └── App.css             # Styles
│   ├── package.json
│   └── vite.config.js
├── models/
│   └── .gitkeep                # ONNX files (on HF Hub, not in repo)
├── your_emotion_script.py      # Original single-frame analyzer
├── app.py                      # Original Flask app
├── model2.pth                  # Pre-trained ViT teacher weights
├── requirements.txt
├── cite.md                     # Credits & references
└── README.md
```

## Tech Stack

- **Face Detection:** DeepFace (RetinaFace backend)
- **Teacher Model:** ViT-base-patch16-224 (HuggingFace Transformers, 7-class)
- **Student Model:** MobileViT-XXS (knowledge-distilled, 6-class)
- **Latent Compression:** GroupVAE (6D emotion probs → z=8, beta-annealed KL)
- **Trajectory Prediction:** 2-layer LSTM (hidden=32, window=10)
- **Inference:** ONNX Runtime (CPU-only, no GPU needed)
- **Backend:** FastAPI + Uvicorn
- **Frontend:** React + Vite + Recharts
- **Deployment:** HuggingFace Spaces + Vercel

## Credits

See [cite.md](cite.md) for full list of referenced repositories and papers.
