# Mobber

Upload a video of a group or crowd and get its emotions over time: a box and emotion for each face, the group's emotion mix, a tension score, and how far the mood has drifted from the opening seconds.

This is a research project. The pipeline runs end to end, but **its mood readings aren't reliable on real crowds yet**. See [Limits](#limits).

## How it works

```
Video, sampled 5 times a second
  -> YuNet finds faces (16 px or larger)
  -> MobileViT-XXS student gives 6 emotion scores per face
  -> average per frame, weighted by face size
  -> tension score, valence, arousal and drift
  -> GroupVAE (6 numbers to 4) and an LSTM that guesses the next 0.2 s
```

- **Tension** = arousal x 0.6 + negative valence x 0.4, from 0 to 0.616. It follows arousal, so an all-happy crowd (0.288) scores above an all-sad one (0.090).
- **Drift** compares the last 3 seconds with the first 3 seconds, from 0 to 1.
- Faces are never identified.

## Run it

Needs Python 3.13 and Node.js. The ONNX models are in the repo, and no GPU is needed.

```bash
python scripts/setup.py
```

Start the API on Windows with `.venv\Scripts\python -m app.main`, or elsewhere with `.venv/bin/python -m app.main`. Then start the page:

```bash
cd web
npm run dev
```

Open http://localhost:5173. The page opens on a saved analysis of one of two 15 s sample clips (`web/public/sample.webm` and `sample2.webm`, each with a `.json`). Its numbers are read from `results/` when the page is built.

"Use your own video" runs in the browser, with no server: the video never leaves the computer. It reads up to 2 minutes, five frames a second, on the graphics chip (WebGPU) if the browser has one, else on one CPU thread (WASM), and shows progress with a Cancel button. The browser must be able to play the file (MP4 with H.264 and WebM usually work). The first run loads about 33 MB with WebGPU (models and runtime) or about 19 MB on a CPU-only browser. `web/src/analyse.js` repeats `src/inference.py` and `src/faces.py` step by step: on the same frames it gives the same faces and emotions. Browsers decode video slightly differently from OpenCV, and on the two samples that alone changed the top emotion of 13% and 17% of faces. `tests/test_web_analyse.py` checks its resizing against OpenCV. The face finder it runs is `models/yunet.onnx` with a free input size, made by `python -m scripts.export_web_models` (needs the training packages); this is what lets portrait and small videos run without shrinking their faces.

The API is only needed for research and scripts: it runs on port 8000, with docs at `/docs`. To put the page on any static host, run `npm run build` in `web/` and copy `web/dist/`; links are relative, so a sub-path works. No server is needed.

To run the API in Docker instead (the page is not included):

```bash
docker build -t mobber .
docker run -p 8000:7860 mobber
```

`POST /analyze` takes one MP4, AVI, MOV, WebM or MKV file, up to 200 MB. `GET /health` returns `{"status": "ok"}`.

## Results so far

FER2013 scores are on its validation images (6 emotions, disgust left out). Those images were also used to choose the best epoch, so the student's score is slightly generous. Of the 3,533 images, 265 are exact copies of training images; without them the student gets 68.5% and the teacher 69.1% ([diagnosis.json](results/diagnosis.json), `python -m scripts.diagnose_faces controls`). The test images haven't been used.

| Check | Result | File |
|---|---|---|
| Teacher (ViT-base) | 70.5% accuracy, 0.691 macro F1 | [student.json](results/student.json) |
| Student | 70.6% accuracy, 0.692 macro F1 | [student.json](results/student.json) |
| Student as ONNX | Same accuracy, 4 MB, 8.9 ms per face on a CPU | [student_onnx.json](results/student_onnx.json) |
| LSTM, next 0.2 s | Error 0.289; average of the last 2 s 0.303; repeating the last value 0.414 | [sequence.json](results/sequence.json) |

The LSTM is tested on 4 videos of events it never trained on, and it barely beats the simple average.

## Limits

- **Small faces:** accuracy falls sharply on the small, blurred faces found in crowds.
- **Crowd mood:** the model calls most of our 22 crowd clips sad, although most show parades and festivals. Our student calls 45% of the faces in them sad; a ready-made model trained on other photos calls 3% sad and 74% neutral ([diagnosis.json](results/diagnosis.json)). Nobody has rated those clips yet, so we don't know which is closer, and there is no crowd accuracy to report.
- **Averaging:** large faces dominate, and a crowd split between moods looks neutral.
- **Faces only:** the scene, body language and sound are ignored.
- **Distillation:** we haven't trained a student without the teacher, so we don't know whether the teacher helped.

## Train it

`python scripts/setup.py --train` installs the training packages. You also need the teacher weights, `model2.pth` (Git LFS). Run these from the repo root with the Python in `.venv`:

```bash
python -m scripts.check_teacher      # find the teacher's label order
python -m scripts.train_student      # downloads FER2013 on first use
python -m scripts.export_student
python -m scripts.extract_sequences  # downloads the videos in data/videos.csv
python -m scripts.train_sequence     # VAE and LSTM, split by event
python -m pytest
```

Add `--alpha 0 --beta 0 --name student_plain` to `train_student` to train without the teacher.

`data/videos.csv` lists the 22 Wikimedia Commons clips with their authors and licences. The clips themselves aren't in the repo.

## Folders

| Folder | Contents |
|---|---|
| `src/` | Models, face detection and the video pipeline |
| `app/`, `web/` | API and web page |
| `scripts/`, `notebooks/` | Setup, training and checks |
| `models/`, `results/` | ONNX models and measured results |
| `app.py`, `your_emotion_script.py` | The original single-photo Flask app |

Credits are in [cite.md](cite.md).
