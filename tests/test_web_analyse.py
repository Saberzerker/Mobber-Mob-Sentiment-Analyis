"""The browser pipeline (web/src/analyse.js) must do what OpenCV does: same resizing, same face finder."""
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from scripts.export_web_models import OUTPUT, SOURCE, free_size
from src.faces import FaceDetector

SAMPLE = Path("web/public/sample2.webm")
needs_models = pytest.mark.skipif(not (SOURCE.exists() and OUTPUT.exists()), reason="models are missing")


def test_committed_free_size_model_is_what_the_script_makes(tmp_path):
    if not (SOURCE.exists() and OUTPUT.exists()):
        pytest.skip("models are missing")
    made = tmp_path / "y.onnx"
    onnx.save(free_size(onnx.load(SOURCE)), made)
    assert made.read_bytes() == OUTPUT.read_bytes()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_resizing_and_grey_match_opencv_exactly(tmp_path):
    rng = np.random.default_rng(1)
    cases, blob = [], bytearray()

    def add(name, kind, img, out, **extra):
        cases.append(dict(name=name, kind=kind, sw=img.shape[1], sh=img.shape[0], cn=1 if img.ndim == 2 else 3,
                          dw=out.shape[1], dh=out.shape[0], at=len(blob), n_in=img.size, n_out=out.size, **extra))
        blob.extend(img.tobytes())
        blob.extend(out.tobytes())

    for h, w in [(300, 300), (231, 240), (500, 200), (448, 448), (224, 224), (100, 90), (48, 48), (30, 17), (200, 400)]:
        face = rng.integers(0, 256, (h, w), dtype=np.uint8)
        interp = cv2.INTER_AREA if h > 224 else cv2.INTER_LINEAR
        add(f"face {h}x{w}", "face", face, cv2.resize(face, (224, 224), interpolation=interp))
    for h, w, scale in [(1080, 1920, 1280 / 1920), (1920, 1080, 1280 / 1920), (1500, 1300, 1280 / 1500)]:
        frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        add(f"frame {h}x{w}", "frame", frame, cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), fx=scale)
    bgr = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    add("grey", "gray", np.ascontiguousarray(bgr[:, :, ::-1]), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))  # input is RGB

    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "cases.bin").write_bytes(bytes(blob))
    run = subprocess.run(["node", "tests/web_resize_check.mjs", str(tmp_path)], capture_output=True, text=True, check=True)
    results = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(results) == len(cases)
    assert [r for r in results if r["differ"]] == []


def _decode(outputs, padded_width):
    """YuNet heads -> OpenCV's boxes, as web/src/analyse.js decodes them (NMS on whole-pixel boxes)."""
    boxes, scores = [], []
    for stride in (8, 16, 32):
        cls, obj, bbox = (outputs[f"{k}_{stride}"][0] for k in ("cls", "obj", "bbox"))
        score = np.sqrt(cls[:, 0].clip(0, 1) * obj[:, 0].clip(0, 1))
        for i in np.where(score >= 0.6)[0]:
            row, col = divmod(i, padded_width // stride)
            cx, cy = (col + bbox[i, 0]) * stride, (row + bbox[i, 1]) * stride
            w, h = np.exp(bbox[i, 2]) * stride, np.exp(bbox[i, 3]) * stride
            boxes.append([cx - w / 2, cy - h / 2, w, h])
            scores.append(float(score[i]))
    ints = [[int(v) for v in b] for b in boxes]
    keep = cv2.dnn.NMSBoxes(ints, scores, 0.6, 0.3)
    return [boxes[i] for i in np.array(keep).ravel()]


@needs_models
@pytest.mark.skipif(not SAMPLE.exists(), reason="sample clip is missing")
@pytest.mark.parametrize("shape", ["landscape", "portrait", "small", "four_by_three"])
def test_free_size_finder_agrees_with_opencv(shape):
    cap = cv2.VideoCapture(str(SAMPLE))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 135)
    frame = cap.read()[1]
    frame = {
        "landscape": frame,
        "portrait": frame[:, 300:705],
        "small": cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA),
        "four_by_three": frame[:, 100:1060],
    }[shape]
    height, width = frame.shape[:2]
    padded = cv2.copyMakeBorder(frame, 0, -height % 32, 0, -width % 32, cv2.BORDER_CONSTANT)
    session = ort.InferenceSession(str(OUTPUT), providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    heads = dict(zip(names, session.run(None, {"input": padded.transpose(2, 0, 1)[None].astype(np.float32)})))
    ours = _decode(heads, padded.shape[1])

    net = cv2.FaceDetectorYN.create(str(SOURCE), "", (width, height), 0.6)
    _, found = net.detect(frame)
    theirs = [] if found is None else found[:, :4].tolist()
    assert len(theirs) >= 3  # the crops really contain faces
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert np.allclose(a, b, atol=0.01)
    # and src/faces.py's own box rule gives faces at this size too
    assert FaceDetector(SOURCE).detect(frame)
