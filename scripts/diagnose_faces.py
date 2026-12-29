"""Find out why crowd readings are bad: teacher, student, face crops and averaging. No training.

Run: python -m scripts.diagnose_faces extract   # faces from the clips in data/videos.csv, cached in runs/
     python -m scripts.diagnose_faces labelled  # FER2013 validation, never the test split
     python -m scripts.diagnose_faces crowd     # the cached clip faces
     python -m scripts.diagnose_faces compare   # needs the ready-made model below
     python -m scripts.diagnose_faces controls  # repeated photos, and the crop test's own resizing
The last four write their part of results/diagnosis.json. FERPlus votes come from
https://github.com/microsoft/FERPlus (fer2013new.csv in data/ferplus/).
The ready-made model is HSEmotion enet_b0_8_best_vgaf.onnx (Apache 2.0) in data/ready_made/, from
https://github.com/HSE-asavchenko/face-emotion-recognition.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from src.emotion_classifier import EMOTION_LABELS
from src.faces import FaceDetector, preprocess
from src.fer2013 import CSV_PATH, SPLITS, drop_disgust, load_split, teacher_to_student
from src.student import EmotionStudent
from src.teacher import EmotionViT

OUT = Path("results/diagnosis.json")
CACHE = Path("runs/diagnosis")
FERPLUS = Path("data/ferplus/fer2013new.csv")
FERPLUS_TO_6 = {"neutral": 3, "happiness": 2, "surprise": 5, "sadness": 4, "anger": 0, "fear": 1}
READY_MADE = Path("data/ready_made/enet_b0_8_best_vgaf.onnx")
READY_MADE_TO_6 = [0, 3, 4, 5, 6, 7]  # its anger, fear, happiness, neutral, sadness, surprise
FRAMES_PER_CLIP = 24
FRONTAL = 0.6  # nose sits between the eyes: 1 = centred, 0 = level with one eye
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HAPPY, SAD = EMOTION_LABELS.index("happy"), EMOTION_LABELS.index("sad")


def save(part, value):
    data = json.loads(OUT.read_text()) if OUT.exists() else {"labels": EMOTION_LABELS}
    data[part] = value
    OUT.write_text(json.dumps(data, indent=2))


def models():
    student = EmotionStudent()
    student.load_state_dict(torch.load("runs/student/best.pt", map_location="cpu", weights_only=True))
    teacher = EmotionViT()
    teacher.load_state_dict(torch.load("model2.pth", map_location="cpu", weights_only=True))
    return {
        "student": student.to(DEVICE).eval(),
        "teacher": teacher.to(DEVICE).eval(),
    }


@torch.no_grad()
def predict(model, faces, rescale=None):
    """Six-emotion probabilities. rescale=(mean, std) replaces the ImageNet scaling."""
    out = []
    for start in range(0, len(faces), 64):
        x = torch.from_numpy(np.stack([preprocess(f) for f in faces[start : start + 64]])).to(DEVICE)
        if rescale:
            mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)[None, :, None, None]
            x = (x * std + mean - rescale[0]) / rescale[1]
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            logits = model(x)[0].float()
        logits = teacher_to_student(logits) if logits.shape[1] == 7 else logits
        out.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(out)


def score(probs, labels):
    top = probs.argmax(1)
    return {
        "n": len(labels),
        "accuracy": float((top == labels).mean()),
        "called_sad": float((top == SAD).mean()),
        "called_happy": float((top == HAPPY).mean()),
        "happy_called_sad": float((top[labels == HAPPY] == SAD).mean()),
        "mean_confidence": float(probs.max(1).mean()),
    }


def shrink(n):
    return lambda a: cv2.resize(cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA), (48, 48))


def rotate(a):
    m = cv2.getRotationMatrix2D((23.5, 23.5), 20, 1)
    return cv2.warpAffine(a, m, (48, 48), borderMode=cv2.BORDER_REPLICATE)


CONDITIONS = {
    "clean": lambda a: a,
    "24 px": shrink(24),
    "16 px": shrink(16),
    "motion blur": lambda a: cv2.filter2D(a, -1, np.ones((1, 9), np.float32) / 9),
    "dark x0.3": lambda a: (a * 0.3).astype(np.uint8),
    "tilted 20 degrees": rotate,
    # What the app does to a box 1.3 times taller than wide: lose the sides, then stretch.
    "sides cut and stretched 1.3x": lambda a: cv2.resize(a[:, 5:42], (48, 48)),
    "24 px and blur": lambda a: cv2.filter2D(shrink(24)(a), -1, np.ones((1, 9), np.float32) / 9),
}


def square(image, box, scale=1.0):
    """Square crop around a box, padded with edge pixels where it leaves the image."""
    x, y, w, h = box
    side = max(2, round(max(w, h) * scale))
    left, top = round(x + w / 2 - side / 2), round(y + h / 2 - side / 2)
    height, width = image.shape[:2]
    pad = max(0, -left, -top, left + side - width, top + side - height)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return image[top + pad : top + pad + side, left + pad : left + pad + side]


def frontality(row):
    """YuNet row -> 1 when the nose is midway between the eyes, 0 when level with one or outside."""
    right_eye, left_eye, nose = row[4], row[6], row[8]
    span = left_eye - right_eye
    if span <= 1:
        return 0.0
    return float(np.clip(1 - abs((nose - right_eye) / span - 0.5) * 2, 0, 1))


def ferplus_top_votes(split):
    """Index of the top-voted emotion per image in our six labels, -1 if it is another class or a tie."""
    with open(FERPLUS, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Usage"] == SPLITS[split]]
    names = [k for k in rows[0] if k not in ("Usage", "Image name")]
    votes = np.array([[int(r[k]) for k in names] for r in rows])
    top = votes.max(1)
    tie = (votes == top[:, None]).sum(1) > 1
    return np.array([-1 if t else FERPLUS_TO_6.get(names[i], -1) for i, t in zip(votes.argmax(1), tie)])


def labelled():
    nets = models()
    images7, labels7 = load_split("val")
    images, labels = drop_disgust(images7, labels7)
    result: dict = {"majority_guess": float(np.bincount(labels).max() / len(labels))}

    result["teacher_input_scaling"] = {
        name: score(predict(nets["teacher"], images, r), labels)["accuracy"]
        for name, r in {"imagenet (used)": None, "0.5 / 0.5": (0.5, 0.5), "0 to 1": (0.0, 1.0)}.items()
    }

    train_images, train_labels = drop_disgust(*load_split("train"))
    pick = np.random.default_rng(0).choice(len(train_images), 4000, replace=False)
    result["seen_training_faces"] = {
        name: score(predict(net, train_images[pick]), train_labels[pick]) for name, net in nets.items()
    }

    result["conditions"] = {
        condition: {name: score(predict(net, [change(a) for a in images]), labels) for name, net in nets.items()}
        for condition, change in CONDITIONS.items()
    }

    # The app's own path: enlarge, find the face with YuNet, cut it out. Same faces for every way of cutting.
    detector = cv2.FaceDetectorYN.create("models/yunet.onnx", "", (320, 320), 0.6)
    crops = {"whole photo (as trained)": [], "app: tall box, stretched": [], "square": [], "square, 1.2x": [], "square, 1.4x": []}
    kept = []
    for i, image in enumerate(images):
        big = cv2.copyMakeBorder(cv2.resize(image, (192, 192)), 64, 64, 64, 64, cv2.BORDER_REPLICATE)
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        _, found = detector.detect(big)
        if found is None:
            continue
        x, y, w, h = max(found, key=lambda r: r[2] * r[3])[:4]
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(320, int(x + w)), min(320, int(y + h))
        if min(x1 - x0, y1 - y0) < 16:
            continue
        box = (x0, y0, x1 - x0, y1 - y0)
        kept.append(i)
        cut = {
            "whole photo (as trained)": image,
            "app: tall box, stretched": big[y0:y1, x0:x1],
            "square": square(big, box),
            "square, 1.2x": square(big, box, 1.2),
            "square, 1.4x": square(big, box, 1.4),
        }
        for name, crop in cut.items():
            # Back to the training resolution, so only the framing differs.
            crops[name].append(cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA))
    result["cutting_out_faces"] = {
        "faces_found_share": len(kept) / len(images),
        **{
            way: {name: score(predict(net, faces), labels[kept]) for name, net in nets.items()}
            for way, faces in crops.items()
        },
    }

    if FERPLUS.exists():
        votes = ferplus_top_votes("val")
        assert len(votes) == len(labels7), "FERPlus and FER2013 rows do not line up"
        votes = votes[labels7 != 1]
        clear = votes >= 0
        probs = {name: predict(net, images) for name, net in nets.items()}
        result["label_check"] = {
            "faces_with_a_clear_ferplus_vote_in_our_six": int(clear.sum()),
            "fer2013_label_agrees_with_votes": float((labels[clear] == votes[clear]).mean()),
            **{f"{name}_against_votes": float((p.argmax(1)[clear] == votes[clear]).mean()) for name, p in probs.items()},
            **{f"{name}_against_fer2013": float((p.argmax(1)[clear] == labels[clear]).mean()) for name, p in probs.items()},
        }
    save("labelled", {"split": "FER2013 validation", "source": str(CSV_PATH.as_posix()), **result})


def extract_clip(row):
    path = next(Path("data/videos").glob(f"{row['id']}.*"))
    target = CACHE / f"{row['id']}.npz"
    if target.exists():
        return row["id"], "cached"
    capture = cv2.VideoCapture(str(path))
    detector = FaceDetector()
    with np.load(f"data/sequences/{row['id']}.npz") as sequence:
        times = sequence["timestamps"]
    wanted = list(times[np.linspace(0, len(times) - 1, FRAMES_PER_CLIP).astype(int)])
    tall, squares, meta, t, index = [], [], [], 0.0, 0
    while wanted and capture.grab():
        stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        t = max(t, stamp)
        if t < wanted[0] - 0.02:
            continue
        ok, frame = capture.retrieve()
        wanted.pop(0)
        index += 1
        if not ok:
            continue
        height, width = frame.shape[:2]
        scale = min(1.0, detector.max_side / max(height, width))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        detector.net.setInputSize((small.shape[1], small.shape[0]))
        _, found = detector.net.detect(small)
        for face in found if found is not None else []:
            x, y, w, h = face[:4] / scale
            x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(width, int(x + w)), min(height, int(y + h))
            if min(x1 - x0, y1 - y0) < detector.min_face:
                continue
            crop = frame[y0:y1, x0:x1]
            grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharp = cv2.Laplacian(cv2.resize(grey, (48, 48), interpolation=cv2.INTER_AREA), cv2.CV_64F).var()
            tall.append(cv2.resize(grey, (224, 224), interpolation=cv2.INTER_AREA if grey.shape[0] > 224 else cv2.INTER_LINEAR))
            wide = cv2.cvtColor(square(frame, (x0, y0, x1 - x0, y1 - y0), 1.2), cv2.COLOR_BGR2GRAY)
            squares.append(cv2.resize(wide, (224, 224), interpolation=cv2.INTER_AREA if wide.shape[0] > 224 else cv2.INTER_LINEAR))
            meta.append([index, x1 - x0, y1 - y0, float(face[14]), frontality(face), sharp, grey.mean()])
    capture.release()
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, tall=np.array(tall, np.uint8), square=np.array(squares, np.uint8), meta=np.array(meta))
    return row["id"], len(meta)


def extract():
    cv2.setNumThreads(2)
    with open("data/videos.csv", newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with ThreadPoolExecutor(3) as pool:
        for done in pool.map(extract_clip, rows):
            print(*done, flush=True)


def mix(probs, frames, weights):
    """Mean over frames of each frame's weighted average, like the app."""
    out = [np.average(probs[frames == f], axis=0, weights=weights[frames == f]) for f in np.unique(frames)]
    return np.mean(out, axis=0)


def crowd():
    nets = models()
    files = sorted(CACHE.glob("*.npz"))
    data = {f.stem: dict(np.load(f)) for f in files}
    meta = np.concatenate([d["meta"] for d in data.values()])
    clip = np.concatenate([[k] * len(d["meta"]) for k, d in data.items()])
    frame, w, h, _, front, sharp, light = meta.T
    probs = {
        (name, cut): predict(net, np.concatenate([d[cut] for d in data.values()]))
        for name, net in nets.items()
        for cut in ("tall", "square")
    }

    def share(p, keep):
        top = p[keep].argmax(1)
        return {
            "faces": int(keep.sum()),
            "clips": len(set(clip[keep])),
            **{e: float((top == i).mean()) for i, e in enumerate(EMOTION_LABELS)},
            "mean_confidence": float(p[keep].max(1).mean()),
        }

    everything = np.ones(len(meta), bool)
    big = w >= 32
    facing = front >= FRONTAL
    clear = sharp >= np.median(sharp)
    groups = {
        "all": everything,
        "under 20 px wide": w < 20,
        "20 to 31 px": (w >= 20) & (w < 32),
        "32 to 47 px": (w >= 32) & (w < 48),
        "48 px and over": w >= 48,
        "facing the camera": facing,
        "turned away": ~facing,
        "32 px and over, facing": big & facing,
        "32 px and over, turned away": big & ~facing,
        "32 px and over, facing, sharper half": big & facing & clear,
        "32 px and over, facing, blurrier half": big & facing & ~clear,
        "darker quarter": light <= np.quantile(light, 0.25),
    }
    result = {
        "clips": len(data),
        "faces": len(meta),
        "rated_by_people": False,
        "note": "Nobody has labelled these faces. Shares are what the models say, not the truth.",
        "facing_rule": f"nose between the eyes, score {FRONTAL} or more, from YuNet landmarks",
        "share_facing": float(facing.mean()),
        "area_weight_held_by_faces_turned_away": float(np.mean([
            (w * h)[(clip == c) & (frame == f) & ~facing].sum() / (w * h)[(clip == c) & (frame == f)].sum()
            for c, f in sorted({(c, f) for c, f in zip(clip, frame)})
        ])),
        "top_emotion_share": {
            f"{name}, {'app crop' if cut == 'tall' else 'square 1.2x'}": {g: share(p, keep) for g, keep in groups.items() if keep.any()}
            for (name, cut), p in probs.items()
        },
        "teacher_student_agree": float((probs["teacher", "tall"].argmax(1) == probs["student", "tall"].argmax(1)).mean()),
        "student_label_changes_with_square_crop": float((probs["student", "tall"].argmax(1) != probs["student", "square"].argmax(1)).mean()),
    }

    ways = {
        "as the app does": ("student", "tall", everything, w * h),
        "every face equal": ("student", "tall", everything, np.ones(len(w))),
        "square crop": ("student", "square", everything, w * h),
        "facing faces only": ("student", "tall", facing, w * h),
        "square, facing, equal": ("student", "square", facing, np.ones(len(w))),
        "square, facing, 32 px and over, equal": ("student", "square", facing & big, np.ones(len(w))),
        "teacher, as the app does": ("teacher", "tall", everything, w * h),
        "teacher, square, facing, equal": ("teacher", "square", facing, np.ones(len(w))),
    }
    result["clip_level"] = {}
    for way, (name, cut, keep, weights) in ways.items():
        tops, mixes = {}, []
        for c in data:
            k = keep & (clip == c)
            if k.any():
                m = mix(probs[name, cut][k], frame[k], weights[k])
                tops[c] = EMOTION_LABELS[int(m.argmax())]
                mixes.append(m)
        result["clip_level"][way] = {
            "clips_with_faces": len(tops),
            "top_emotion_counts": {e: list(tops.values()).count(e) for e in EMOTION_LABELS},
            "mean_mix": dict(zip(EMOTION_LABELS, np.mean(mixes, axis=0).tolist())),
            "top_emotion": tops,
        }
    save("crowd", result)


def predict_ready_made(session, faces):
    """Six-emotion probabilities; its contempt and disgust are left out."""
    out = []
    for start in range(0, len(faces), 32):
        x = np.stack([preprocess(f) for f in faces[start : start + 32]])
        logits = session.run(None, {"input": x})[0][:, READY_MADE_TO_6]
        out.append(torch.from_numpy(logits).softmax(1).numpy())
    return np.concatenate(out)


def compare():
    nets = models()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    ready = ort.InferenceSession(str(READY_MADE), options, providers=["CPUExecutionProvider"])
    images7, labels7 = load_split("val")
    images, labels = drop_disgust(images7, labels7)
    votes = ferplus_top_votes("val")[labels7 != 1]
    student, teacher = (predict(nets[n], images).argmax(1) for n in ("student", "teacher"))
    result = {
        "teacher_student_agree_on_validation": float((student == teacher).mean()),
        "ferplus_vote_for_each_fer2013_label": {
            e: {"faces": int(((labels == i) & (votes >= 0)).sum())}
            | {v: float((votes[(labels == i) & (votes >= 0)] == j).mean()) for j, v in enumerate(EMOTION_LABELS)}
            for i, e in enumerate(EMOTION_LABELS)
        },
        "what_is_said_of_faces_voted_neutral": {
            n: dict(zip(EMOTION_LABELS, (np.bincount(p[votes == 3], minlength=6) / (votes == 3).sum()).tolist()))
            for n, p in (("student", student), ("teacher", teacher))
        },
        "ready_made": {
            "input": "grey faces, as our models get",
            "conditions": {
                c: score(predict_ready_made(ready, [CONDITIONS[c](a) for a in images]), labels)
                for c in ("clean", "24 px", "16 px", "motion blur", "dark x0.3")
            },
        },
    }
    clear = votes >= 0
    clean = predict_ready_made(ready, images).argmax(1)
    result["ready_made"]["against_votes"] = float((clean[clear] == votes[clear]).mean())
    data = {f.stem: dict(np.load(f)) for f in sorted(CACHE.glob("*.npz"))}
    meta = np.concatenate([d["meta"] for d in data.values()])
    clip = np.concatenate([[k] * len(d["meta"]) for k, d in data.items()])
    for cut in ("tall", "square"):
        probs = predict_ready_made(ready, np.concatenate([d[cut] for d in data.values()]))
        shares = {}
        for group, keep in {"all": meta[:, 1] > 0, "under 32 px": meta[:, 1] < 32, "32 px and over": meta[:, 1] >= 32}.items():
            top = probs[keep].argmax(1)
            shares[group] = {e: float((top == i).mean()) for i, e in enumerate(EMOTION_LABELS)}
            shares[group] |= {"faces": int(keep.sum()), "mean_confidence": float(probs[keep].max(1).mean())}
        tops = {}
        for c in data:
            k = clip == c
            tops[c] = EMOTION_LABELS[int(mix(probs[k], meta[k, 0], meta[k, 1] * meta[k, 2]).argmax())]
        result["ready_made"][f"crowd_{cut}"] = {
            "top_emotion_share": shares,
            "clip_top_emotion_counts": {e: list(tops.values()).count(e) for e in EMOTION_LABELS},
            "clip_top_emotion": tops,
        }
    save("compare", result)


def controls():
    """Two corrections: validation photos that are also in training, and what resizing alone costs."""
    nets = models()
    train, _ = load_split("train")
    images, labels = drop_disgust(*load_split("val"))
    seen = {i.tobytes() for i in train}
    repeated = np.array([i.tobytes() in seen for i in images])
    resized = [
        cv2.resize(cv2.resize(i, (192, 192)), (48, 48), interpolation=cv2.INTER_AREA) for i in images
    ]
    result = {"validation_photos_also_in_training": int(repeated.sum())}
    for name, net in nets.items():
        probs = predict(net, images)
        result[name] = {
            "all": score(probs, labels),
            "repeated": score(probs[repeated], labels[repeated]),
            "new": score(probs[~repeated], labels[~repeated]),
            "resized_only": score(predict(net, resized), labels),
        }
    save("controls", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["extract", "labelled", "crowd", "compare", "controls"])
    {"extract": extract, "labelled": labelled, "crowd": crowd, "compare": compare, "controls": controls}[parser.parse_args().step]()
