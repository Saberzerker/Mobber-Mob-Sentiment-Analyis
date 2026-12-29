"""Face detection and the one preprocessing function shared by training and inference."""
import cv2
import numpy as np

INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess(face):
    """uint8 face (gray HxW or BGR HxWx3) -> normalized float32 array (3, 224, 224).

    Always grayscale: FER2013, the training set, has no colour.
    """
    if face.ndim == 3:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    shrinking = face.shape[0] > INPUT_SIZE
    face = cv2.resize(
        face, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    )
    return (face.astype(np.float32)[None] / 255.0 - MEAN) / STD


class FaceDetector:
    """YuNet. detect() returns (x, y, w, h) pixel boxes clipped to the frame."""

    def __init__(self, model_path="models/yunet.onnx", max_side=1280, min_face=16, threshold=0.6):
        self.net = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), threshold)
        self.max_side = max_side
        self.min_face = min_face

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_side / max(height, width))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        self.net.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.net.detect(small)
        boxes = []
        for row in found if found is not None else []:
            x, y, w, h = row[:4] / scale
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(width, int(x + w)), min(height, int(y + h))
            if min(x1 - x0, y1 - y0) >= self.min_face:
                boxes.append((x0, y0, x1 - x0, y1 - y0))
        return boxes
