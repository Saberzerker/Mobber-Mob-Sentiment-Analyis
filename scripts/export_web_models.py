"""Make the face finder the browser page runs: models/yunet.onnx with a free input size.

The shipped YuNet file says its input is 640 x 640. OpenCV ignores that and takes any size that is a
multiple of 32, which is how src/faces.py keeps a 1280 px frame at full size. onnxruntime follows the
same graph, so changing the declared input to free height and width is all it takes. The page then pads
each frame to a multiple of 32 and decodes the boxes itself (web/src/analyse.js).

Run: python -m scripts.export_web_models
"""
import argparse
from pathlib import Path

import onnx

SOURCE = Path("models/yunet.onnx")
OUTPUT = Path("web/src/models/yunet_free_size.onnx")


def free_size(model):
    """Return the model with height and width free and the number of boxes per output free too."""
    height, width = model.graph.input[0].type.tensor_type.shape.dim[2:4]
    height.dim_param, width.dim_param = "height", "width"
    for out in model.graph.output:
        out.type.tensor_type.shape.dim[1].dim_param = "boxes"
    del model.graph.value_info[:]  # the old 640 x 640 shapes of inner tensors
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    model = free_size(onnx.load(args.source))
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(f"{args.output}: {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
