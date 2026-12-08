"""Create fixed RGB640 inputs and COCO80 targets from the public COCO128 archive."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="extracted coco128 directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "data"
    files = sorted((args.source / "images/train2017").glob("*.jpg"))[:24]
    assert len(files) == 24
    images, boxes, labels, metadata = [], [], [], []
    for path in files:
        image = Image.open(path).convert("RGB")
        width, height = image.size
        ratio = min(640 / width, 640 / height)
        resized = (round(width * ratio), round(height * ratio))
        left, top = (640 - resized[0]) // 2, (640 - resized[1]) // 2
        canvas = Image.new("RGB", (640, 640), (114, 114, 114))
        canvas.paste(image.resize(resized, Image.Resampling.BILINEAR), (left, top))
        images.append(np.asarray(canvas))
        label_path = args.source / "labels/train2017" / (path.stem + ".txt")
        rows = np.loadtxt(label_path, dtype="float32", ndmin=2)
        xywh = rows[:, 1:] * np.array([width, height, width, height], dtype="float32")
        xyxy = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), axis=1)
        xyxy *= np.array([resized[0] / width, resized[1] / height] * 2, dtype="float32")
        xyxy += np.array([left, top, left, top], dtype="float32")
        boxes.append(xyxy)
        labels.append(rows[:, :1].astype("int64"))
        metadata.append({"image": path.name, "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                         "original_wh": [width, height], "resized_wh": list(resized), "padding_left_top": [left, top]})
    count = max(map(len, boxes))
    gt_boxes = np.zeros((len(files), count, 4), dtype="float32")
    gt_labels = np.zeros((len(files), count, 1), dtype="int64")
    mask = np.zeros((len(files), count, 1), dtype="float32")
    for i, (box, label) in enumerate(zip(boxes, labels)):
        gt_boxes[i, :len(box)], gt_labels[i, :len(box)], mask[i, :len(box)] = box, label, 1
    root.mkdir(exist_ok=True)
    np.savez_compressed(root / "data.npz", images=np.stack(images), gt_bbox=gt_boxes, gt_class=gt_labels, pad_gt_mask=mask)
    info = {"source": "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
            "selection": "first 24 JPEG names in lexical order; first 20 train, last 4 held out for inference",
            "preprocessing": "RGB; aspect-preserving resize to fit 640, PIL bilinear; centered 114 padding; runtime /255",
            "pillow": pillow_version, "classes": "COCO80 original zero-based indices", "files": metadata,
            "data_sha256": hashlib.sha256((root / "data.npz").read_bytes()).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print({"images": len(images), "max_boxes": count, "bytes": (root / "data.npz").stat().st_size})


if __name__ == "__main__":
    main()
