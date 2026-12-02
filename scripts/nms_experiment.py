"""Check how the NMS IoU threshold affects detections of densely moored ships."""

from pathlib import Path

import cv2
from ultralytics import YOLO


if __name__ == "__main__":
    model = YOLO("runs/detect/baseline_yolov8n/weights/best.pt")
    img_path = Path("data/ssdd_yolo/images/test_inshore/001089.jpg")
    out_dir = Path("results/nms_experiment")
    out_dir.mkdir(parents=True, exist_ok=True)

    for iou_threshold in [0.3, 0.5, 0.7, 0.9]:
        # conf=0.25 matches the threshold used in Ultralytics validation plots,
        # so the default (iou=0.7) run should reproduce what we saw there.
        result = model.predict(
            img_path, conf=0.25, iou=iou_threshold, device="cpu", verbose=False
        )[0]
        print(f"iou={iou_threshold}: {len(result.boxes)} boxes")

        annotated = result.plot()
        cv2.imwrite(str(out_dir / f"001089_iou{iou_threshold}.jpg"), annotated)