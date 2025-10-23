import argparse
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from torchvision import transforms, models
import torch.nn as nn


def load_model(weights_path: Path):
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    classes: List[str] = ckpt["classes"]
    model = models.resnet50()
    in_features = model.fc.in_features
    # Match training head (Sequential -> Linear)
    model.fc = nn.Sequential(nn.Linear(in_features, len(classes)))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, classes, device


def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def predict_frame(model, device, classes, frame_bgr):
    tf = get_transform()
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    x = tf(img_resized).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        idx = int(np.argmax(probs))
        return classes[idx], float(probs[idx]), probs


def run_image(weights: Path, image_path: Path, save_path: Optional[Path] = None):
    model, classes, device = load_model(weights)
    frame = cv2.imread(str(image_path))
    label, conf, probs = predict_frame(model, device, classes, frame)
    print(f"Prediction: {label} (confidence={conf:.3f})")
    if save_path:
        annotated = frame.copy()
        cv2.putText(annotated, f"{label}: {conf:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imwrite(str(save_path), annotated)


def run_webcam(weights: Path, cam_index: int = 0):
    model, classes, device = load_model(weights)
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            label, conf, _ = predict_frame(model, device, classes, frame)
            cv2.putText(frame, f"{label}: {conf:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Office Goods Classifier", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument("--cam_index", type=int, default=0)
    args = parser.parse_args()

    weights = Path(args.weights)
    if args.webcam:
        run_webcam(weights, cam_index=args.cam_index)
    else:
        if args.image is None:
            raise SystemExit("Provide --image path or use --webcam")
        save_path = Path(args.save) if args.save else None
        run_image(weights, Path(args.image), save_path)


if __name__ == "__main__":
    main()


