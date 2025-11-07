import argparse, json, time, threading, os
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from facenet_pytorch import MTCNN
from playsound import playsound 

# --------------------- utils ---------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def build_model(arch: str, ncls: int):
    arch = arch.lower()
    if arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, ncls)
        return m
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, ncls)
        return m
    else:
        raise ValueError(f"Unsupported arch: {arch}")

def load_classes(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def make_transform(img_size=300):
    return transforms.Compose([
        transforms.Resize(int(img_size*1.13)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def put_text(img, text, org, color, scale=0.9, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def resize_frame(frame, max_width=1200, max_height=800):
    h, w = frame.shape[:2]
    scale = min(max_width/w, max_height/h, 1.0)
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame

# --------------------- sound alert ---------------------
def play_alert_sound(sound_path="sound.mp3"):
    """เล่นเสียงเตือนแบบไม่บล็อกโปรแกรม"""
    if not os.path.exists(sound_path):
        print(f" ไม่พบไฟล์เสียง: {sound_path}")
        return
    def _runner():
        try:
            time.sleep(0.1)  # ดีเลย์เล็กน้อยกันเสียงตัด
            playsound(sound_path)
            print(" เล่นเสียงเตือนสำเร็จ")
        except Exception as e:
            print(f" เล่นเสียงล้มเหลว: {e}")
    threading.Thread(target=_runner, daemon=True).start()

# --------------------- main ---------------------
def main():
    ap = argparse.ArgumentParser(description="Mask detection (camera/video/image) using MTCNN")
    ap.add_argument("--arch", default="resnet50", choices=["resnet50","efficientnet_b0"])
    ap.add_argument("--weights", type=str, required=True)
    ap.add_argument("--classes", type=str, default="models/classes.json")
    ap.add_argument("--source", default="0", help="camera index (0), video path, or image path")
    ap.add_argument("--img", type=int, default=300)
    ap.add_argument("--conf", type=float, default=0.50)
    ap.add_argument("--max_width", type=int, default=1200, help="Maximum display width")
    ap.add_argument("--max_height", type=int, default=800, help="Maximum display height")
    ap.add_argument("--min_face_size", type=int, default=50)
    ap.add_argument("--thresholds", nargs=3, type=float, default=[0.6, 0.7, 0.7])
    ap.add_argument("--factor", type=float, default=0.709)
    ap.add_argument("--min_confidence", type=float, default=0.8)
    ap.add_argument("--sound", type=str, default="sound.mp3", help="path ของไฟล์เสียงเตือน")
    ap.add_argument("--cooldown", type=float, default=3.0, help="ระยะเวลาหยุดพักก่อนเตือนซ้ำ (วินาที)")
    args = ap.parse_args()

    src = args.source
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" Device: {device}")

    classes = load_classes(args.classes)
    ncls = len(classes)
    model = build_model(args.arch, ncls)
    state = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(state)
    model.eval().to(device)
    tf = make_transform(args.img)

    mtcnn = MTCNN(
        keep_all=True, 
        device=device,
        min_face_size=args.min_face_size,
        thresholds=args.thresholds,
        factor=args.factor,
        post_process=True,
        select_largest=True,
        selection_method='probability'
    )

    # ----------- ถ้าเป็นภาพนิ่ง -----------
    if isinstance(src, str) and Path(src).suffix.lower() in [".jpg", ".jpeg", ".png"]:
        frame = cv2.imread(src)
        if frame is None:
            raise FileNotFoundError(f"Cannot open image: {src}")
        process_frame(frame, model, tf, classes, device, mtcnn, args.conf, args.min_confidence, args.max_width, args.max_height, args.sound)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # ----------- กล้อง/วิดีโอ -----------
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f" Cannot open source: {args.source}")

    cv2.namedWindow("Mask Detection + Counter", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Mask Detection + Counter", 800, 600)

    last_alert_t = 0
    cooldown = args.cooldown

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_without = process_frame(frame, model, tf, classes, device, mtcnn, args.conf, args.min_confidence, args.max_width, args.max_height, args.sound)
        now = time.time()

        # 🔊 เงื่อนไขเสียงเตือน
        if frame_without > 0 and now - last_alert_t > cooldown:
            print(" พบคนไม่ใส่แมส → เล่นเสียงเตือน")
            play_alert_sound(args.sound)
            last_alert_t = now

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# --------------------- Frame Processing ---------------------
def process_frame(frame, model, tf, classes, device, mtcnn, conf_mask, min_face_confidence, max_width, max_height, sound_path):
    frame_with, frame_without = 0, 0
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, probs = mtcnn.detect(rgb)

    WITH_IDX     = classes.index("with_mask")
    WITHOUT_IDX  = classes.index("without_mask")

    if boxes is not None:
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            if probs[i] < min_face_confidence:
                continue
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            if (x2-x1)<50 or (y2-y1)<50:
                continue

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
            x_tensor = tf(pil).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(x_tensor)
                prob = logits.softmax(1)[0].detach().cpu().numpy()

            cls_id  = int(prob.argmax())
            cls_name= classes[cls_id].lower().strip()
            conf    = float(prob[cls_id])

            color = (0,200,0) if cls_id == WITH_IDX else (0,0,255)
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            label = f"{cls_name} ({conf:.2f}) | face: {probs[i]:.2f}"
            put_text(frame, label, (x1, max(25, y1-10)), color, 0.7, 2)

            if conf >= conf_mask:
                if cls_id == WITHOUT_IDX:
                    frame_without += 1
                elif cls_id == WITH_IDX:
                    frame_with += 1

    hud = np.full((80, 360, 3), 255, dtype=np.uint8)
    put_text(hud, f"With Mask: {frame_with}", (10,30), (0,160,0), 0.9, 2)
    put_text(hud, f"No Mask:  {frame_without}", (10,65), (0,0,220), 0.9, 2)
    frame[0:80, 0:360] = hud

    display_frame = resize_frame(frame, max_width, max_height)
    cv2.imshow("Mask Detection + Counter", display_frame)
    return frame_without


if __name__ == "__main__":
    main()