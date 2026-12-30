import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)
last_ts = 0

def get_hand(frame):
    global last_ts
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    last_ts = max(last_ts + 1, int(time.monotonic() * 1000))
    result = detector.detect_for_video(image, last_ts)
    if not result.hand_landmarks:
        return None

    hand = result.hand_landmarks[0]
    h, w = frame.shape[:2]
    wrist = hand[0]
    shape = []
    for p in hand:
        shape += [(p.x - wrist.x) * w, (p.y - wrist.y) * h, (p.z - wrist.z) * w]
        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (0, 255, 0), -1)
    biggest = max(abs(v) for v in shape) or 1
    shape = [v / biggest for v in shape]

    tips = [hand[8].x * w, hand[8].y * h, hand[20].x * w, hand[20].y * h]  # ปลายนิ้วชี้, ก้อย
    palm = np.hypot((hand[9].x - wrist.x) * w, (hand[9].y - wrist.y) * h)  # ขนาดฝ่ามือ
    return shape, tips, palm

def motion_features(samples):   # samples = [(เวลา, shape, tips, palm), ...]
    t = [s[0] for s in samples]
    tips = np.array([s[2] for s in samples])
    grid = np.linspace(t[0], t[-1], 20)                 # ย่อเส้นทางให้เหลือ 20 จุด
    path = np.column_stack([np.interp(grid, t, tips[:, i]) for i in range(4)])
    path = (path - path[0]) / np.mean([s[3] for s in samples])
    return samples[0][1] + path.flatten().tolist()