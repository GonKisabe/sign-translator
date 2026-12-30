import csv
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
last_ts = 0
label = None      # ตัวอักษรที่กำลังอัด
count = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    last_ts = max(last_ts + 1, int(time.monotonic() * 1000))
    result = detector.detect_for_video(image, last_ts)

    h, w = frame.shape[:2]
    for hand in result.hand_landmarks:
        wrist = hand[0]
        data = []
        for p in hand:
            # วัดตำแหน่งเทียบกับข้อมือ มืออยู่ตรงไหนของจอก็ได้ค่าใกล้กัน
            data += [(p.x - wrist.x) * w, (p.y - wrist.y) * h, (p.z - wrist.z) * w]
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (0, 255, 0), -1)

        # ย่อให้อยู่ในช่วง -1 ถึง 1 มือใกล้หรือไกลกล้องก็ได้ค่าใกล้กัน
        biggest = max(abs(v) for v in data) or 1
        data = [v / biggest for v in data]

        if label:
            with open("data.csv", "a", newline="") as f:
                csv.writer(f).writerow([label] + data)
            count += 1
            if count >= 200:
                label = None

    text = f"REC {label}: {count}/200" if label else "Press a letter  (ESC = exit)"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("Collect", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:                       # ปุ่ม ESC
        break
    if ord("a") <= key <= ord("z"):
        label, count = chr(key).upper(), 0
    if key == ord("0"):
        label, count = "NONE", 0

cap.release()
cv2.destroyAllWindows()