import time
from collections import Counter, deque
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)
model = joblib.load("model.pkl")        # โหลด "สมอง" ที่เทรนไว้

cap = cv2.VideoCapture(0)
last_ts = 0
history = deque(maxlen=15)              # จำผลทาย 15 เฟรมล่าสุด
word = ""
last_added = None

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    last_ts = max(last_ts + 1, int(time.monotonic() * 1000))
    result = detector.detect_for_video(image, last_ts)

    letter = "-"
    h, w = frame.shape[:2]
    for hand in result.hand_landmarks:
        wrist = hand[0]
        data = []
        for p in hand:                  # ต้องคำนวณแบบเดียวกับ step3 เป๊ะ
            data += [(p.x - wrist.x) * w, (p.y - wrist.y) * h, (p.z - wrist.z) * w]
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (0, 255, 0), -1)
        biggest = max(abs(v) for v in data) or 1
        data = [v / biggest for v in data]

        probs = model.predict_proba([data])[0]   # ความมั่นใจของแต่ละตัว
        if probs.max() > 0.8:                    # มั่นใจเกิน 80% ถึงจะนับ
            letter = str(model.classes_[probs.argmax()])
        if letter == "NONE":
            letter = "-"

    # ต้องได้ตัวเดิมอย่างน้อย 12 จาก 15 เฟรม กันตัวอักษรกระพริบ
    history.append(letter)
    best, votes = Counter(history).most_common(1)[0]
    if votes >= 12:
        if best == "-":
            last_added = None
        elif best != last_added:
            word += best
            last_added = best

    cv2.putText(frame, letter, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
    cv2.rectangle(frame, (0, h - 70), (w, h), (255, 255, 255), -1)
    cv2.putText(frame, word[-20:], (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    cv2.imshow("Sign Translator", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:                       # ESC ออก
        break
    elif key == 32:                     # Space เว้นวรรค
        word += " "
    elif key == 8:                      # Backspace ลบ 1 ตัว
        word = word[:-1]
    elif key == ord("c"):               # c ล้างทั้งหมด
        word = ""

cap.release()
cv2.destroyAllWindows()