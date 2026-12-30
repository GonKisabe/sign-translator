import csv
import time
import cv2
from hand import get_hand, motion_features

cap = cv2.VideoCapture(0)
label, start, samples = None, 0, []
counts = {"J": 0, "Z": 0, "NONE": 0}
keys = {ord("j"): "J", ord("z"): "Z", ord("0"): "NONE"}

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hand = get_hand(frame)
    text = f"j / z / 0   {counts}"

    if label:
        passed = time.monotonic() - start
        if passed < 1:
            text = f"{label}: GET READY"
        elif passed < 2.5:
            text = f"{label}: DRAW!"
            if hand:
                samples.append((passed, *hand))
        else:
            if len(samples) >= 8:
                with open("motion.csv", "a", newline="") as f:
                    csv.writer(f).writerow([label] + motion_features(samples))
                counts[label] += 1
            label = None

    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Motion", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if key in keys and not label:
        label, start, samples = keys[key], time.monotonic(), []

cap.release()
cv2.destroyAllWindows()