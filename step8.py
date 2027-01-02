import time
from collections import Counter, deque
import cv2
import joblib
from hand import get_hand, motion_features

model = joblib.load("model.pkl")
motion = joblib.load("motion.pkl")

cap = cv2.VideoCapture(0)
history = deque(maxlen=15)
word, last_added = "", None
start, samples = None, []
wait_hand_gone = False
no_hand_since = None

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hand = get_hand(frame)
    if hand or start:
        no_hand_since = None
    elif no_hand_since is None:
        no_hand_since = time.monotonic()
    elif time.monotonic() - no_hand_since > 2 and word and not word.endswith(" "):
        word += " "
    letter = "-"

    if start:                                   # โหมด J / Z
        passed = time.monotonic() - start
        letter = "READY" if passed < 1 else "DRAW"
        if 1 <= passed < 2.5 and hand:
            samples.append((passed, *hand))
        if passed >= 2.5:
            if len(samples) >= 8:
                probs = motion.predict_proba([motion_features(samples)])[0]
                best = str(motion.classes_[probs.argmax()])
                if best != "NONE" and probs.max() > 0.7:
                    word += best
            start, wait_hand_gone = None, True
    elif wait_hand_gone:                        # รอเอามือออกก่อน
        if not hand:
            wait_hand_gone = False
            history.clear()
            last_added = None
    else:                                       # โหมดตัวอักษรนิ่ง
        if hand:
            probs = model.predict_proba([hand[0]])[0]
            best = str(model.classes_[probs.argmax()])
            if best != "NONE" and probs.max() > 0.8:
                letter = best
        history.append(letter)
        best, votes = Counter(history).most_common(1)[0]
        if votes >= 12:
            if best == "-":
                last_added = None
            elif best != last_added:
                word += best
                last_added = best

    h, w = frame.shape[:2]
    cv2.putText(frame, letter, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
    cv2.rectangle(frame, (0, h - 70), (w, h), (255, 255, 255), -1)
    cv2.putText(frame, word[-20:], (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    cv2.imshow("Sign Translator", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == 13 and not start:               # Enter = เริ่มจับ J / Z
        start, samples = time.monotonic(), []
    elif key == 32:
        word += " "
    elif key == 8:
        word = word[:-1]
    elif key == ord("c"):
        word = ""

cap.release()
cv2.destroyAllWindows()