import cv2                      # ไลบรารีกล้องและภาพ

cap = cv2.VideoCapture(0)       # เปิดกล้องตัวแรกของเครื่อง

while True:                     # วนซ้ำ วิดีโอคือภาพนิ่งต่อกันเร็วๆ
    ok, frame = cap.read()      # ดึงมา 1 ภาพ
    if not ok:                  # อ่านกล้องไม่ได้ก็หยุด
        print("อ่านกล้องไม่ได้")
        break
    frame = cv2.flip(frame, 1)  # กลับซ้ายขวาให้เหมือนกระจก
    cv2.imshow("Camera", frame) # โชว์ภาพในหน้าต่าง
    if cv2.waitKey(1) & 0xFF == ord("q"):  # กด q เพื่อออก
        break

cap.release()                   # คืนกล้องให้เครื่อง
cv2.destroyAllWindows()         # ปิดหน้าต่าง