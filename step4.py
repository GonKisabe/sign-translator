import csv
from collections import Counter
import joblib
from sklearn.ensemble import RandomForestClassifier

X = []   # ตัวเลขตำแหน่งมือ (โจทย์)
y = []   # ตัวอักษร (เฉลย)

with open("data.csv") as f:
    for row in csv.reader(f):
        y.append(row[0])                        # ช่องแรกคือตัวอักษร
        X.append([float(v) for v in row[1:]])   # ที่เหลือ 63 ค่า (21 จุด x 3)

print("จำนวนตัวอย่าง:", Counter(y))

model = RandomForestClassifier(n_estimators=200)  # ต้นไม้ตัดสินใจ 200 ต้นช่วยกันโหวต
model.fit(X, y)                                   # เรียนรู้
joblib.dump(model, "model.pkl")                   # บันทึกไว้ใช้ต่อ
print("เทรนเสร็จแล้ว")