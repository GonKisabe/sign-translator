import csv
from collections import Counter
import joblib
from sklearn.ensemble import RandomForestClassifier

with open("motion.csv") as f:
    rows = list(csv.reader(f))
y = [r[0] for r in rows]
X = [[float(v) for v in r[1:]] for r in rows]

print(Counter(y))
model = RandomForestClassifier(n_estimators=200)
model.fit(X, y)
joblib.dump(model, "motion.pkl")
print("เทรนเสร็จแล้ว")