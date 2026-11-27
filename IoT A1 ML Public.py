import io
import os
import matplotlib.pyplot as plt
import pandas as pd
from cryptography.fernet import Fernet
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

key_file = "fernet.key"
if os.getenv("FERNET_KEY"):
    key = os.getenv("FERNET_KEY").encode("utf-8")
elif os.path.exists(key_file):
    with open(key_file, "rb") as f:
        key = f.read()
else:
    key = Fernet.generate_key()
    with open(key_file, "wb") as f:
        f.write(key)

cipher = Fernet(key)

raw_csv = "netflix_customer_churn.csv"
enc_csv = "netflix_customer_churn.csv.enc"

if not os.path.exists(enc_csv):
    with open(raw_csv, "rb") as f:
        encrypted_bytes = cipher.encrypt(f.read())
    with open(enc_csv, "wb") as f:
        f.write(encrypted_bytes)

with open(enc_csv, "rb") as f:
    decrypted_csv = io.BytesIO(cipher.decrypt(f.read()))

df = pd.read_csv(decrypted_csv)

feature_cols = [
    "age",
    "gender",
    "subscription_type",
    "watch_hours",
    "last_login_days",
    "region",
    "device",
    "monthly_fee",
    "number_of_profiles",
    "avg_watch_time_per_day",
    "payment_method",
]

x_raw = df[feature_cols]
x = pd.get_dummies(x_raw, drop_first=True)
y = df["churned"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(x_train, y_train)
y_pred = log_reg.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix Array:\n", cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["Stayed (0)", "Churned (1)"]
)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix for Netflix Churn Prediction PUBLIC")
plt.show()