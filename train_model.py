import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score

from utils import load_dataset, preprocess_data


# ===========================
# 1. Load Dataset
# ===========================
csv_path = "Social_Network_Ads.csv"   # bisa diganti sesuai lokasi file
df = load_dataset(csv_path)

print("Dataset Preview:")
print(df.head())


# ===========================
# 2. Visualisasi Distribusi
# ===========================
plt.figure(figsize=(14,6))

plt.subplot(1,2,1)
sns.kdeplot(df["Age"], fill=True)
plt.title("KDE Age")

plt.subplot(1,2,2)
sns.kdeplot(df["EstimatedSalary"], fill=True)
plt.title("KDE Salary")

plt.show()


# ===========================
# 3. Preprocessing
# ===========================
data, le_gender, le_purchase, scaler = preprocess_data(df)

X = data[['Age','EstimatedSalary','Gender']]
y = data['Purchased']

# ===========================
# 4. Train/Test Split
# ===========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ===========================
# 5. Train Gaussian NB
# ===========================
model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"Akurasi Model: {acc}")


# ===========================
# 6. Confusion Matrix
# ===========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d")
plt.title("Confusion Matrix")
plt.show()


# ===========================
# 7. Analisis predict_proba
# ===========================
sample = X_test.iloc[0:1]
true_label = y_test.iloc[0]

pred = model.predict(sample)[0]
prob = model.predict_proba(sample)[0]

print("\n=== Probabilitas Sample ===")
print("True Label:", true_label)
print("Prediksi:", pred)
print("Probabilitas:", prob)


# ===========================
# 8. Simulasi 2 Data Baru
# ===========================
A = [[22, 150000, 1]]     # muda, gaji tinggi
A = scaler.transform(A)
print("\nUser A:", model.predict(A), model.predict_proba(A))

B = [[60, 20000, 1]]      # tua, gaji rendah
B = scaler.transform(B)
print("User B:", model.predict(B), model.predict_proba(B))
