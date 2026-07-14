import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("../dataset/parkinsons_data.csv")

print("=" * 50)
print("Dataset Loaded Successfully")
print("=" * 50)

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Shape :", df.shape)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows :", df.duplicated().sum())

df.drop_duplicates(inplace=True)

X = df.drop(["Patient_Name", "Parkinson_Status"], axis=1)

y = df["Parkinson_Status"]

print("\nFeatures :", X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)

svm = SVC(kernel="rbf")

svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_pred)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nModel Accuracy")
print("-" * 30)

print(f"Logistic Regression : {lr_accuracy*100:.2f}%")
print(f"SVM                 : {svm_accuracy*100:.2f}%")
print(f"Random Forest       : {rf_accuracy*100:.2f}%")

accuracies = {
    "Logistic Regression": lr_accuracy,
    "SVM": svm_accuracy,
    "Random Forest": rf_accuracy
}

best_model_name = max(accuracies, key=accuracies.get)

print("\nBest Model :", best_model_name)

if best_model_name == "Logistic Regression":
    best_model = lr
elif best_model_name == "SVM":
    best_model = svm
else:
    best_model = rf

joblib.dump(best_model, "parkinson_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel Saved Successfully!")

print("\nClassification Report\n")

prediction = best_model.predict(X_test)

print(classification_report(y_test, prediction))