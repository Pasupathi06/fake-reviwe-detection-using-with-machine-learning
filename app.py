import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, recall_score, roc_curve, roc_auc_score
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score
import matplotlib.pyplot as plt


df = pd.read_csv('fake.csv')
df1 = pd.read_csv('fakereview1.csv')

print(df1.head())
 


print(df1.shape)


print(df1.info())

 


print(df1.tail(10))


print(df1.describe())

print(df1.info())




df1.describe([0.10,0.25,0.50,0.75,0.90,0.95,0.99]).T







target_distribution = df['CLASS_LABEL'].value_counts(normalize=True) * 100
print("Target variable distribution (%):\n", target_distribution)



X, y = df.drop('CLASS_LABEL', axis=1), df['CLASS_LABEL']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


 

 

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



knn = KNeighborsClassifier()
knn.fit(X_train_scaled, y_train)



logistic_regression = LogisticRegression()
logistic_regression.fit(X_train_scaled, y_train)


svc = SVC()
svc.fit(X_train_scaled, y_train)




models = {
    
    "KNN": knn,
    "Logistic Regression": logistic_regression,
    "SVC": svc
}

for name, model in models.items():
    y_pred = model.predict(X_test_scaled if name in ["KNN", "Logistic Regression", "SVC"] else X_test)
    print(f"{name} Classification Report:")
    print(classification_report(y_test, y_pred))
    print("-" * 55)

'''
def evaluate_model_performance(models, X_test, X_test_scaled, y_test):
    for name, model in models.items():
        y_pred = model.predict(X_test_scaled if name in ["KNN", "Logistic Regression", "SVC"] else X_test)
        print(f"Model: {name}")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
        print(f"Precision: {precision_score(y_test, y_pred):.2f}")
        print(f"Recall: {recall_score(y_test, y_pred):.2f}")
        print(f"F1 Score: {f1_score(y_test, y_pred):.2f}")
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 25)

evaluate_model_performance(models, X_test, X_test_scaled, y_test)

'''

def evaluate_recall(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return recall_score(y_test, y_pred)


print("KNN Recall:", evaluate_recall(knn, X_test_scaled, y_test))
print("Logistic Regression Recall:", evaluate_recall(logistic_regression, X_test_scaled, y_test))
print("SVC Recall:", evaluate_recall(svc, X_test_scaled, y_test))



plt.figure(figsize=(10, 6))

for name, model in models.items():
    if hasattr(model, "predict_proba"):
        y_pred_prob = model.predict_proba(X_test_scaled if name in ["KNN", "Logistic Regression", "SVC"] else X_test)[:, 1]
    else:
        y_pred_prob = model.decision_function(X_test_scaled if name in ["KNN", "Logistic Regression", "SVC"] else X_test)
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC: {roc_auc_score(y_test, y_pred_prob):.3f})")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.title("ROC Curve Comparison")
plt.show()


def plot_model_comparison(models, X_test, X_test_scaled, y_test):
    metrics = {"Accuracy": [], "Precision": [], "Recall": [], "F1 Score": []}
    model_names = []
    
    for name, model in models.items():
        y_pred = model.predict(X_test_scaled if name in ["KNN", "Logistic Regression", "SVC"] else X_test)
        metrics["Accuracy"].append(accuracy_score(y_test, y_pred))
        metrics["Precision"].append(precision_score(y_test, y_pred))
        metrics["Recall"].append(recall_score(y_test, y_pred))
        metrics["F1 Score"].append(f1_score(y_test, y_pred))
        model_names.append(name)

    metrics_df = pd.DataFrame(metrics, index=model_names)
    metrics_df.plot(kind='bar', figsize=(10, 6))
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xlabel("Models")
    plt.legend(loc="lower right")
    plt.show()

plot_model_comparison(models, X_test, X_test_scaled, y_test)
