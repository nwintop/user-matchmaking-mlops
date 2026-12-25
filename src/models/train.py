import pandas as pd
import joblib
from pathlib import Path
from  sklearn.model_selection import train_test_split,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,recall_score,f1_score,roc_auc_score
)


df = pd.read_csv('data/processed/training_data.csv')



X = df.drop(columns=["target"])
y =df["target"]

X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("regression", LogisticRegression(max_iter=1000))
])


model.fit(X_train,y_train)

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

print("accuracy_score:", accuracy_score(y_test,y_pred))
print("precision_score:", precision_score(y_test,y_pred))
print("recall_score:", recall_score(y_test,y_pred))
print("f1_score:", f1_score(y_test,y_pred))
print("roc_auc_score",roc_auc_score(y_test,y_prob))

Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/matchmaking_model.pkl")
print("\nModel saved successfully!")