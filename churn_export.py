import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import os

df = pd.read_csv("data/customer_churn.csv")
categorical_cols = df.select_dtypes(include='object').columns
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

features = ['gender', 'tenure', 'MonthlyCharges', 'Contract', 'InternetService']
X = df[features]

model = joblib.load("models/churn_model.pkl")
predictions = model.predict(X)
pred_probs = model.predict_proba(X)[:, 1]

df['Predicted_Churn'] = predictions
df['Churn_Probability'] = pred_probs

os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/predicted_churn.csv", index=False)
print("✅ Exported churn predictions to outputs/predicted_churn.csv")
