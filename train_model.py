
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv('data/employees.csv')

X = df[['department','experience_years','hours_worked_month','tasks_completed','projects']]
y = df['rating']

categorical = ['department']
numeric = ['experience_years','hours_worked_month','tasks_completed','projects']

preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical)
], remainder='passthrough')

model = Pipeline([
    ('pre', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model.fit(X_train, y_train)
preds = model.predict(X_test)
print('Accuracy:', accuracy_score(y_test,preds))
print(classification_report(y_test,preds))

# save model
with open('model/employee_performance_model.pkl','wb') as f:
    pickle.dump(model,f)
print('Model saved to model/employee_performance_model.pkl')
