
from flask import Flask, request, render_template, redirect, url_for, send_file
import pandas as pd, pickle, io
from pathlib import Path
import matplotlib.pyplot as plt

app = Flask(__name__)
BASE = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE / 'model' / 'employee_performance_model.pkl'
DATA_PATH = BASE / 'data' / 'employees.csv'

# load model
model = None
def load_model():
    global model
    if model is None:
        with open(MODEL_PATH,'rb') as f:
            model = pickle.load(f)
    return model

@app.route('/')
def index():
    df = pd.read_csv(DATA_PATH)
    top = df.sort_values('rating', ascending=False).head(10).to_dict(orient='records')
    return render_template('index.html', top=top)

@app.route('/predict', methods=['GET','POST'])
def predict():
    model = load_model()
    departments = sorted(pd.read_csv(DATA_PATH)['department'].unique())
    if request.method == 'POST':
        dept = request.form['department']
        exp = int(request.form['experience'])
        hours = int(request.form['hours'])
        tasks = int(request.form['tasks'])
        projects = int(request.form['projects'])
        X = pd.DataFrame([{'department':dept,'experience_years':exp,'hours_worked_month':hours,'tasks_completed':tasks,'projects':projects}])
        pred = model.predict(X)[0]
        return render_template('predict.html', result=pred, departments=departments, inp=request.form)
    return render_template('predict.html', departments=departments, result=None, inp=None)

@app.route('/chart')
def chart():
    df = pd.read_csv(DATA_PATH)
    # generate a simple bar chart: average rating per department
    grp = df.groupby('department')['rating'].mean().sort_values(ascending=False)
    plt.figure()
    grp.plot(kind='bar')
    plt.title('Average Rating by Department')
    plt.xlabel('Department')
    plt.ylabel('Average Rating')
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    buf.seek(0)
    return send_file(buf, mimetype='image/png')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
