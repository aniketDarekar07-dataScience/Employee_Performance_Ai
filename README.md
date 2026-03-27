
# AI-Powered Employee Performance Predictor (Internship Project)

**Description**
A small internship-ready project that trains a machine learning model to predict employee performance rating (1-5)
from features like department, experience, hours worked, tasks completed, and projects. The project includes a small web dashboard (Flask)
to view top employees, predict ratings for a single employee, and display a chart.

**Project Structure**
- data/employees.csv  : Sample dataset (synthetic)
- model/               : Saved trained model
- train_model.py       : Script to retrain model (creates model/employee_performance_model.pkl)
- web/app.py           : Flask web application (templates in web/templates)
- notebooks/           : (empty) for any Jupyter notebooks
- README.md            : This file
- requirements.txt     : Python dependencies

**Quick Start (local)**

1. Create a Python virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate    # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. (Optional) Retrain model:
   ```bash
   python train_model.py
   ```

3. Run the web app:
   ```bash
   cd web
   python app.py
   ```
   Open http://127.0.0.1:5000 in your browser.

**Creator:** Aniket Darekar (generated per user request)

**Notes**
- Model and dataset are synthetic for demo and evaluation. For production use, replace dataset with real company data and retrain.
- The model uses a RandomForestClassifier. You can experiment with other algorithms in `train_model.py`.
