<div align="center">

🫀 CardioRisk AI

Cardiovascular Screening & Follow-up Support

An interactive machine-learning platform for cardiovascular risk awareness, predictive analysis, and model intelligence.

<br>

Explore Repository • Report an Issue

</div>

⸻

01 — Project Vision

Cardiovascular conditions require timely awareness and appropriate medical evaluation. CardioRisk AI explores how machine learning can support that process through an interactive screening interface.

Rather than presenting only a prediction, the application combines patient assessment, model benchmarking, performance analytics, feature importance, and follow-up guidance in a unified dashboard.

The objective: Transform health parameters into understandable machine-learning insights.

02 — Application Preview

<div align="center">

Dashboard Experience

<img src="assets/screenshots/cardiorisk-dashboard-overview.png" width="95%" alt="CardioRisk AI Dashboard">

Patient Assessment

<img src="assets/screenshots/cardiorisk-patient-assessment.png" width="95%" alt="Patient Assessment">

Screening Results

<img src="assets/screenshots/cardiorisk-screening-results.png" width="95%" alt="Screening Results">

Model Intelligence

<img src="assets/screenshots/cardiorisk-model-intelligence.png" width="95%" alt="Model Intelligence">
</div>

03 — Core Capabilities

Capability	Description
Patient Assessment	Interactive collection of supported health parameters
Neural Network Prediction	Machine-learning-based binary classification
Model Benchmarking	Comparison of three classification algorithms
Performance Analytics	Accuracy, precision, recall, F1-score and ROC-AUC
Model Interpretability	Permutation feature importance
Screening Guidance	Follow-up information alongside prediction results
Data Efficiency	Runtime dataset retrieval without permanent local storage

04 — Machine Learning Engine

Three classification approaches are evaluated:

01. Neural Network — MLPClassifier
Learns nonlinear relationships between input health parameters.

02. Logistic Regression
Provides a baseline for comparison.

03. Random Forest
Uses an ensemble of decision trees to capture nonlinear patterns.

Evaluation Framework

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix
* Stratified Cross-Validation
* Permutation Feature Importance

The dashboard displays the results of the configured evaluation process. Metrics can vary with the data split and environment.

05 — System Architecture

             CARDIORISK AI PIPELINE
                Patient Inputs
                      |
                      v
              Data Validation
                      |
                      v
             Feature Preparation
                      |
                      v
              Model Training
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Neural       Logistic    Random
       Network     Regression   Forest
          |           |           |
          +-----------+-----------+
                      |
                      v
              Model Evaluation
                      |
          +-----------+-----------+
          |                       |
          v                       v
    Feature Analysis       Performance Metrics
          |                       |
          +-----------+-----------+
                      |
                      v
             Screening Results
                      |
                      v
             Streamlit Dashboard

06 — Dataset Intelligence

Source: UCI Statlog Heart Disease Dataset

Dataset Property	Details
Records	270
Input Features	13
Target	Binary classification
Processing	In-memory
Data Storage	No permanent dataset copy required

The dataset is retrieved at runtime, avoiding unnecessary dataset files in the repository.

07 — Technology Stack

Layer	Technologies
Programming	Python
Interface	Streamlit
Machine Learning	Scikit-learn
Data Processing	Pandas, NumPy
Visualisation	Plotly
Testing	Pytest
Development	Git, GitHub

08 — Quick Start

git clone https://github.com/saloniganvir2004-sketch/Heart-Disease-Prediction-Neural-Network.git
cd Heart-Disease-Prediction-Neural-Network
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

Open the application:

http://localhost:8501

Run Tests

pytest -v

09 — Repository Structure

Heart-Disease-Prediction-Neural-Network/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── data_engine.py
│   ├── model.py
│   └── analytics.py
│
├── tests/
│   └── test_model.py
│
├── assets/
│   └── screenshots/
│
└── Heart_Disease_Prediction_ANN.ipynb

10 — Responsible AI & Limitations

CardioRisk AI is an educational machine-learning project, not a clinically validated medical system.

* Predictions are not medical diagnoses.
* Outputs are not calibrated individual risk probabilities.
* Dataset limitations may affect generalisation.
* Results must not be used for treatment or emergency decisions.
* Personal health concerns should be discussed with qualified healthcare professionals.

11 — Future Development

* SHAP-based explainability.
* External dataset validation.
* Model calibration and robustness evaluation.
* Improved patient-history analytics.
* Expanded screening and visualisation capabilities.

⸻

<div align="center">

Built by Saloni Ganvir

MSc Artificial Intelligence & Data Analytics

GitHub

CardioRisk AI — Making Machine Learning More Understandable.

</div>