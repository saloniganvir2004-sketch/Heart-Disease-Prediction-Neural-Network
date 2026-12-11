CardioRisk AI – Cardiovascular Screening & Follow-up Support

CardioRisk AI is a machine-learning-based cardiovascular screening application designed to help users understand potential heart disease risk indicators through an interactive assessment dashboard.

The system uses machine learning models to analyse patient health parameters, compare predictive performance, and provide screening insights with appropriate follow-up guidance.

Disclaimer: This application is an educational decision-support tool. It is not clinically validated, does not provide a medical diagnosis, and must not replace professional medical advice.

Project Overview

Cardiovascular diseases are a major public health concern. Early awareness of risk indicators can encourage individuals to seek timely medical evaluation.

CardioRisk AI addresses this problem by combining machine learning, patient assessment, model evaluation, and interactive data visualisation in one application.

Key Features

* Interactive patient assessment dashboard.
* Neural Network-based heart disease prediction.
* Comparison with Logistic Regression and Random Forest.
* Model evaluation using accuracy, precision, recall, F1-score, and ROC-AUC.
* Confusion matrix visualisation.
* Permutation-based feature importance analysis.
* Screening results with follow-up guidance.
* Dataset loaded directly into memory without requiring manual dataset downloads.

Application Screenshots

Dashboard Overview

Patient Assessment

Screening Results

Model Intelligence

Machine Learning Models

The application compares three machine learning approaches:

Model	Purpose
Neural Network (MLPClassifier)	Learns nonlinear patterns in patient health data
Logistic Regression	Provides a traditional classification baseline
Random Forest	Captures nonlinear relationships using an ensemble approach

Evaluation Metrics

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix
* Stratified Cross-Validation

The dashboard displays model evaluation results based on the configured dataset split and evaluation process.

Dataset

Dataset: UCI Statlog Heart Disease Dataset

* 270 patient records.
* 13 input features.
* Binary classification task.
* Loaded directly into memory from its public source.
* No permanent dataset copy is required.

Technology Stack

* Python
* Streamlit
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Pytest

System Architecture

Patient Health Parameters
          |
          v
Data Loading and Validation
          |
          v
Data Preprocessing
          |
          v
Train-Test Split
          |
          v
Machine Learning Models
          |
          +--------------------+
          |                    |
          v                    v
    Neural Network       Baseline Models
          |              Logistic Regression
          |              Random Forest
          |                    |
          +--------------------+
                   |
                   v
            Model Evaluation
                   |
                   v
         Screening Assessment
                   |
                   v
       Follow-up Support Guidance
                   |
                   v
          Streamlit Dashboard

Installation and Setup

1. Clone the Repository

git clone https://github.com/saloniganvir2004-sketch/Heart-Disease-Prediction-Neural-Network.git

2. Navigate to the Project

cd Heart-Disease-Prediction-Neural-Network

3. Create a Virtual Environment

python3 -m venv .venv

4. Activate the Environment

source .venv/bin/activate

5. Install Dependencies

pip install -r requirements.txt

6. Run the Application

streamlit run app.py

The application will open in your browser at:

http://localhost:8501

Run Tests

Execute the test suite using:

pytest -v

Project Structure

Heart-Disease-Prediction-Neural-Network/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── Heart_Disease_Prediction_ANN.ipynb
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
└── assets/
    └── screenshots/
        ├── cardiorisk-dashboard-overview.png
        ├── cardiorisk-patient-assessment.png
        ├── cardiorisk-screening-results.png
        └── cardiorisk-model-intelligence.png

Responsible Use

CardioRisk AI is intended for educational and informational purposes.

* Predictions should not be interpreted as confirmed diagnoses.
* Model outputs may contain errors and biases.
* The dataset is limited and may not represent all populations.
* Screening results should be reviewed by qualified healthcare professionals.
* The application is not intended for emergency medical decisions.

Future Enhancements

* External validation using additional cardiovascular datasets.
* Improved model calibration and explainability.
* SHAP-based feature interpretation.
* Enhanced patient history and risk-factor visualisation.
* More comprehensive model robustness testing.
* Accessibility and usability improvements.

Author

Saloni Ganvir

MSc Artificial Intelligence & Data Analytics

GitHub: https://github.com/saloniganvir2004-sketch

⸻

CardioRisk AI – Applying Machine Learning to Cardiovascular Risk Awareness.