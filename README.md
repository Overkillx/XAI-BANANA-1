# XAI-BANANA-1

Assignment Overview

This assignment addresses the Banana Problem (Unit 1) for the course Explainable AI (UE23AM342BA3). The goal is to design a Python-based system that predicts disease risk using medical data and provides transparent, human-readable explanations for its decisions using Generalized Additive Models (GAMs). Unlike "black-box" models, GAMs allow us to see exactly how each biological factor (Age, BMI, Blood Pressure) influences the final risk score, making it a critical tool for healthcare applications where transparency is required.

Dataset

The model uses disease_risk.csv, which contains the following features:

age: Age of the patient.
bmi: Body Mass Index.
systolic_bp: Systolic Blood Pressure.
disease: Binary target variable (1 = Disease, 0 = No Disease).
Features & Tasks

Data Preprocessing: Loading medical data and splitting into training/testing sets.
GAM Training: Utilizing pygam to fit a LogisticGAM with splines to capture non-linear relationships.
Local Explanation: Selecting a high-risk patient and decomposing their prediction into feature-wise contributions.
Visualization:
Feature Contribution Plot: A horizontal bar chart showing the impact of each feature on a specific diagnosis.
Global Shape Plots: Visualizing the general medical trends across the entire dataset.
Installation

To run this project, ensure you have Python installed, then install the required pygam library:

Bash pip install pygam pandas matplotlib scikit-learn

How to Run Ensure disease_risk.csv is in the same directory as the script.

Execute the script:

Bash python3 gam.py

Model Interpretation Summary

The system provides a clear explanation for each prediction. For example, if a patient is predicted to have a disease, the model identifies whether it was driven primarily by high blood pressure, an elevated BMI, or age-related risk. By analyzing the Log-Odds contribution, clinicians can see if a factor "increases" (positive bar) or "decreases" (negative bar) the likelihood of disease.

Author

Course: Explainable AI (UE23AM342BA3) Unit: Unit 1 (Banana Problem) Department: CSE (AI&ML)
