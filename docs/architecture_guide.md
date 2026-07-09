# Technical Architecture & Feature Engineering Guide

## 📊 1. Customer Churn Model Pipeline
* **Feature Selection:** Built using customer demographic details (`gender`, `Partner`, `Dependents`) alongside active service metrics (`tenure`, `MonthlyCharges`, `TotalCharges`).
* **Preprocessing Layer:** Missing values in continuous dimensions are imputed via column medians. Categorical labels are converted to binary format using standard Label Encoding.
* **Algorithm Choice:** Logistic Regression was chosen for high-speed, binary probability outputs, providing excellent structural interpretability for business retention strategies.

## 🛍️ 2. Supermarket Sales Regression Pipeline
* **Feature Selection:** Extracted core elements including transactional branches, customer loyalty tier flags, gender tags, product line categories, and chronological data points (extracted hours and months).
* **Preprocessing Layer:** Categorical properties are converted into machine-readable numeric formats via standard sequential label assignment.
* **Algorithm Evaluation:** Evaluated across both simple structural algorithms (Linear Regression) and advanced multi-tree ensembles (Random Forest Regressor). Due to a flat statistical correlation profile across the raw feature combinations, the target variable exhibits zero predictable variance under current data collection conditions.