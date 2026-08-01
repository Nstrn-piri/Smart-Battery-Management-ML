# Smart-Battery-Management-ML
# 🔋 Smart Battery Management using Machine Learning

## Overview

This project predicts whether a battery should be charged or discharged based on the operating conditions of a photovoltaic (PV) system.

The project is developed as a Machine Learning practice for future Reinforcement Learning research in Battery Energy Management Systems (BEMS).

---

## Dataset

Features

- Solar Generation
- Electrical Load
- Electricity Price
- Battery State of Charge
- Surplus Energy
- Solar/Load Ratio

Target

- 0 → Charge Battery
- 1 → Discharge Battery

---

## Feature Engineering

Additional features:

- Surplus = Solar − Load
- Ratio = Solar / Load

---

## Machine Learning Models

The following models are compared:

- Logistic Regression
- Decision Tree
- Random Forest

---

## Data Preprocessing

- Train/Test Split
- StandardScaler
- Pipeline

---

## Evaluation

Model performance is evaluated using Accuracy Score.

---

## Visualization

The project includes:

- Solar Generation
- Electricity Price
- Battery State
- Scatter Plot
- Histogram
- Action Distribution

---

## Libraries

- pandas
- matplotlib
- scikit-learn
- joblib

---

## Project Structure

```
data/
models/
images/
src/
README.md
requirements.txt
```

---

## Future Work

- Real PV datasets
- Battery degradation model
- Reinforcement Learning
- Deep Reinforcement Learning
## Battery Level

![](images/battery.png)
