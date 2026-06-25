# 🌱 CropSense-ML: AI-Powered Smart Agriculture

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green.svg)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit%20%7C%20HTML5-orange.svg)

**CropSense-ML** is a machine learning-driven, interactive agricultural dashboard designed to automate and optimize irrigation decisions. By analyzing real-time environmental telemetry, the system calculates precise moisture requirements to conserve water, reduce labor, and maximize crop yields.

---

## 🎯 Project Overview
Traditional farming often relies on rigid watering schedules or manual soil checks, leading to severe water waste and stressed crops. CropSense-ML solves this by evaluating combinations of environmental factors using a trained **Random Forest Classifier** to output a highly accurate binary verdict: **Irrigate** or **Hold Water**.

### ✨ Key Features
* **Machine Learning Engine:** Trained on 16,400+ records of agricultural data to recognize complex patterns between soil types, crop growth stages, and climate.
* **Live Environmental Telemetry:** Dynamic sliders allow users to input real-time Temperature (°C), Relative Humidity (%), and Moisture Index (MOI).
* **Multi-Factor Analysis:** Adjusts algorithmic thresholds based on physical soil characteristics (e.g., Sandy vs. Clay) and delicate crop life cycles (e.g., Germination vs. Maturity).
* **Dual Frontend Architecture:** * A Python-based **Streamlit** dashboard with interactive 3D spatial mapping via Plotly.
  * A sleek, glassmorphic **Web UI** (HTML/CSS/JS) featuring realistic environmental backgrounds and live metric tracking.

---

## 🛠️ Technology Stack
* **Data Science & ML:** `Pandas`, `NumPy`, `Scikit-Learn` (Random Forest, Standard Scaler, One-Hot Encoding)
* **Python Frontend (Dashboard):** `Streamlit`, `Plotly Express`
* **Web Frontend (UI):** `HTML5`, `CSS3` (Glassmorphism), `JavaScript` (Vanilla)
* **Deployment & Version Control:** `Git`, `GitHub`

---

## 🚀 Installation & Setup

To run the Streamlit AI Dashboard locally on your machine, follow these steps:

**1. Clone the repository**
```bash
git clone [https://github.com/Prajwal-Supekar/CropSense-ML.git](https://github.com/Prajwal-Supekar/CropSense-ML.git)
cd CropSense-ML
