# 🏠 Bangalore House Price Prediction

An end-to-end **Machine Learning and Explainable AI project** that predicts residential property prices in Bangalore using property attributes such as location, area, BHK, bathrooms, balcony, age, and metro accessibility.

🔗 **Live Demo:** https://house-price-project-f6ysvszytudplo5dhcosub.streamlit.app/
🔗 **GitHub Repository:** https://github.com/IQRAFARHEENS/house-price-project

---

## 📌 Project Overview

This project demonstrates a complete ML workflow:

* Data loading and cleaning
* Missing value handling
* Outlier removal
* Exploratory Data Analysis (EDA)
* Feature engineering
* Model training and evaluation
* Explainable AI / feature importance analysis
* Interactive web application deployment using Streamlit

The goal is to build a **transparent, interpretable, and deployable house price prediction system** rather than just a notebook-based model.

---

## ✨ Key Features

* 📊 **EDA visualizations** for price distribution and location-wise analysis
* 🧹 **Data preprocessing pipeline** using Scikit-learn
* 🤖 Comparison of **Linear Regression** and **Random Forest**
* 💾 Trained model saved using `joblib`
* 🔍 **Explainability module** with feature importance analysis
* 🌐 **Interactive Streamlit web app** for real-time predictions
* 📁 Clean production-style project structure

---

## 🧠 Why This Project Stands Out

Unlike many beginner ML projects that only contain a notebook, this project includes:

* a reusable preprocessing pipeline,
* model serialization,
* explainability analysis,
* visualization outputs,
* and a deployable web interface.

This makes it closer to a **real-world ML application** and demonstrates both data science and deployment skills.

---

## 🛠️ Tech Stack

| Category          | Technologies                |
| ----------------- | --------------------------- |
| Programming       | Python                      |
| Data Processing   | Pandas, NumPy               |
| Visualization     | Matplotlib, Seaborn         |
| Machine Learning  | Scikit-learn                |
| Model Persistence | Joblib                      |
| Explainability    | Feature Importance Analysis |
| Web Application   | Streamlit                   |
| Version Control   | Git & GitHub                |

---

## 📂 Project Structure

```text
house-price-project/
│
├── data/
│   └── raw_bangalore_housing.csv
│
├── models/
│   └── house_price_model.pkl
│
├── notebooks/
│   ├── 01_eda_and_baseline_model.py
│   └── plots/
│       ├── price_distribution.png
│       ├── avg_price_by_location.png
│       ├── shap_summary.png
│       └── feature_importance.csv
│
├── src/
│   ├── generate_sample_data.py
│   └── explain_model.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 📈 Dataset

The dataset contains **3,000 Bangalore residential property records** with features such as:

* Location
* BHK
* Total square feet
* Bathrooms
* Balcony
* Property age
* Metro proximity
* Price in lakhs

---

## ⚙️ Model Performance

| Model             | RMSE (Lakhs) |  R² Score |
| ----------------- | -----------: | --------: |
| Linear Regression |     **7.98** | **0.948** |
| Random Forest     |         8.16 |     0.946 |

🏆 **Best Model:** Linear Regression

The baseline model explains approximately **94.8% of the variance** in house prices.

---

## 🔍 Explainable AI

The project includes an interpretability module that extracts feature importance from the trained pipeline after preprocessing and one-hot encoding. This helps understand which factors most strongly influence predicted house prices.

Generated outputs:

* `shap_summary.png`
* `feature_importance.csv`

---

## 🌐 Web Application

Run locally:

```bash
python -m streamlit run app.py
```

The application allows users to enter property details and instantly receive a predicted Bangalore house price.

---

## 🚀 Deployment

The app is deployed using **Streamlit Community Cloud**.

**Live App:** *(Add deployed URL here)*

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/IQRAFARHEENS/house-price-project.git
cd house-price-project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

---

## 📊 Sample Prediction

| Feature         | Value      |
| --------------- | ---------- |
| Location        | Whitefield |
| BHK             | 3          |
| Sqft            | 1500       |
| Bathrooms       | 3          |
| Balcony         | 2          |
| Age             | 5 years    |
| Near Metro      | Yes        |
| Predicted Price | ~₹79 Lakhs |

---

## 🎯 Learning Outcomes

Through this project I gained hands-on experience in:

* Data cleaning and preprocessing
* Feature engineering
* Model evaluation metrics (RMSE, R²)
* Scikit-learn pipelines
* Model serialization
* Explainable AI concepts
* Streamlit deployment
* Git and GitHub workflows

---

## 👩‍💻 Author

**Iqra Farheen S**
B.E. Artificial Intelligence & Machine Learning
Dr. T. Thimmaiah Institute of Technology

* GitHub: https://github.com/IQRAFARHEENS
* LinkedIn: www.linkedin.com/in/iqrafarheens
* Email: [iqrafarheen675@gmail.com](mailto:iqrafarheen675@gmail.com)

---

## ⭐ If you found this project useful

Please consider **starring the repository** and sharing feedback.
