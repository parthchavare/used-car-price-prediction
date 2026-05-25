# 🚗 Used Car Price Prediction

### Driven by Data. Powered by AI.

A Machine Learning web application that predicts the fair market price of used cars based on vehicle specifications and listing details.

Built using:
- Python
- Scikit-learn
- Streamlit
- Pandas
- NumPy

---

## ✨ Features

- Dynamic Brand → Model selection
- Real-time price prediction
- Intelligent feature preprocessing
- Luxury and economy car support
- Responsive Streamlit interface
- Machine Learning pipeline integration

---

## 📊 Machine Learning Details

### Model Used
- Random Forest Regressor

### Feature Engineering
- KM per year
- Power-to-engine ratio
- Rare model handling
- Log transformation of target variable

### Evaluation Metrics

| Metric | Score |
|---|---|
| MAE | ~96,732 |
| RMSE | ~214,186 |
| R² Score | ~0.924 |

---

## 📁 Project Structure

```text
ucpp/
│
├── app.py
├── logic.py
├── pipeline.pkl.gz
├── requirements.txt
├── README.md
├── .gitignore
│
└── Data/
    └── cars.csv