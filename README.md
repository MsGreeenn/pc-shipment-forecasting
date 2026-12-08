# 💻 PC Market Intelligence & Shipment Forecasting

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Data](https://img.shields.io/badge/Data-2009--2026-green)

An interactive business analytics application integrating historical PC market analysis, machine learning forecasting, and production planning.

## 🚀 Live Demo

[Open Streamlit App](YOUR_STREAMLIT_URL)

No installation is required. If the app has gone to sleep, click the button to wake it up.

## 🎯 Project Overview

This project explores how historical PC shipment data and machine learning forecasts can support production, procurement, and inventory planning.

Our application connects three analytical stages:

**Descriptive Analytics → Predictive Analytics → Business Decision Support**

## 📊 Dataset

| Attribute | Description |
|---|---|
| Data Source | Statista / Gartner |
| Time Period | 2009Q1 – 2026Q1 |
| Frequency | Quarterly |
| Historical Periods | 69 quarters |
| Manufacturers | Dell, Lenovo, HP Inc., Apple, Asus, Acer |
| Measurement | PC shipments in millions of units |

## 🖥️ Application Features

### 1. Market Intelligence

Explore historical PC market trends and seasonal shipment patterns.

- Compare shipments across manufacturers.
- Customize the historical time range.
- Examine year-over-year growth.
- Identify quarterly seasonality.
- Review data coverage and missing observations.

### 2. ML Forecasting Lab

Customize and run interactive machine learning experiments.

**Available Models**

- Seasonal Naive (Benchmark)
- Ridge Regression
- Random Forest
- Support Vector Regression (SVR)

**Interactive Settings**

- Target manufacturer
- Local vs. global training strategy
- Number of quarterly lags
- Feature selection
- Model hyperparameters
- Historical backtest window
- Future forecast horizon (up to 8 quarters)

The application dynamically retrains the selected models using an expanding-window approach and recalculates MAE and RMSE based on historical backtesting data.

Users can also generate recursive multi-quarter forecasts.

### 3. Business Planning

Translate shipment forecasts into practical business planning scenarios.

Users can customize:

- Forecast model and planning quarter
- Shipment scenario adjustment
- Planned production volume
- Surplus cost per PC
- Shortfall cost per PC

The interactive cost curve illustrates the financial trade-off between overproduction and underproduction under different shipment scenarios.

## 🧪 Try It Yourself

1. Select Dell as the target manufacturer.
2. Navigate to the ML Forecasting Lab.
3. Select all six vendors as the training dataset.
4. Choose Ridge Regression and Random Forest.
5. Set the quarterly lags to 4 or 8.
6. Set the backtest window to 8 quarters.
7. Set the future forecast horizon to 8 quarters.
8. Click **Run experiment**.
9. Change the hyperparameters and observe how MAE and RMSE change.
10. Navigate to Business Planning and simulate a 10% increase or decrease in expected shipments.

## 🛠️ Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Openpyxl

## 📂 Repository Structure

```text
.
├── app.py
├── requirements.txt
├── PC shipments dataset.xlsx
└── README.md
```

## ⚙️ Run Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## 📌 Limitations

- Limited historical sample size.
- Limited external explanatory variables.
- Recursive forecasts may accumulate prediction errors.
- Historical backtesting performance does not guarantee future accuracy.
- Interactive model comparisons are exploratory rather than independent final evaluations.
- Business planning costs are hypothetical assumptions rather than actual manufacturer operating costs.

## 📚 Data Source

Statista / Gartner. Personal computer (PC) shipments worldwide from 1st quarter 2009 to 1st quarter 2026, by vendor.

## 💬 Feedback

Feel free to explore the application, experiment with different model configurations, and share your feedback!
