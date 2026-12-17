# AI-Stock-Predictor
AI-powered stock market prediction and financial analytics platform using Python, machine learning, historical market data, and data visualization to analyze price trends and forecast stock movements.

# AI Stock Predictor

## Project Overview
A machine learning-based financial analytics project that
uses historical stock market data, technical indicators,
and Random Forest regression to estimate future stock prices.

## Key Features
- Historical stock market data collection
- AI-powered stock price estimation
- Financial trend and volatility analysis
- Technical indicator calculation
- Automated data visualization
- Machine learning performance evaluation
- Support for multiple stock tickers

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Yahoo Finance API
- Random Forest Regression

## Stock Price Prediction
![Stock Predictions](predictions.png)

## Feature Importance
![Feature Importance](feature_importance.png)

## Methodology
The model processes historical stock prices, calculates
moving averages, returns, and volatility, and uses a
Random Forest algorithm to estimate next-session prices.

A chronological training and testing split is used to
evaluate performance against a last-price baseline.

## Installation
pip install -r requirements.txt

## Execution
python predictor.py --ticker AAPL

## Demo Mode
python predictor.py --demo

## Skills Demonstrated
Machine Learning, Artificial Intelligence, Financial
Analytics, Predictive Modeling, Feature Engineering,
Statistical Analysis, Data Visualization, and Python.

## Limitations
The included graphs use simulated market data.
Real-market performance requires further validation.
This project is intended for educational and research purposes.
