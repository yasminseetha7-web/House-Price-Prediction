# House Price Prediction Using Machine Learning

## Project Overview
This project is a Machine Learning web application that predicts
California house prices using property and housing-related features.

The application uses Linear Regression and provides an interactive
user interface built with Streamlit.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Dataset
California Housing Dataset

Source:
https://github.com/ageron/handson-ml2/tree/master/datasets/housing

## Project Features
- Housing data loading and cleaning
- Exploratory Data Analysis (EDA)
- Missing value handling
- Feature correlation analysis
- Linear Regression model training
- Model evaluation using MAE, MSE, RMSE and R2 Score
- Trained model saving and loading
- Interactive house price prediction using Streamlit

## Machine Learning Algorithm
Linear Regression

## Model Input Features
- Longitude
- Latitude
- Housing Median Age
- Total Rooms
- Total Bedrooms
- Population
- Households
- Median Income

## Project Structure

House-Price-Prediction/
- data/
  - housing.csv
  - cleaned_housing.csv
- models/
  - house_price_model.pkl
- app.py
- data_analysis.py
- train_model.py
- requirements.txt
- README.md

## How to Run the Project

### 1. Install Dependencies

pip install -r requirements.txt

### 2. Run Data Analysis

python data_analysis.py

### 3. Train the Model

python train_model.py

### 4. Launch