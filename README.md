# Lasso Path Explorer

A professional, interactive Streamlit application for understanding and visualizing Lasso Regression.

## 🚀 Live Demo

**[Try the app here!](https://yanin-p-lasso-path-explorer-app-ovhjxx.streamlit.app/)**

The app is deployed and ready to use. No installation required!

## Features

- **Data Management**: Upload your own CSV or use built-in datasets (California Housing, Diabetes)
- **Interactive Lasso Path**: Visualize how coefficients change as regularization strength increases
- **Cross-Validation Optimizer**: Automatically find optimal alpha using LassoCV
- **Real-time Predictions**: Interactive interface to make predictions with live updates
- **Model Comparison**: Compare Lasso, Ridge, and OLS side-by-side

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the app:
```bash
streamlit run app.py
```

## Usage

1. Select a dataset from the sidebar (built-in or upload your own CSV)
2. Choose your target variable and features
3. Explore the different tabs:
   - **Data Overview**: Preview your data and statistics
   - **Lasso Path**: See how coefficients change with alpha
   - **Cross-Validation**: Find the optimal alpha value
   - **Predictions**: Make predictions with interactive controls
   - **Model Comparison**: Compare different regression models

## Requirements

- Python 3.8+
- See `requirements.txt` for package versions

## Deployment

This app is ready to deploy on Streamlit Cloud. Simply:
1. Push to GitHub
2. Connect your repository to Streamlit Cloud
3. Deploy!

