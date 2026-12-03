# AI-Based Food Waste Prediction and Smart Donation Recommendation System

## Project Overview

Food waste is a major problem in society. Large amounts of food are wasted every day in hotels, restaurants, households, schools, and supermarkets.

This project uses Machine Learning to predict the estimated amount of food waste and provides smart donation recommendations to encourage responsible food management.

The application is developed using Python and Streamlit.

## Objectives

- Predict estimated food waste using Machine Learning.
- Provide smart donation recommendations.
- Display prediction results through an interactive dashboard.
- Provide analytics and insights.
- Encourage food waste reduction and responsible food management.

## Features

1. **Home Dashboard** – Displays an overview of the application.
2. **Food Waste Prediction** – Estimates food waste based on user inputs.
3. **Smart Donation** – Suggests possible donation options.
4. **Analytics and Insights** – Displays prediction information.
5. **Waste Reduction Tips** – Provides suggestions to reduce food waste.
6. **ML Model Information** – Displays details about the machine learning model.

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- Ridge Regression
- Joblib
- GitHub
- Streamlit Community Cloud

## Machine Learning Model

The application uses a pre-trained Ridge Regression model.

- Algorithm: Ridge Regression
- Regularization parameter: Alpha = 10.0
- Input features: 20
- Prediction target: Waste in kg per person per day

The saved model is loaded using Joblib and used for inference.

## Project Structure

```text
Food_Waste_HF_Inference/
│
├── app.py
├── model_food_waste.pkl
├── requirements.txt
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

Execute this command in the terminal:

```bash
streamlit run app.py
```

The application will open in your web browser.

## Purpose and Benefits

- Helps estimate food waste.
- Encourages food donation awareness.
- Supports better food management.
- Promotes sustainable practices.
- Creates awareness about reducing food wastage.

## Future Enhancements

- Use real-world food waste datasets.
- Improve prediction accuracy through model evaluation.
- Integrate verified food donation organizations.
- Store prediction history for trend analysis.
- Add more advanced analytics.

## Important Note

The current model was trained using synthetic data. Its predictions are educational estimates and require validation using real-world data before practical deployment.

## Conclusion

This project combines Machine Learning and an interactive Streamlit dashboard to estimate food waste and suggest possible donation actions. Its goal is to encourage food waste reduction and promote sustainable food management.