# churnPrediction
(Note: pls update the path for csv file as per your device)
using ML concepts to implement Churn Prediction of a bank 
I tried two different approaches for predicting customer churn:
Deep Learning – I built a simple model using neural networks.
Machine Learning – I used several ML models, and tested them both with and without hyperparameter tuning to see how much the accuracy changed.
To handle skewed data, I applied a technique called PowerTransformer (Yeo-Johnson) to make the data more normally distributed. But honestly, it didn’t make a huge difference in the accuracy of the ML models.
Finally, I created a Streamlit web app so users can interact with the model and get instant predictions through a simple interface.
