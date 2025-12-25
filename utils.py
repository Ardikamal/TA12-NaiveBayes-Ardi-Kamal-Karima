import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_dataset(csv_path):
    """
    Load dataset CSV dari path.
    """
    df = pd.read_csv(csv_path)
    return df


def preprocess_data(df):
    """
    Encoding untuk Gender dan Purchased, scaling numerik.
    """

    # Copy dataset
    data = df.copy()

    # Label Encoding
    le_gender = LabelEncoder()
    data['Gender'] = le_gender.fit_transform(data['Gender'])

    le_purchase = LabelEncoder()
    data['Purchased'] = le_purchase.fit_transform(data['Purchased'])

    # Scaling
    scaler = StandardScaler()
    data[['Age','EstimatedSalary']] = scaler.fit_transform(data[['Age','EstimatedSalary']])

    return data, le_gender, le_purchase, scaler
