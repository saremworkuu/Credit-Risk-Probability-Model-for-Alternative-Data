import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# ==========================================
# TASK 3: FEATURE ENGINEERING
# ==========================================

def extract_time_features(df):
    """Extract hour, day, month, year from transaction timestamp."""
    df = df.copy()
    df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
    df['Hour'] = df['TransactionStartTime'].dt.hour
    df['Day'] = df['TransactionStartTime'].dt.day
    df['Month'] = df['TransactionStartTime'].dt.month
    df['Year'] = df['TransactionStartTime'].dt.year
    return df

def build_preprocessing_pipeline():
    """
    Build Scikit-Learn reproducible pipeline for encoding / scaling.
    """
    categorical_features = ['ProviderId', 'ProductCategory', 'ChannelId', 'PricingStrategy']
    numerical_features = ['Amount', 'Value', 'Hour', 'Day', 'Month', 'Year']

    # We will One-Hot encode categoricals, and Standardize numericals
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='passthrough'
    )
    
    return preprocessor

# (At this stage in Task 3, you would just test that the features encode correctly without the target variable)