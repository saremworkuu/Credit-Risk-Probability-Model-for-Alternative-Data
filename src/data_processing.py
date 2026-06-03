import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# ==========================================
# TASK 3: FEATURE ENGINEERING (From previous branch)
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
    """Build Scikit-Learn reproducible pipeline for encoding / scaling."""
    categorical_features = ['ProviderId', 'ProductCategory', 'ChannelId', 'PricingStrategy']
    numerical_features = ['Amount', 'Value', 'Hour', 'Day', 'Month', 'Year']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='passthrough'
    )
    return preprocessor


# ==========================================
# TASK 4: PROXY TARGET VARIABLE ENGINEERING
# ==========================================

def generate_rfm_and_proxy_label(df):
    """
    Calculate RFM and use K-Means clustering to create `is_high_risk` proxy label.
    """
    logging.info("Generating proxy target variable using RFM and K-Means...")
    
    # Ensure Timestamp is datetime
    df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
    snapshot_date = df['TransactionStartTime'].max() + pd.Timedelta(days=1)
    
    # Calculate RFM per customer
    rfm = df.groupby('CustomerId').agg({
        'TransactionStartTime': lambda x: (snapshot_date - x.max()).days, # Recency
        'TransactionId': 'count',                                         # Frequency
        'Amount': 'sum'                                                   # Monetary
    }).reset_index()
    
    rfm.rename(columns={'TransactionStartTime': 'Recency', 
                        'TransactionId': 'Frequency', 
                        'Amount': 'Monetary'}, inplace=True)
    
    # Scale RFM features before clustering
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
    
    # K-Means Clustering (3 segments)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # Identify the highest risk cluster (Least engaged: Worst Recency, Lowest Frequency/Monetary)
    cluster_means = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    high_risk_cluster = cluster_means.sort_values(by=['Frequency', 'Monetary'], ascending=True).index[0]
    
    # Assign binary target: 1 if high risk, 0 otherwise
    rfm['is_high_risk'] = (rfm['Cluster'] == high_risk_cluster).astype(int)
    
    # Merge back to raw dataset
    df = df.merge(rfm[['CustomerId', 'is_high_risk']], on='CustomerId', how='left')
    return df

def run_data_processing(raw_data_path, processed_data_path):
    """Main execution function to load, transform, and save the dataset."""
    logging.info(f"Loading raw data from {raw_data_path}...")
    df = pd.read_csv(raw_data_path)
    
    # Step 1: Add time features (Task 3)
    df = extract_time_features(df)
    
    # Step 2: Generate Proxy target (Task 4)
    df = generate_rfm_and_proxy_label(df)
    
    # Step 3: Fit/Transform Feature Pipeline (dropping IDs for training dataset to avoid leakage)
    target = df['is_high_risk']
    features_to_drop = ['TransactionId', 'BatchId', 'AccountId', 'SubscriptionId', 
                        'CustomerId', 'CurrencyCode', 'CountryCode', 'ProductId', 
                        'TransactionStartTime', 'is_high_risk']
    
    X = df.drop(columns=features_to_drop, errors='ignore')
    
    logging.info("Fitting preprocessing pipeline...")
    pipeline = build_preprocessing_pipeline()
    X_processed = pipeline.fit_transform(X)
    
    # Re-assemble DataFrame with column names for saving
    cat_names = pipeline.named_transformers_['cat'].get_feature_names_out(X.select_dtypes(include=['object', 'category']).columns)
    pass_names = [col for col in X.columns if col not in pipeline.named_transformers_['num'].feature_names_in_ and col not in pipeline.named_transformers_['cat'].feature_names_in_]
    
    # Handle column names correctly
    all_col_names = list(pipeline.named_transformers_['num'].feature_names_in_) + list(cat_names) + pass_names
    
    df_processed = pd.DataFrame(X_processed, columns=all_col_names)
    df_processed['is_high_risk'] = target.values
    
    logging.info(f"Saving processed data to {processed_data_path}...")
    df_processed.to_csv(processed_data_path, index=False)
    logging.info("Data processing complete!")

if __name__ == "__main__":
    run_data_processing('../data/raw/data.csv', '../data/processed/processed_data.csv')