# src/data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess_data(filepath):
    print(f"Reading data from: {filepath}...")
    # 1. Load the dataset
    df = pd.read_csv(filepath)
    
    # 2. Drop unique identifier that doesn't help predictions
    if 'CustomerID' in df.columns:
        df = df.drop(columns=['CustomerID'])
        
    # 3. Automatically turn text columns (like Contract, PaymentMethod) into numbers
    label_encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        
    # 4. Separate features (X) from our target answer (y is 'Churn')
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    # 5. Split data into 80% Training and 20% Testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. Scale numerical values so big numbers don't confuse the model
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Success! Data loaded and split perfectly.")
    print(f"Training shapes: {X_train_scaled.shape}, Testing shapes: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    # Test the pipeline points to your data folder
    load_and_preprocess_data("data/customer_churn.csv")