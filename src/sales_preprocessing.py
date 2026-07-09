# src/sales_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess_sales(filepath):
    print(f"Reading sales data from: {filepath}...")
    # 1. Load the dataset
    df = pd.read_csv(filepath)
    
    # 2. Clean up structural identifiers we don't need for math formulas
    if 'Invoice_ID' in df.columns:
        df = df.drop(columns=['Invoice_ID'])
        
    # 3. Handle dates and times cleanly by extracting numerical features
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df = df.drop(columns=['Date', 'Time'])
    
    # 4. Turn text features (Branch, City, Product_Line) into numbers
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        
    # 5. Target is 'Total' (the final sales transaction amount)
    X = df.drop(columns=['Total'])
    y = df['Total']
    
    # 6. Split into 80% Training and 20% Testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 7. Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Success! Sales data processed and split perfectly.")
    print(f"Sales Training shapes: {X_train_scaled.shape}, Testing shapes: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    # Test the sales pipeline points to your data folder
    load_and_preprocess_sales("data/supermarket_sales.csv")