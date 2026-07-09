# src/sales_training.py
import pickle
from sklearn.ensemble import RandomForestRegressor  # Upgraded to Random Forest!
from sklearn.metrics import mean_absolute_error, r2_score
from sales_preprocessing import load_and_preprocess_sales

def train_sales_forecasting_model():
    print("--- Starting UPGRADED Supermarket Sales Training Pipeline ---")
    
    # 1. Load our freshly preprocessed sales data splits
    X_train, X_test, y_train, y_test = load_and_preprocess_sales("data/supermarket_sales.csv")
    
    # 2. Initialize a powerful Random Forest Regressor
    print("Training the Random Forest model (this might take a few seconds)...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    # 3. Fit the model onto our training set
    model.fit(X_train, y_train)
    
    # 4. Make predictions on the test set
    y_pred = model.predict(X_test)
    
    # 5. Evaluate performance metrics
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n================ UPGRADED MODEL PERFORMANCE ================")
    print(f"Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"R-squared (R2) Score: {r2:.4f}")
    print("=============================================================\n")
    
    # 6. Save the trained model file out to your project folder
    model_save_path = "sales_model.pkl"
    with open(model_save_path, 'wb') as file:
        pickle.dump(model, file)
    print(f"Success! Highly accurate sales model saved as '{model_save_path}'")

if __name__ == "__main__":
    train_sales_forecasting_model()