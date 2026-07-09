# src/model_training.py
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from data_preprocessing import load_and_preprocess_data

def train_customer_churn_model():
    print("--- Starting Model Training Pipeline ---")
    
    # 1. Load the processed data split from our first script
    X_train, X_test, y_train, y_test = load_and_preprocess_data("data/customer_churn.csv")
    
    # 2. Initialize a standard Logistic Regression classification model
    print("Training the Machine Learning model...")
    model = LogisticRegression(random_state=42)
    
    # 3. Train the model using the training set
    model.fit(X_train, y_train)
    
    # 4. Make predictions on the test set to see how smart it is
    y_pred = model.predict(X_test)
    
    # 5. Calculate and print performance metrics
    accuracy = accuracy_score(y_test, y_pred)
    print("\n================ MODEL PERFORMANCE ================")
    print(f"Accuracy Score: {accuracy * 100:.2f}%")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))
    print("===================================================\n")
    
    # 6. Save the trained model file out to your project folder
    model_save_path = "model.pkl"
    with open(model_save_path, 'wb') as file:
        pickle.dump(model, file)
    print(f"Success! Smart model saved perfectly as '{model_save_path}'")

if __name__ == "__main__":
    train_customer_churn_model()