import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os


def generate_sample_data():
    """Generate realistic sample hospital data for demonstration"""
    np.random.seed(42)
    n_samples = 2000

    data = {
        'age': np.random.randint(18, 95, n_samples),
        'length_of_stay': np.random.randint(1, 30, n_samples),
        'num_previous_admissions': np.random.randint(0, 10, n_samples),
        'comorbidity_score': np.random.randint(0, 8, n_samples),
        'emergency_admission': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
        'chronic_conditions': np.random.randint(0, 5, n_samples),
        'medication_count': np.random.randint(1, 15, n_samples),
        'lab_result_1': np.random.normal(0, 1, n_samples),
        'lab_result_2': np.random.normal(0, 1, n_samples)
    }

     # Create synthetic target variable with some logic
    risk_factors = (
        data['age'] * 0.01 +
        data['comorbidity_score'] * 0.3 +
        data['num_previous_admissions'] * 0.2 +
        data['emergency_admission'] * 0.4 +
        data['chronic_conditions'] * 0.25 +
        np.random.normal(0, 0.5, n_samples)
    )
    data['readmission_risk'] = (risk_factors > risk_factors.mean()).astype(int)

    return pd.DataFrame(data)

def train_logistic_model():
    """Train and save the logistic regression model"""
    print("Generating sample data...")
    df = generate_sample_data()

     # Features and target
    features = [
        'age', 'length_of_stay', 'num_previous_admissions',
        'comorbidity_score', 'emergency_admission', 'chronic_conditions',
        'medication_count', 'lab_result_1', 'lab_result_2'
     ]
    
    X = df[features]
    y = df['readmission_risk']

   # Split the data
    X_train,X_test,y_train,y_test = train_test_split(
        X,y, test_size=0.3, random_state=42, stratify=y
    ) 

     # Scale features
    # Many machine learning algorithms (like SVM, KNN, Logistic Regression, Neural Networks) are sensitive to feature magnitudes.
    # If one feature has values in the thousands and another in decimals, the model might be biased toward the larger-valued feature.
    # Scaling ensures all features contribute equally.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

        # Train logistic regression with increased max_iter and different solver
    model = LogisticRegression(
        random_state=42,
        max_iter=1000,
        solver='liblinear',  # More reliable for smaller datasets
        class_weight='balanced'  # Handle class imbalance
    )

    model.fit(X_train_scaled, y_train)

     # Evaluate model
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)

    print(f"Training Accuracy: {train_score:.4f}")
    print(f"Test Accuracy: {test_score:.4f}")

     # Save model and scaler
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, 'model/logistic_model.pkl')
    joblib.dump(scaler, 'model/scaler.pkl')

     # Print feature importance (coefficients)
    feature_importance = pd.DataFrame({
        'feature': features,
        'coefficient': model.coef_[0],
        'importance': np.abs(model.coef_[0])
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance (Coefficients):")
    print(feature_importance)

    # Model interpretation info
    print(f"\nModel Intercept: {model.intercept_[0]:.4f}")
    
    return model, scaler, feature_importance

if __name__ == "__main__":
    train_logistic_model()