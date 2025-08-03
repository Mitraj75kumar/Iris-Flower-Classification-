# Import necessary libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load the dataset from the specified path
file_path = r'C:\Users\mitra\Downloads\Iris_CSV\Iris.csv'  # Using raw string for Windows path
try:
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Check for missing values
    print("\nMissing values in each column:")
    print(df.isnull().sum())
    
except FileNotFoundError:
    print(f"Error: File not found at {file_path}")
    print("Please verify the path or download the dataset from:")
    print("https://archive.ics.uci.edu/ml/datasets/Iris")
    exit()

# Prepare the data
X = df.iloc[:, 1:-1].values  # Features (all columns except Id and Species)
y = df.iloc[:, -1].values    # Target (Species)

# Convert species names to numerical labels
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize models
models = {
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel='linear', random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Train and evaluate each model
for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"{name} Model Evaluation")
    print(f"{'='*50}")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate the model
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    
    # Example prediction
    example = [[5.1, 3.5, 1.4, 0.2]]  # Example measurements
    example_scaled = scaler.transform(example)
    prediction = model.predict(example_scaled)
    print(f"\nExample prediction: {le.classes_[prediction][0]}")

# Select the best model
best_model = models["Random Forest"]

# Function to make predictions on new data
def predict_iris_species(sepal_length, sepal_width, petal_length, petal_width):
    """
    Predict iris species based on measurements.
    
    Parameters:
    sepal_length (float): Sepal length in cm
    sepal_width (float): Sepal width in cm
    petal_length (float): Petal length in cm
    petal_width (float): Petal width in cm
    
    Returns:
    str: Predicted species name
    float: Prediction probability
    """
    measurements = [[sepal_length, sepal_width, petal_length, petal_width]]
    scaled_measurements = scaler.transform(measurements)
    prediction = best_model.predict(scaled_measurements)
    probabilities = best_model.predict_proba(scaled_measurements)
    
    return le.classes_[prediction][0], np.max(probabilities)

# Example usage
print("\n" + "="*50)
print("Interactive Prediction")
print("="*50)
print("Enter measurements to predict iris species:")
try:
    sl = float(input("Sepal length (cm): "))
    sw = float(input("Sepal width (cm): "))
    pl = float(input("Petal length (cm): "))
    pw = float(input("Petal width (cm): "))
    
    species, confidence = predict_iris_species(sl, sw, pl, pw)
    print(f"\nPredicted species: {species} (Confidence: {confidence:.2%})")
    
    # Show feature importance if using Random Forest
    if isinstance(best_model, RandomForestClassifier):
        print("\nFeature Importances:")
        features = df.columns[1:-1]
        for feature, importance in zip(features, best_model.feature_importances_):
            print(f"{feature}: {importance:.2%}")
except ValueError:
    print("Please enter valid numerical measurements.")