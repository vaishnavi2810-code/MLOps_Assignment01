import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from data import load_data, split_data

MODEL_PATH = "../model/wine_model.pkl"

def fit_model(X_train, y_train, X_test, y_test, feature_names, target_names):
    """
    Train a Random Forest Classifier and save it, along with metadata, to a file.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
        X_test (numpy.ndarray): Testing features, used to report accuracy.
        y_test (numpy.ndarray): Testing target values.
        feature_names (list): Names of the input features.
        target_names (list): Names of the output classes.
    """
    rf_classifier = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=12)
    rf_classifier.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, rf_classifier.predict(X_test))
    print(f"Test accuracy: {accuracy:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    # Save the model together with the info the API's /model-info endpoint reports
    joblib.dump({
        "model": rf_classifier,
        "feature_names": feature_names,
        "target_names": target_names,
        "test_accuracy": accuracy,
    }, MODEL_PATH)

if __name__ == "__main__":
    X, y, feature_names, target_names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    fit_model(X_train, y_train, X_test, y_test, feature_names, target_names)
