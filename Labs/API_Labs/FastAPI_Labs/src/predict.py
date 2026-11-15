from functools import lru_cache
import joblib

MODEL_PATH = "../model/wine_model.pkl"

@lru_cache(maxsize=1)
def load_model():
    """
    Load the saved model bundle (model + metadata) from disk.
    Cached so the file is read once, not on every request.
    Returns:
        dict: Keys "model", "feature_names", "target_names", "test_accuracy".
    """
    return joblib.load(MODEL_PATH)

def predict_data(X):
    """
    Predict the class labels for the input data.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        y_pred (numpy.ndarray): Predicted class labels.
    """
    model = load_model()["model"]
    y_pred = model.predict(X)
    return y_pred
