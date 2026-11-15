from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

def load_data():
    """
    Load the Wine dataset and return the features, target values and their names.
    Returns:
        X (numpy.ndarray): The 13 chemical measurements for each wine sample.
        y (numpy.ndarray): The cultivar (class 0, 1 or 2) of each sample.
        feature_names (list): Names of the 13 features, in column order.
        target_names (list): Names of the 3 classes.
    """
    wine = load_wine()
    return wine.data, wine.target, list(wine.feature_names), list(wine.target_names)

def split_data(X, y):
    """
    Split the data into training and testing sets.
    Args:
        X (numpy.ndarray): The features of the dataset.
        y (numpy.ndarray): The target values of the dataset.
    Returns:
        X_train, X_test, y_train, y_test (tuple): The split dataset.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=12, stratify=y)
    return X_train, X_test, y_train, y_test
