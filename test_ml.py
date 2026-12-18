import pytest
# TODO: add necessary import
from sklearn.ensemble import RandomForestClassifier
from ml.model import train_model, compute_model_metrics
# TODO: implement the first test. Change the function name and input as needed
def test_train_model():
    """
    # Verify that train_model returns a fitted model.
    """
    X = [[0, 1], [1, 0], [0, 0], [1, 1]]
    y = [0, 1, 0, 1]

    model = train_model(X, y)

    assert model is not None


# TODO: implement the second test. Change the function name and input as needed
def test_model_type():
    """
    # Verify the correct model is being used.
    """
    X = [[0, 1], [1, 0], [0, 0], [1, 1]]
    y = [0, 1, 0, 1]

    model = train_model(X, y)

    assert isinstance(model, RandomForestClassifier)

# TODO: implement the third test. Change the function name and input as needed
def test_compute_model():
    """
    # Verify perfect predictions produce perfect metrics.
    """
    y = [1, 0, 1, 0]
    preds = [1, 0, 1, 0]

    precision, recall, fbeta = compute_model_metrics(
        y,
        preds
    )

    assert precision == 1.0
    assert recall == 1.0
    assert fbeta == 1.0