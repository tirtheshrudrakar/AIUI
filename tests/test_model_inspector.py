"""
Basic tests for the model inspector.
Run with: pytest tests/
"""

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC

from model2ui.introspection.model_inspector import inspect_model


def test_inspect_classifier(tmp_path):
    """A trained classifier should be correctly detected as a classifier
    with the right number of features and class labels."""
    data = load_breast_cancer()
    X, y = data.data[:, :4], data.target

    model = SVC()
    model.fit(X, y)

    model_path = tmp_path / "model.pkl"
    joblib.dump(model, model_path)

    info = inspect_model(str(model_path))

    assert info.model_type == "classifier"
    assert info.num_features == 4
    assert len(info.feature_names) == 4
    assert set(info.class_names) == {"0", "1"}


def test_missing_model_file_raises():
    """Inspecting a path that doesn't exist should raise a clear error,
    not a confusing crash."""
    try:
        inspect_model("nonexistent_model.pkl")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass
