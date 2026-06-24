"""
Model Inspector
----------------
This module looks at a trained scikit-learn model file and figures out:
- How many input features it expects
- What names to give those input fields (if known, otherwise generic names)
- What kind of output the model produces (a class label, or a number)

This information is what lets the code generator later pick the right
template (classifier vs regression) and fill in the right field names.
"""

from dataclasses import dataclass, field
from pathlib import Path
import joblib


@dataclass
class ModelInfo:
    """Holds everything we learned about a model after inspecting it."""
    model_type: str              # "classifier" or "regressor"
    num_features: int            # how many inputs the model expects
    feature_names: list[str] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)  # only for classifiers


def load_model(model_path: str):
    """Load a trained model saved with joblib or pickle."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"No model file found at {model_path}")
    return joblib.load(path)


def inspect_model(model_path: str) -> ModelInfo:
    """
    Inspect a trained scikit-learn model and return everything the
    code generator needs to build a matching UI.
    """
    model = load_model(model_path)

    # Figure out how many input features the model expects.
    # scikit-learn models store this after training as n_features_in_.
    num_features = getattr(model, "n_features_in_", None)
    if num_features is None:
        raise ValueError(
            "Could not determine number of input features. "
            "Make sure the model has been trained (fit) before saving it."
        )

    # Figure out feature names, if the model was trained with named
    # columns (e.g. a pandas DataFrame). Otherwise fall back to
    # generic names like feature_1, feature_2, ...
    feature_names = list(getattr(model, "feature_names_in_", []))
    if not feature_names:
        feature_names = [f"feature_{i+1}" for i in range(num_features)]

    # Decide if this is a classifier or a regressor.
    # Classifiers expose a `classes_` attribute after training; regressors don't.
    class_names = list(getattr(model, "classes_", []))
    model_type = "classifier" if class_names else "regressor"

    return ModelInfo(
        model_type=model_type,
        num_features=num_features,
        feature_names=feature_names,
        class_names=[str(c) for c in class_names],
    )


if __name__ == "__main__":
    # Quick manual test -- run this file directly with a real model path
    # to see what gets detected.
    import sys
    if len(sys.argv) > 1:
        info = inspect_model(sys.argv[1])
        print(info)
