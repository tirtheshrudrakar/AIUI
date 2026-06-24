"""
Example: train a simple classifier and generate an app from it.

Run this first to create a sample model, then run model2ui on it:

    python examples/sample_classifier.py
    model2ui generate --model examples/sample_classifier.pkl --output examples/generated-app --name "Breast Cancer Detector"
"""

from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
import joblib

data = load_breast_cancer()
# Use only 4 features so the generated form has a manageable number of inputs
X, y = data.data[:, :4], data.target

model = SVC()
model.fit(X, y)

joblib.dump(model, "examples/sample_classifier.pkl")
print("Saved examples/sample_classifier.pkl")
