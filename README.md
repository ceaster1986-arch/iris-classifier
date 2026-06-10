# Iris Classifier (Decision Tree)

## Overview

End-to-end ML example from Digital Marketing Mastery Module → builds a decision-tree classifier on the classic Iris dataset using scikit-learn.

## Quick start

```bash
git clone https://github.com/ceaster1986-arch/iris-classifier.git
cd iris-classifier
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

## Project Structure

```
iris-classifier
├── LICENSE.rtf
├── notebooks
│   └── iris_model.ipynb
├── outputs
│   └── confusion_matrix.png
│   └── iris_model.joblib
├── requirements.txt
├── README.md
├── src
│   └── train.py
└── tests
    ├── __init__.py
    └── test_accuracy.py
```

## Tests

To test that the model achieves an acceptable accuracy score

```bash
pytest
```