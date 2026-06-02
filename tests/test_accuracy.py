from src.train import model, X_test, y_test

def test_accuracy():
    from sklearn.metrics import accuracy_score
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    assert accuracy > 0.9, f"Expected accuracy > 0.9, got {accuracy}"