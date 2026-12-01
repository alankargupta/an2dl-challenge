import math

from utils.metrics import weighted_f1, report


def test_metrics():

    y_true = (
        [1] * 1 +
        [2] * 11 +
        [3] * 4 +
        [4] * 1 +
        [5] * 4 +
        [6] * 3 +
        [7] * 4 +
        [8] * 3 +
        [9] * 1
    )

    y_pred = [7] * 32

    score = weighted_f1(y_true, y_pred)

    expected = 1 / 36

    assert math.isclose(score, expected, abs_tol=1e-8)

    print(f"Expected F1: {expected:.6f}")
    print(f"Computed F1: {score:.6f}")

    report(y_true, y_pred)

    print("Metrics test passed!")


if __name__ == "__main__":
    test_metrics()