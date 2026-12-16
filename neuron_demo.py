"""A new companion example. Uses only Python's standard library."""
from math import exp


def sigmoid(x):
    return 1 / (1 + exp(-x))


def fit(samples, steps=1000, rate=0.2):
    weight = bias = 0.0
    for _ in range(steps):
        errors = [(x, sigmoid(weight * x + bias) - y) for x, y in samples]
        weight -= rate * sum(x * error for x, error in errors) / len(samples)
        bias -= rate * sum(error for _, error in errors) / len(samples)
    return weight, bias


if __name__ == "__main__":
    weight, bias = fit([(-2, 0), (-1, 0), (1, 1), (2, 1)])
    for x in (-0.5, 0.5):
        probability = sigmoid(weight * x + bias)
        print(f"x = {x:+.1f}, P(class 1) = {probability:.4f}")
        if (probability >= 0.5) != (x > 0):
            raise ValueError("Unexpected side of decision boundary")
