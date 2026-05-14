"""
Common helper functions for RNN, LSTM and GRU examples.

We are using a very simple sequence pattern:
[1, 2, 3] -> 4
[2, 3, 4] -> 5
[3, 4, 5] -> 6

The model learns the pattern and predicts the next number.
"""

import numpy as np
import matplotlib.pyplot as plt


def create_sequence_data(sequence_length=3, max_number=100):
    """
    Creates sequence data for training.

    Example:
    X = [[1,2,3], [2,3,4], [3,4,5]]
    y = [4, 5, 6]

    Neural networks expect input in this shape:
    samples, time_steps, features

    Example shape:
    (97, 3, 1)
    """
    X = []
    y = []

    for i in range(1, max_number - sequence_length):
        X.append([i, i + 1, i + 2])
        y.append(i + sequence_length)

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)

    # Reshape from (samples, time_steps) to (samples, time_steps, features)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    return X, y


def show_sample_data(X, y, count=5):
    """Prints sample training records."""
    print("Sample Training Data:")
    for i in range(count):
        print(f"Input: {X[i].flatten()}  Output: {y[i]}")


def predict_next_number(model, input_sequence):
    """
    Predicts the next number for a given sequence.

    Example:
    input_sequence = [10, 11, 12]
    expected output around 13
    """
    test_input = np.array(input_sequence, dtype=float).reshape((1, len(input_sequence), 1))
    prediction = model.predict(test_input, verbose=0)
    return prediction[0][0]


def save_loss_graph(history, filename):
    """Saves training loss graph as an image."""
    plt.figure()
    plt.plot(history.history["loss"])
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(filename)
    plt.close()
