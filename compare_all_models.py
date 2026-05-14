"""
Compare RNN, LSTM and GRU
-------------------------
This file trains all three models and compares their predictions.
Useful for classroom demonstration.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense
from sequence_utils import create_sequence_data, predict_next_number


def build_model(model_type):
    """Creates RNN, LSTM or GRU model based on model_type."""
    model = Sequential()

    if model_type == "RNN":
        model.add(SimpleRNN(50, activation="relu", input_shape=(3, 1)))
    elif model_type == "LSTM":
        model.add(LSTM(50, activation="relu", input_shape=(3, 1)))
    elif model_type == "GRU":
        model.add(GRU(50, activation="relu", input_shape=(3, 1)))
    else:
        raise ValueError("Invalid model type")

    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")
    return model


X, y = create_sequence_data(sequence_length=3, max_number=100)
input_sequence = [20, 21, 22]
expected_output = 23

print("Model Comparison")
print("Input sequence:", input_sequence)
print("Expected output:", expected_output)
print("-" * 40)

for model_type in ["RNN", "LSTM", "GRU"]:
    model = build_model(model_type)
    model.fit(X, y, epochs=200, verbose=0)
    prediction = predict_next_number(model, input_sequence)
    print(f"{model_type} predicted: {round(prediction, 2)}")

print("-" * 40)
print("Trainer Explanation:")
print("RNN is basic sequence memory.")
print("LSTM has stronger long-term memory using gates.")
print("GRU is simpler and often faster than LSTM.")
