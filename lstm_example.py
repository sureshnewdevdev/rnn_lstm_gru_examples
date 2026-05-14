"""
LSTM Example
------------
LSTM means Long Short-Term Memory.
It is an improved RNN that can remember important information for longer sequences.

LSTM uses:
1. Forget Gate - decides what to forget
2. Input Gate  - decides what to store
3. Output Gate - decides what to output
4. Cell State  - long memory path
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sequence_utils import create_sequence_data, show_sample_data, predict_next_number, save_loss_graph


# Step 1: Create training data
X, y = create_sequence_data(sequence_length=3, max_number=100)
show_sample_data(X, y)

# Step 2: Create LSTM model
model = Sequential()

# 50 means 50 LSTM memory units
model.add(LSTM(50, activation="relu", input_shape=(3, 1)))

# Output layer
model.add(Dense(1))

# Step 3: Compile model
model.compile(optimizer="adam", loss="mse")

# Step 4: Train model
history = model.fit(X, y, epochs=200, verbose=0)

# Step 5: Predict next number
input_sequence = [10, 11, 12]
prediction = predict_next_number(model, input_sequence)

print("\nLSTM Prediction")
print("Input sequence:", input_sequence)
print("Expected next number: 13")
print("Predicted next number:", round(prediction, 2))

# Step 6: Save loss graph
save_loss_graph(history, "lstm_loss.png")
print("Loss graph saved as lstm_loss.png")
