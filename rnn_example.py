"""
Simple RNN Example
------------------
RNN is used for sequence data.
It passes memory from one time step to the next time step.

Limitation:
Normal RNN struggles with long-term memory.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from sequence_utils import create_sequence_data, show_sample_data, predict_next_number, save_loss_graph


# Step 1: Create training data
X, y = create_sequence_data(sequence_length=3, max_number=100)
show_sample_data(X, y)

# Step 2: Create Simple RNN model
model = Sequential()

# 50 means 50 memory units inside RNN layer
# input_shape=(3,1) means 3 time steps and 1 feature per time step
model.add(SimpleRNN(50, activation="relu", input_shape=(3, 1)))

# Dense(1) means output will be one number
model.add(Dense(1))

# Step 3: Compile model
model.compile(optimizer="adam", loss="mse")

# Step 4: Train model
history = model.fit(X, y, epochs=200, verbose=0)

# Step 5: Predict next number
input_sequence = [10, 11, 12]
prediction = predict_next_number(model, input_sequence)

print("\nRNN Prediction")
print("Input sequence:", input_sequence)
print("Expected next number: 13")
print("Predicted next number:", round(prediction, 2))

# Step 6: Save loss graph
save_loss_graph(history, "rnn_loss.png")
print("Loss graph saved as rnn_loss.png")
