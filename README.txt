RNN, LSTM and GRU Python Examples
==================================

Purpose:
This project is created for classroom/corporate training explanation of:
1. RNN - Recurrent Neural Network
2. LSTM - Long Short-Term Memory
3. GRU - Gated Recurrent Unit

What this project does:
- Creates simple sequence data like [1,2,3] -> 4
- Trains RNN, LSTM and GRU models
- Predicts the next number in a sequence
- Prints the prediction result
- Saves loss graphs as PNG images

How to run:

Step 1: Create virtual environment
----------------------------------
python -m venv venv

Step 2: Activate virtual environment
------------------------------------
Windows:
venv\Scripts\activate

Mac/Linux:
source venv/bin/activate

Step 3: Install packages
------------------------
pip install -r requirements.txt

Step 4: Run examples
--------------------
python rnn_example.py
python lstm_example.py
python gru_example.py
python compare_all_models.py

Files:
------
rnn_example.py          - Simple RNN example
lstm_example.py         - LSTM example
 gru_example.py         - GRU example
compare_all_models.py   - Compares RNN, LSTM and GRU
sequence_utils.py       - Common helper functions

Trainer Note:
-------------
Use RNN first to explain short memory.
Then use LSTM to explain long memory.
Then use GRU to explain simpler/faster gated memory.
