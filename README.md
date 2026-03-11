# Manual LSTM Implementation in Python

This repository contains a standalone Python script, `LSTM.py`, which demonstrates a manual implementation of a Long Short-Term Memory (LSTM) cell step-by-step.

## Overview

The script implements the core logic of an LSTM unit using NumPy. It manually calculates the forget gate, input gate, candidate cell state, new cell state, and output gate for a sequence of inputs.

### Key Features:
- **Manual Gate Calculations**: Step-by-step implementation of the LSTM mathematical formulas.
- **NumPy Based**: Uses NumPy for efficient numerical operations and activation functions (`sigmoid`, `tanh`).
- **Rounding**: Gates and states are rounded to 3 decimal places for clarity and easier tracking of the computation.
- **Trace Output**: Prints a formatted table showing the state of every gate and hidden state at each time step.

## LSTM Architecture

The implementation follows the standard LSTM equations:

1.  **Forget Gate ($f_t$):** $\sigma(W_f \cdot x_t + W_{hf} \cdot h_{t-1} + b_f)$
2.  **Input Gate ($i_t$):** $\sigma(W_i \cdot x_t + W_{hi} \cdot h_{t-1} + b_i)$
3.  **Candidate Cell State ($\tilde{C}_t$):** $\tanh(W_c \cdot x_t + W_{hc} \cdot h_{t-1} + b_c)$
4.  **Cell State ($C_t$):** $f_t \cdot C_{t-1} + i_t \cdot \tilde{C}_t$
5.  **Output Gate ($o_t$):** $\sigma(W_o \cdot x_t + W_{ho} \cdot h_{t-1} + b_o)$
6.  **Hidden State ($h_t$):** $o_t \cdot \tanh(C_t)$

## Usage

### Prerequisites
- Python 3.x
- NumPy

### Running the Script
1.  Ensure you have NumPy installed:
    ```bash
    pip install numpy
    ```
2.  Run the script:
    ```bash
    python LSTM.py
    ```

### Example Input
The script uses a simple input list `X = [1, 2, 3, 4]` and outputs the gate values and final prediction $\hat{y}$ based on the hidden state at the last time step.

## File Structure
- `LSTM.py`: Main script containing the LSTM logic and execution.
- `README.md`: Project documentation.
