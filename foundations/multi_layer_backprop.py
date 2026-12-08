import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self, 
                              x: List[float], 
                              W1: List[List[float]], b1: List[float], 
                              W2: List[List[float]], b2: List[float], 
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        x = np.array(x, dtype=float)
        W1 = np.array(W1, dtype=float)
        b1 = np.array(b1, dtype=float)
        W2 = np.array(W2, dtype=float)
        b2 = np.array(b2, dtype=float)
        y_true = np.array(y_true, dtype=float)

        N = len(y_true)
        z1 = np.dot(W1, x) + b1
        a1 = np.maximum(0, z1)
        z2 = np.dot(W2, a1) + b2
        loss = np.mean((z2 - y_true) ** 2)
        dL_z2 = (2 / N) * (z2 - y_true)
        dL_W2 = np.outer(dL_z2, a1)
        dL_b2 = dL_z2
        dL_a1 = np.dot(W2.T, dL_z2)
        dL_z1 = dL_a1 * (z1 > 0)
        dL_W1 = np.outer(dL_z1, x)
        dL_b1 = dL_z1
        return {
            'loss': float(np.round(loss, 4)),
            'dW1': np.round(dL_W1, 4).tolist(),
            'db1': np.round(dL_b1, 4).tolist(),
            'dW2': np.round(dL_W2, 4).tolist(),
            'db2': np.round(dL_b2, 4).tolist(),
        }