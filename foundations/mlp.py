import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        output = x
        for i in range(len(weights)-1):
            output = self.relu(weights[i].T @ output + biases[i])

        return np.round((weights[-1].T @ output + biases[-1]),5)

    def relu(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(0,x)
