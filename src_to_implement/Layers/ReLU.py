from Layers.Base import BaseLayer
import numpy as np


class ReLU(BaseLayer):
    def __init__(self) -> None:
        super().__init__()
        self._inputs = None

    def forward(self, input_tensor):
        self._inputs = input_tensor
        return np.maximum(input_tensor, 0)

    def backward(self, error_tensor):
        return error_tensor * (self._inputs > 0)
