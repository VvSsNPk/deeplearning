from Layers.Base import BaseLayer
import numpy as np


class SoftMax(BaseLayer):
    def __init__(self):
        super().__init__()
        self._inputs = None
        self.out = None

    def forward(self, input_tensor):
        self._inputs = input_tensor
        y = np.max(input_tensor, axis=1,keepdims=True)
        ans = input_tensor - y
        first = np.exp(ans)
        x = np.sum(first, axis=1,keepdims=True)
        self.out = first / x
        return self.out

    def backward(self, error_tensor):
        n = error_tensor * self.out
        s = np.sum(n, axis=1,keepdims=True)
        return self.out * (error_tensor - s)
