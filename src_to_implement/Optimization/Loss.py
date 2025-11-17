import numpy as np


class CrossEntropyLoss:
    def __init__(self):
        self._out = None

    def forward(self, prediction, label_tensor):
        self._out = prediction + np.finfo(np.float64).eps
        loss = -np.sum(label_tensor *
                       np.log(prediction + np.finfo(np.float64).eps))
        return loss
    
    def backward(self, label_tensor):
        return -(label_tensor/self._out)
