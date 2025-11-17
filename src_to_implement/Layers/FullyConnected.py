import numpy as np
import Optimization
from Optimization import Optimizers

from Layers.Base import BaseLayer


class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self._optimizer = None
        self.input_size = input_size
        self.output_size = output_size
        self._inputs = None
        self._gradient_weights = None
        self.trainable = True
        self.weights = np.random.uniform(size=(output_size, input_size + 1)).T

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer

    @optimizer.deleter
    def optimizer(self):
        del self._optimizer

    @property
    def gradient_weights(self):
        return self._gradient_weights

    def forward(self, input_tensor):
        """
        Ŷ = W X
        W => Weights
        X => Input tensor
        """
        # we need to add 1 to the input tensor
        ones = np.ones(input_tensor.shape[0])
        tens = np.column_stack((input_tensor, ones))
        self._inputs = tens
        return tens @ self.weights

    def backward(self, error_tensor):
        """
        This is the weight update for gradiant discent
        ∂L/∂W = Êₙ Xᵀ Here Êₙ => Error tensor which is equivalent to || Y - Ŷ ||

        ∂L/∂X = Êₙ Wᵀ is the backward pass

        Why do we update our weights in the backward pass ?
        Because we have error tensor in the backward pass
        """

        # update gradient here with the error tensor and send the backward pass

        self._gradient_weights = self._inputs.T @ error_tensor
        if self.optimizer:
            # print("gradient and shape are ", gradient_tensor, gradient_tensor.shape)
            self.weights = self.optimizer.calculate_update(
                self.weights, self._gradient_weights
            )
        ans = error_tensor @ self.weights.T
        return ans[:, :-1]
