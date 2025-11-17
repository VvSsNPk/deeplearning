from copy import deepcopy
import numpy as np
class NeuralNetwork:
    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.loss = list()
        self.layers = list()
        self.data_layer = None
        self.loss_layer = None
        self._last_label = None

    def forward(self):
        input_tensor, label_tensor = self.data_layer.next()
        self._last_label = label_tensor
        for i in self.layers:
            input_tensor = i.forward(input_tensor)
        input_tensor = self.loss_layer.forward(input_tensor, label_tensor)
        return input_tensor

    def backward(self):
        label_tensor = self.loss_layer.backward(self._last_label)
        for i in range(len(self.layers)-1, 0, -1):
            layer = self.layers[i]
            label_tensor = layer.backward(label_tensor)

    def append_layer(self, layer):
        if layer.trainable:
            optimizer = deepcopy(self.optimizer)
            layer.optimizer = optimizer
        self.layers.append(layer)

    def train(self, iterations):
        for i in range(iterations):
            loss = self.forward()
            self.backward()
            self.loss.append(loss)

    def test(self, input_tensor):
        input_tensor = input_tensor
        for i in self.layers:
            input_tensor = i.forward(input_tensor)
        return input_tensor
