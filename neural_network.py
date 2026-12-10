# -*- coding: utf-8 -*-
#
# MODIFIED VERSION (see CHANGES.md):
#   * hidden layers now use a non-linear activation (tanh by default)
#   * every layer has a bias vector
#   * get_deep_copy() is a real copy (needed for elitism)
#   * crossover() added (neuron-level uniform crossover)
#   * old save files (no biases, linear hidden layers) still load - see Entity.load_file

import numpy as np


# sigmoid function - returns number between 0 and 1 (clipped to avoid overflow warnings)
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def relu(x):
    return np.maximum(0, x)


def linear(x):
    return x


# activation functions available for HIDDEN layers.
# "linear" is the behaviour of the original project (kept so old saves still drive the same way).
ACTIVATIONS = {
    "tanh": np.tanh,
    "relu": relu,
    "linear": linear,
}
DEFAULT_ACTIVATION = "tanh"


class NeuralNetwork:
    """
    Feed-forward neural network with multiple layers.

        hidden layers:  a = activation(a_prev @ W + b)
        output layer:   y = sigmoid(a_last  @ W + b)      -> every output is in (0, 1)
    """

    def __init__(self, shape, activation=DEFAULT_ACTIVATION):
        if activation not in ACTIVATIONS:
            raise ValueError("Unknown activation '%s' (choose from %s)" % (activation, list(ACTIVATIONS)))
        ### SHAPE ###
        self.size = len(shape)  # number of layers
        self.shape = list(shape)  # shape of nn
        self.activation = activation  # name of hidden layer activation
        self.weights = []  # weight matrices, weights[i] has shape (shape[i], shape[i+1])
        self.biases = []   # bias vectors,    biases[i]  has shape (shape[i+1],)

        ### ZEROS ###
        for i in range(1, self.size):
            self.weights.append(np.zeros((self.shape[i - 1], self.shape[i])))
            self.biases.append(np.zeros(self.shape[i]))

    # set random weights (biases start at zero)
    def set_random_weights(self):
        for i in range(1, self.size):
            self.weights[i - 1] = np.random.rand(self.shape[i - 1], self.shape[i]) - .5
            self.biases[i - 1] = np.zeros(self.shape[i])

    # set weights (and biases, if the save file has them)
    def set_weights(self, weights, biases=None):
        for count, layer in enumerate(weights):
            self.weights[count] = np.array(layer, dtype=float)
        if biases is not None:
            for count, layer in enumerate(biases):
                self.biases[count] = np.array(layer, dtype=float)

    # output
    def forward(self, inp):
        act = ACTIVATIONS[self.activation]
        layer = np.asarray(inp, dtype=float)
        last = self.size - 2  # index of the output layer's weights
        for i in range(self.size - 1):
            layer = np.dot(layer, self.weights[i]) + self.biases[i]
            layer = sigmoid(layer) if i == last else act(layer)
        return layer

    # returns an independent copy of itself
    def get_deep_copy(self):
        n = NeuralNetwork(self.shape, self.activation)
        for i in range(self.size - 1):
            n.weights[i] = self.weights[i].copy()
            n.biases[i] = self.biases[i].copy()
        return n

    # returns slightly mutated version of itself (weights AND biases).
    # Biases are mutated with a smaller step (mutation * bias_scale): a bias shifts the output
    # of a whole neuron, so big random bias changes (e.g. a constant steering offset) are much
    # more destructive than the same change to a single weight.
    def reproduce(self, mutation, bias_scale=1.0):
        n = NeuralNetwork(self.shape, self.activation)
        for i in range(1, self.size):
            n.weights[i - 1] = self.weights[i - 1] + ((np.random.rand(self.shape[i - 1], self.shape[i]) - .5) * mutation)
            n.biases[i - 1] = self.biases[i - 1] + ((np.random.rand(self.shape[i]) - .5) * mutation * bias_scale)
        return n

    # crossover of two parents -> one child.
    # Every neuron (a column of the weight matrix + its bias) is taken as a whole from
    # either parent A or parent B. Keeping a neuron's incoming weights together keeps
    # the "feature" that neuron has learned, which works better than mixing single weights.
    @staticmethod
    def crossover(parent_a, parent_b):
        if parent_a.shape != parent_b.shape:
            raise ValueError("Cannot cross networks with different shapes")
        child = NeuralNetwork(parent_a.shape, parent_a.activation)
        for i in range(parent_a.size - 1):
            from_a = np.random.rand(parent_a.shape[i + 1]) < .5  # one coin flip per neuron
            child.weights[i] = np.where(from_a[np.newaxis, :], parent_a.weights[i], parent_b.weights[i])
            child.biases[i] = np.where(from_a, parent_a.biases[i], parent_b.biases[i])
        return child
