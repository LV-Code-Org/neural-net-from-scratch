from linalg import Matrix, Vector
from typing import List, Tuple
from tqdm import tqdm
import math
import random


class NeuralNetwork:
    """a feedforward neural network with hidden layers"""

    def __init__(self, input_size: int, cost_function: str = "mse"):
        self.layers = [
            Layer(input_size, 2, activation="relu"),
            Layer(2, 1, activation="sigmoid")
        ]
        cost_options = {
            "mse": (self.mse_cost, self.mse_derivative),
            "bce": (self.bce_cost, self.bce_derivative)
        }
        self.cost, self.cost_derivative = cost_options.get(
            cost_function, cost_options["mse"])

    def forward(self, x: Vector) -> Vector:
        """performs a forward pass through the network"""
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, y: Vector) -> None:
        """performs a backward pass through the network and stores the gradients in each Layer object"""

        # 1. compute the cost for the last layer, δ^L = ∇aC ⊙ σ'(z^L)
        last_layer = self.layers[-1]
        last_layer.delta = self.cost_derivative(last_layer.output, y).hadamard(
            last_layer.activation_derivative(last_layer.z))

        # 2. compute all other δ^l = ((W^(l+1))^T δ^(l+1)) ⊙ σ'(z^l)
        for l in range(len(self.layers) - 2, -1, -1):
            layer = self.layers[l]
            next_layer = self.layers[l + 1]
            delta_value = (next_layer.weights.transpose() * next_layer.delta).hadamard(
                layer.activation_derivative(layer.z))  # δ^l

            # set the δ^l, accomdodating for type checking in Layer class
            layer.delta = delta_value

        # 3. find dC/dW^l = δ^l (a^(l-1))^T and dC/db^l = δ^l
        for l in range(len(self.layers)):
            layer = self.layers[l]
            previous_activation = layer.input
            layer.dC_db = layer.delta
            layer.dC_dW = layer.delta.outer_product(previous_activation)

    def update_weights_and_biases(self, learning_rate: float) -> None:
        """updates the weights and biases of the network using gradient descent"""
        # 4. update weights and biases (gradient descent)
        for layer in self.layers:
            layer.weights = layer.weights - learning_rate * layer.dC_dW
            layer.biases = layer.biases - learning_rate * layer.dC_db

    def mse_cost(self, y: Vector) -> float:
        """computes the cost of the network's output with mean squared error"""
        m = y.length
        last_layer = self.layers[-1]
        return (1 / (2 * m)) * sum((last_layer.output[i] - y[i]) ** 2 for i in range(m))

    def mse_derivative(self, output: Vector, y: Vector) -> Vector:
        """computes the derivative of the MSE function with respect to the output, dC/da"""
        return output - y

    def bce_cost(self, y: Vector) -> float:
        """computes the cost of the network's output with binary cross entropy"""
        output = self.layers[-1].output
        return -sum(
            y[i] * math.log(output[i]) +
            (1 - y[i]) * math.log(1 - output[i])
            for i in range(y.length)
        ) / y.length

    def bce_derivative(self, output: Vector, y: Vector) -> Vector:
        """computes the derivative of the BCE function with respect to the output, dC/da"""
        return Vector([
            -(y[i] / output[i]) + ((1 - y[i]) / (1 - output[i]))
            for i in range(y.length)
        ])

    def predict(self, x: Vector) -> Vector:
        return self.forward(x)

    def train(
        self,
        training_data: List[Tuple[Vector, Vector]],
        epochs: int,
        learning_rate: float
    ) -> None:
        """trains the neural network using gradient descent"""
        for epoch in tqdm(range(epochs), desc="training..."):
            total_cost = 0.0

            for x, y in training_data:
                self.forward(x)  # forward pass
                total_cost += self.cost(y)  # track loss
                self.backward(y)  # backward pass
                self.update_weights_and_biases(
                    learning_rate)  # gradient descent

            if epoch % 100 == 0:
                average_cost = total_cost / len(training_data)
                tqdm.write(
                    f"Epoch {epoch + 1}/{epochs}: cost = {average_cost:.5f}")


class Layer:
    """a layer of neurons in a neural network"""

    def __init__(self, input_size: int, output_size: int, activation: str = "sigmoid"):
        self.weights = Matrix([
            [random.uniform(-1, 1) for _ in range(input_size)]
            for _ in range(output_size)
        ])
        self.biases = Vector.zeros(output_size)
        self.delta = Vector.zeros(output_size)  # δ^l
        self.dC_db = Vector.zeros(output_size)  # dC/db^l
        self.dC_dW = Matrix.zeros(output_size, input_size)  # dC/dW^l

        activation_options = {
            "sigmoid": (self.sigmoid, self.sigmoid_derivative),
            "relu": (self.relu, self.relu_derivative),
            "linear": (lambda z: z, lambda z: Vector([1 for _ in range(z.length)]))
        }
        self.activation, self.activation_derivative = activation_options.get(
            activation, activation_options["sigmoid"])

    def forward(self, x: Vector) -> Vector:
        """performs a forward pass through the layer"""
        self.input = x  # a^(l-1)
        self.z = self.linear(x)  # z^l
        self.output = self.activation(self.z)  # a^l
        return self.output

    def linear(self, x: Vector) -> Vector:
        """computes the linear transformation of the input"""
        return self.weights * x + self.biases

    # Sigmoid

    def sigmoid(self, z: Vector) -> Vector:
        return Vector([
            1 / (1 + math.exp(-z[i]))
            for i in range(z.length)
        ])

    def sigmoid_derivative(self, z: Vector) -> Vector:
        """computes the derivative of the sigmoid activation function"""
        sig = self.sigmoid(z)
        return Vector([
            sig[i] * (1 - sig[i])
            for i in range(z.length)
        ])

    # ReLU

    def relu(self, z: Vector) -> Vector:
        """computes the ReLU activation function"""
        return Vector([
            max(0, z[i])
            for i in range(z.length)
        ])

    def relu_derivative(self, z: Vector) -> Vector:
        """computes the derivative of the ReLU activation function"""
        return Vector([
            1 if z[i] > 0 else 0
            for i in range(z.length)
        ])
