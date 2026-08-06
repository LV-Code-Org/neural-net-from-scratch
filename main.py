from neural import NeuralNetwork
from linalg import Vector

xor_data = [
    (Vector([0, 0]), Vector([0])),
    (Vector([0, 1]), Vector([1])),
    (Vector([1, 0]), Vector([1])),
    (Vector([1, 1]), Vector([0]))
]

network = NeuralNetwork(
    input_size=2,
    cost_function="bce"
)

network.train(
    xor_data,
    epochs=5000,
    learning_rate=0.1
)

print("\nPredictions:")

for x, y in xor_data:
    prediction = network.forward(x)

    print(
        f"{x.data} -> {prediction[0]:.4f} "
        f"(expected {y[0]})"
    )

