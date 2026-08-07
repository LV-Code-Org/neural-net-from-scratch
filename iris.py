from neural import NeuralNetwork
from linalg import Vector
import csv
import random

SPECIES = ["setosa", "versicolor", "virginica"]


def load_dataset():
    """convert raw CSV data into z-score normalized train and test data, one-hot encoded labels"""

    with open('Iris.csv', mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader, None)
        raw = []
        for row in reader:
            _, *row_data, species = row
            raw.append((*[float(num) for num in row_data], species))

    features = [row[:4] for row in raw]
    labels = [row[4] for row in raw]

    # z score normalization on features
    n_features = 4
    means = [sum([f[i] for f in features]) / len(features)
             for i in range(n_features)]
    stds = [
        (sum((f[i] - means[i]) ** 2 for f in features) / len(features)) ** 0.5
        for i in range(n_features)
    ]

    # collect dataset
    dataset = []
    for feats, spec in zip(features, labels):
        normed_feats = [(feats[i] - means[i]) / stds[i]
                        for i in range(n_features)]
        class_idx = SPECIES.index(spec)
        dataset.append((Vector(normed_feats), Vector(
            [1 if i == class_idx else 0 for i in range(len(SPECIES))])))

    return dataset


def train_test_split(dataset, test_fraction=0.2, seed=42):
    """shuffles and splits into train and test data, respectively"""
    data = dataset[:]
    random.Random(seed).shuffle(data)
    n_test = int(len(data) * test_fraction)
    return data[n_test:], data[:n_test]


def accuracy(network, dataset):
    correct = 0
    for x, y in dataset:
        pred = network.predict(x)
        expected = max(range(y.length), key=lambda i: y[i])
        correct += (pred == expected)
    return correct / len(dataset)

def main():
    dataset = load_dataset()
    train_data, test_data = train_test_split(dataset, test_fraction=0.2)
 
    print(f"Train examples: {len(train_data)}, Test examples: {len(test_data)}")
 
    network = NeuralNetwork(
        input_size=4,
        num_classes=3,
        cost_function="cce",
    )
 
    network.train(
        train_data,
        epochs=2000,
        learning_rate=0.05,
    )
 
    print(f"\nTrain accuracy: {accuracy(network, train_data):.2%}")
    print(f"Test accuracy:  {accuracy(network, test_data):.2%}")
 
    print("\nSample test predictions:")
    for x, y in test_data[:10]:
        pred = network.predict(x)
        expected = max(range(y.length), key=lambda i: y[i])
        mark = "✓" if pred == expected else "✗"
        print(f"  {mark} predicted={SPECIES[pred]:<10} expected={SPECIES[expected]:<10}")
 
 
if __name__ == "__main__":
    main()