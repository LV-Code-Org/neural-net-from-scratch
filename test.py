from linalg import Matrix, Vector
import math, random
import matplotlib.pyplot as plt

def make_circles(samples=5000):
    data = []

    for _ in range(samples):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)

        r = math.sqrt(x*x + y*y)

        label = 1 if r < 0.45 else 0

        data.append((Vector([x, y]), Vector([label])))

    return data


if __name__ == "__main__":
    
    dataset = make_circles(samples=1000)

    x_in, y_in = [], []
    x_out, y_out = [], []

    for point, label in dataset:
        if label[0] == 1:
            x_in.append(point[0])
            y_in.append(point[1])
        else:
            x_out.append(point[0])
            y_out.append(point[1])

    plt.figure(figsize=(6, 6))
    plt.scatter(x_out, y_out, color='blue', label='outer (0)', s=5, alpha=0.5)
    plt.scatter(x_in, y_in, color='red', label='inner (1)', s=5, alpha=0.5)
    plt.legend()
    plt.title("circle dataset")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis('equal')
    plt.show()
