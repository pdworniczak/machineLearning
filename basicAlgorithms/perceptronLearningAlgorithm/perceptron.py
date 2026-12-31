import numpy
import pandas
import matplotlib.pyplot as plt
from typing import Optional

class Perceptron(object):
    # attributes
    eta: float
    n_iter: int
    w_: Optional[numpy.ndarray]

    def __init__(self, eta=0.01, n_iter=10, random_seed=1):
        self.eta = eta
        self.n_iter = n_iter
        self.w_ = numpy.array([])
        self.errors_ = []

        self.random_seed = random_seed
    
    def fit(self, X, y):
        # self.w_ = numpy.zeros(1 + X.shape[1])
        rgen = numpy.random.RandomState(self.random_seed)
        print('X.shape[1]: ', X.shape[1])
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        
        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_[1:] += update * xi
                self.w_[0] += update
                errors += int(update != 0)
            self.errors_.append(errors)
        return self

    def net_input(self, X):
        return numpy.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        return numpy.where(self.net_input(X) >= 0, 1, -1)

def display_iris_dataset(X):
    plt.scatter(X[:50, 0], X[:50, 1], color='red', marker='o', label='Setosa')
    plt.scatter(X[50:100, 0], X[50:100, 1], color='blue', marker='x', label='Versicolor')
    plt.xlabel('Sepal length [cm]')
    plt.ylabel('Petal length [cm]')
    plt.legend(loc='upper left')
    plt.show()

def display_results(ppn: Perceptron):
    plt.plot(range(1, len(ppn.errors_) + 1), ppn.errors_, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Number of updates')
    plt.show()

def plot_decision_regions(X, y, classifier: Perceptron, resolution=0.02):
    markers = ('o', 'x')
    colors = ('red', 'blue')

    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = numpy.meshgrid(
        numpy.arange(x1_min, x1_max, resolution),
        numpy.arange(x2_min, x2_max, resolution)
    )
    grid = numpy.array([xx1.ravel(), xx2.ravel()]).T
    Z = classifier.predict(grid)
    Z = Z.reshape(xx1.shape)

    plt.contourf(xx1, xx2, Z, alpha=0.3, colors=colors)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    for idx, label in enumerate(('Setosa', 'Versicolor')):
        plt.scatter(
            x=X[y == (1 if idx == 0 else -1), 0],
            y=X[y == (1 if idx == 0 else -1), 1],
            alpha=0.8,
            c=colors[idx],
            marker=markers[idx],
            label=label
        )

    plt.xlabel('Sepal length [cm]')
    plt.ylabel('Petal length [cm]')
    plt.title('Decision regions')
    plt.legend(loc='upper left')
    plt.show()

if __name__ == '__main__':
    df = pandas.read_csv('../dataset/iris.csv')
    y = df.iloc[0:100, 4].values
    y = numpy.where(y == 'Setosa', 1, -1)
    X = df.iloc[0:100, [0, 2]].values
    display_iris_dataset(X)
    ppn = Perceptron(0.1, 10)
    print(ppn.fit(X, y))
    display_results(ppn)
    plot_decision_regions(X, y, ppn)