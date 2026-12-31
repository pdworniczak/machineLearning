import matplotlib.pyplot as plt
import numpy
import pandas


class AdalineGD:
    def __init__(self, eta=0.01, n_iter=15, random_seed=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_seed = random_seed
        self.w_ = numpy.array([])
        self.cost_ = []

    def fit(self, X, y):
        rgen = numpy.random.RandomState(self.random_seed)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])

        for _ in range(self.n_iter):
            output = self.net_input(X)
            errors = y - output
            self.w_[1:] += self.eta * X.T.dot(errors) / X.shape[0]
            self.w_[0] += self.eta * errors.mean()
            self.cost_.append((errors**2).sum() / 2)

        return self

    def net_input(self, X):
        return numpy.dot(X, self.w_[1:]) + self.w_[0]

    def activation(self, X):
        return self.net_input(X)

    def predict(self, X):
        return numpy.where(self.activation(X) >= 0.0, 1, -1)


def display_iris_dataset(X):
    plt.scatter(X[:50, 0], X[:50, 1], color='red', marker='o', label='Setosa')
    plt.scatter(X[50:100, 0], X[50:100, 1], color='blue', marker='x', label='Versicolor')
    plt.xlabel('Sepal length [standardized]')
    plt.ylabel('Petal length [standardized]')
    plt.legend(loc='upper left')
    plt.show()


def display_results(adaline: AdalineGD):
    plt.plot(range(1, len(adaline.cost_) + 1), adaline.cost_, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Sum-squared-error')
    plt.show()


def plot_decision_regions(X, y, classifier: AdalineGD, resolution=0.02):
    colors = ('red', 'blue')
    markers = ('o', 'x')

    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = numpy.meshgrid(
        numpy.arange(x1_min, x1_max, resolution),
        numpy.arange(x2_min, x2_max, resolution)
    )
    grid = numpy.array([xx1.ravel(), xx2.ravel()]).T
    Z = classifier.predict(grid).reshape(xx1.shape)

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

    plt.xlabel('Sepal length [standardized]')
    plt.ylabel('Petal length [standardized]')
    plt.title('Decision regions')
    plt.legend(loc='upper left')
    plt.show()


if __name__ == '__main__':
    df = pandas.read_csv('../dataset/iris.csv')
    y = df.iloc[0:100, 4].values
    y = numpy.where(y == 'Setosa', 1, -1)
    X = df.iloc[0:100, [0, 2]].values
    X_std = numpy.copy(X)
    X_std[:, 0] = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
    X_std[:, 1] = (X[:, 1] - X[:, 1].mean()) / X[:, 1].std()

    display_iris_dataset(X_std)
    ada = AdalineGD(eta=0.1, n_iter=15)
    ada.fit(X_std, y)
    display_results(ada)
    plot_decision_regions(X_std, y, ada)
