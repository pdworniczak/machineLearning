import numpy
import pandas

from adaline import display_iris_dataset, display_results, plot_decision_regions


class AdalineSGD:
    def __init__(self, eta=0.01, n_iter=15, shuffle=True, random_seed=1):
        self.eta = eta
        self.n_iter = n_iter
        self.shuffle = shuffle
        self.random_seed = random_seed
        self.w_ = numpy.array([])
        self.cost_ = []
        self.rgen = None

    def fit(self, X, y):
        self.rgen = numpy.random.RandomState(self.random_seed)
        self._initialize_weights(X.shape[1])
        self.cost_ = []

        for _ in range(self.n_iter):
            if self.shuffle:
                X, y = self._shuffle(X, y)

            costs = []
            for xi, target in zip(X, y):
                costs.append(self._update_weights(xi, target))
            self.cost_.append(sum(costs))

        return self

    def partial_fit(self, X, y):
        if self.w_.size == 0:
            if self.rgen is None:
                self.rgen = numpy.random.RandomState(self.random_seed)
            self._initialize_weights(X.shape[1])

        for xi, target in zip(X, y):
            self._update_weights(xi, target)

        return self

    def _initialize_weights(self, n_features):
        self.w_ = self.rgen.normal(loc=0.0, scale=0.01, size=1 + n_features)

    def _shuffle(self, X, y):
        shuffled_indices = self.rgen.permutation(len(y))
        return X[shuffled_indices], y[shuffled_indices]

    def _update_weights(self, xi, target):
        error = target - self.net_input(xi)
        self.w_[1:] += self.eta * xi * error
        self.w_[0] += self.eta * error
        return 0.5 * error**2

    def net_input(self, X):
        return numpy.dot(X, self.w_[1:]) + self.w_[0]

    def activation(self, X):
        return self.net_input(X)

    def predict(self, X):
        return numpy.where(self.activation(X) >= 0.0, 1, -1)


if __name__ == '__main__':
    df = pandas.read_csv('../dataset/iris.csv')
    y = df.iloc[0:100, 4].values
    y = numpy.where(y == 'Setosa', 1, -1)
    X = df.iloc[0:100, [0, 2]].values
    X_std = numpy.copy(X)
    X_std[:, 0] = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
    X_std[:, 1] = (X[:, 1] - X[:, 1].mean()) / X[:, 1].std()

    display_iris_dataset(X_std)
    ada = AdalineSGD(eta=0.01, n_iter=15)
    ada.fit(X_std, y)
    display_results(ada)
    plot_decision_regions(X_std, y, ada)
