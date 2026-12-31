# Basic Algorithms

This folder contains three introductory machine learning algorithms. Each learns from examples and can be used for binary classification, assigning each input to one of two categories.

## Perceptron

The Perceptron classifies an example according to which side of a linear decision boundary it falls on. During training, it updates its weights when it makes a mistake. It is suitable for simple binary classification problems that can be separated by a line.

## AdalineGD

Adaline computes an output as a weighted sum of the features and updates its weights to reduce the difference between the output and the expected target. The GD variant updates the weights using the entire dataset at once. It demonstrates how training minimizes error in a binary classification example.

## AdalineSGD

AdalineSGD is similar to AdalineGD, but updates its weights after each training example rather than waiting for the entire dataset. Its `partial_fit` method also allows the model to be updated incrementally.

## Running the examples

The examples use the shared Iris dataset at `dataset/iris.csv`. Run each script from its algorithm directory so the relative dataset path resolves correctly. Create a separate virtual environment in each algorithm directory:

```bash
cd basicAlgorithms/adalineLearningAlgorithm
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python adaline.py
```

Run the SGD variant with `.venv/bin/python adaline_sgd.py` from the same directory. The Perceptron has its own dependencies: create a separate environment in `basicAlgorithms/perceptronLearningAlgorithm` and run `.venv/bin/python perceptron.py`.

To set up and run the Perceptron from the repository root:

```bash
cd basicAlgorithms/perceptronLearningAlgorithm
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python perceptron.py
```

The examples use two Iris species and two features to demonstrate classification in a simple, visual way.
