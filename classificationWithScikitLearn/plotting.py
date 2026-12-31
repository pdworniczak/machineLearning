import matplotlib.pyplot as plt
import numpy as np


def plot_decision_regions(
    model,
    X_test,
    y_test,
    class_names,
    feature_names,
    title,
):
    x_min, x_max = X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5
    y_min, y_max = X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.02),
        np.arange(y_min, y_max, 0.02),
    )
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    regions = model.predict(grid).reshape(xx.shape)

    fig, ax = plt.subplots()
    ax.contourf(
        xx,
        yy,
        regions,
        levels=np.arange(len(class_names) + 1) - 0.5,
        alpha=0.3,
        cmap="Set2",
    )

    for class_id, class_name in enumerate(class_names):
        class_points = X_test[y_test == class_id]
        ax.scatter(
            class_points[:, 0],
            class_points[:, 1],
            label=class_name,
            edgecolor="black",
        )

    ax.set_xlabel(feature_names[0])
    ax.set_ylabel(feature_names[1])
    ax.set_title(title)
    ax.legend(title="True species")
    fig.tight_layout()
    plt.show()
