import matplotlib.pyplot as plt


def plot_projection(projection, labels, class_names, axis_labels, title):
    fig, ax = plt.subplots()
    for class_id, class_name in enumerate(class_names):
        class_points = projection[labels == class_id]
        ax.scatter(
            class_points[:, 0],
            class_points[:, 1],
            label=class_name,
            edgecolor="black",
        )

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(title)
    ax.legend(title="Species")
    fig.tight_layout()
    plt.show()
