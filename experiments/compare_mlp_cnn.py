"""Exercise 2: compare the MLP and the baseline CNN."""
import json
import os

import matplotlib.pyplot as plt

from src import config
from src.utils import load_all_results

MODELS = {"mlp": "MLP", "cnn_baseline": "CNN"}


def load_history(name):
    with open(os.path.join(config.RESULTS_DIR, f"{name}.json")) as f:
        return json.load(f)["history"]


def main():
    df = load_all_results().set_index("name").loc[list(MODELS)]
    table = df[["params", "train_acc", "val_acc", "test_acc", "gap", "best_epoch"]]
    table = table.rename(index=MODELS)
    table.to_csv(os.path.join(config.RESULTS_DIR, "comparison_mlp_cnn.csv"))
    print(table.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (name, label) in zip(axes, MODELS.items()):
        history = load_history(name)
        epochs = range(1, len(history["train_loss"]) + 1)
        ax.plot(epochs, history["train_loss"], label="Training loss")
        ax.plot(epochs, history["val_loss"], label="Validation loss")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.legend()
    axes[0].set_ylabel("Cross-entropy loss")
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "comparison_mlp_cnn_loss.png"), dpi=150)


if __name__ == "__main__":
    main()