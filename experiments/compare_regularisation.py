"""Exercise 3: compare the baseline CNN with dropout and data augmentation."""
import json
import os

import matplotlib.pyplot as plt

from src import config
from src.utils import load_all_results

MODELS = {
    "cnn_baseline": "Baseline CNN",
    "cnn_dropout": "CNN + dropout",
    "cnn_augment": "CNN + augmentation",
}


def load_history(name):
    with open(os.path.join(config.RESULTS_DIR, f"{name}.json")) as f:
        return json.load(f)["history"]


def main():
    df = load_all_results().set_index("name").loc[list(MODELS)]
    table = df[["train_acc", "test_acc", "gap", "best_epoch"]].rename(index=MODELS)
    table.to_csv(os.path.join(config.RESULTS_DIR, "comparison_regularisation.csv"))
    print(table.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left: train vs test accuracy, with the generalisation gap labelled
    x = list(range(len(table)))
    width = 0.38
    ax1.bar([i - width / 2 for i in x], table["train_acc"] * 100, width, label="Train accuracy")
    ax1.bar([i + width / 2 for i in x], table["test_acc"] * 100, width, label="Test accuracy")
    for i, (_, row) in enumerate(table.iterrows()):
        top = max(row["train_acc"], row["test_acc"]) * 100
        ax1.text(i, top + 1.5, f"gap {row['gap'] * 100:.1f} pts", ha="center")
    ax1.set_xticks(x)
    ax1.set_xticklabels(table.index)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Train vs test accuracy")
    ax1.legend(loc="lower right")

    # Right: validation loss curves overlaid
    for name, label in MODELS.items():
        history = load_history(name)
        ax2.plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], label=label)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation loss")
    ax2.set_title("Validation loss per epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "comparison_regularisation.png"), dpi=150)


if __name__ == "__main__":
    main()