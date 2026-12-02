"""Exercise 4: tables and graphs for the width and depth study."""
import json
import os

import matplotlib.pyplot as plt

from src import config
from src.utils import load_all_results

LABELS = {
    "ex4_width_narrow": "32-64", "ex4_width_medium": "64-128", "ex4_width_wide": "128-256",
    "ex4_depth_2": "2 conv", "ex4_depth_3": "3 conv", "ex4_depth_4": "4 conv",
}
COLUMNS = ["study", "params", "train_acc", "val_acc", "gap",
           "train_loss", "val_loss", "best_epoch", "time_per_epoch_s"]


def load_history(name):
    with open(os.path.join(config.RESULTS_DIR, f"{name}.json")) as f:
        return json.load(f)["history"]


def main():
    df = load_all_results().set_index("name")
    df = df.loc[[n for n in LABELS if n in df.index], COLUMNS]
    df.to_csv(os.path.join(config.RESULTS_DIR, "comparison_capacity.csv"))
    print(df.to_string())

    # Figure 1: accuracy, loss and complexity for each study
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    width = 0.38
    for row, study in enumerate(["width", "depth"]):
        sub = df[df["study"] == study]
        x = list(range(len(sub)))
        labels = [LABELS[n] for n in sub.index]

        ax = axes[row, 0]
        ax.bar([i - width / 2 for i in x], sub["train_acc"] * 100, width, label="Train")
        ax.bar([i + width / 2 for i in x], sub["val_acc"] * 100, width, label="Validation")
        ax.set(title=f"{study.title()}: accuracy", ylabel="Accuracy (%)", ylim=(0, 105))
        ax.legend(loc="lower right")

        ax = axes[row, 1]
        ax.bar([i - width / 2 for i in x], sub["train_loss"], width, label="Training loss")
        ax.bar([i + width / 2 for i in x], sub["val_loss"], width, label="Validation loss")
        ax.set(title=f"{study.title()}: loss", ylabel="Cross-entropy loss")
        ax.legend()

        ax = axes[row, 2]
        ax.bar(x, sub["params"] / 1e6, color="grey")
        ax.set(title=f"{study.title()}: complexity", ylabel="Trainable parameters (millions)")
        twin = ax.twinx()
        twin.plot(x, sub["time_per_epoch_s"], marker="o", color="tab:red")
        twin.set_ylabel("Seconds per epoch", color="tab:red")

        for a in axes[row]:
            a.set_xticks(x)
            a.set_xticklabels(labels)
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "comparison_capacity.png"), dpi=150)
    plt.close(fig)

    # Figure 2: validation loss per epoch (training behaviour and overfitting)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, study in zip(axes, ["width", "depth"]):
        for name in df[df["study"] == study].index:
            history = load_history(name)
            ax.plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], label=LABELS[name])
        ax.set(title=f"{study.title()}: validation loss per epoch", xlabel="Epoch")
        ax.legend()
    axes[0].set_ylabel("Validation loss")
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "comparison_capacity_val_loss.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()