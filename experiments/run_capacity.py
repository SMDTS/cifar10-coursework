"""Exercise 4: effect of CNN width and depth on accuracy and computational cost."""
import argparse
import os
import time

from torch import nn

from src import config
from src.data import get_loaders
from src.models.cnn_configurable import ConfigurableCNN
from src.train import evaluate, fit, set_seed
from src.utils import count_parameters, save_results

STUDIES = {
    # Width: 
    "width": {
        "ex4_width_narrow": (32, 64),
        "ex4_width_medium": (64, 128),          
        "ex4_width_wide": (128, 256),
    },
    # Depth: 
    "depth": {
        "ex4_depth_2": (64, 128),               
        "ex4_depth_3": (64, 128, 256),
        "ex4_depth_4": (64, 128, 256, 512),
    },
}


def run_one(name, study, channels, loaders):
    train_loader, train_eval_loader, val_loader, _ = loaders   
    set_seed(config.SEED)
    model = ConfigurableCNN(channels)
    num_params = count_parameters(model)
    print(f"\n=== {name}: channels={channels}, parameters={num_params:,} ===")

    start = time.perf_counter()
    model, history = fit(model, train_loader, val_loader)
    train_time = time.perf_counter() - start

    criterion = nn.CrossEntropyLoss()
    train_loss, train_acc = evaluate(model, train_eval_loader, criterion, config.DEVICE)
    val_loss, val_acc = evaluate(model, val_loader, criterion, config.DEVICE)

    metrics = {
        "study": study,
        "channels": list(channels),
        "depth": len(channels),
        "params": num_params,
        "train_acc": train_acc, "val_acc": val_acc,
        "gap": train_acc - val_acc,
        "train_loss": train_loss, "val_loss": val_loss,
        "best_epoch": history["best_epoch"],
        "train_time_s": train_time,
        "time_per_epoch_s": train_time / config.EPOCHS,
    }
    save_results(name, metrics, history)
    print(f"{name}: train acc {train_acc:.4f} | val acc {val_acc:.4f} | "
          f"train loss {train_loss:.4f} | {train_time / config.EPOCHS:.1f} s/epoch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=list(STUDIES), required=True)
    args = parser.parse_args()

    loaders = get_loaders(augment=False)
    for name, channels in STUDIES[args.study].items():
        if os.path.exists(os.path.join(config.RESULTS_DIR, f"{name}.json")):
            print(f"Skipping {name}: results already exist")   
            continue
        run_one(name, args.study, channels, loaders)


if __name__ == "__main__":
    main()