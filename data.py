"""Same subset loader as Module 1. Do NOT modify."""
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

CACHE = Path("data/fashion_subset.pkl")


def _build_subset():
    import torchvision, torchvision.transforms as T
    root = "data/raw"
    train = torchvision.datasets.FashionMNIST(root=root, train=True,  download=True, transform=T.ToTensor())
    test  = torchvision.datasets.FashionMNIST(root=root, train=False, download=True, transform=T.ToTensor())

    def _balanced(dataset, n_per_class):
        idx = []; counts = {}
        for i in range(len(dataset)):
            _, lbl = dataset[i]
            if counts.get(lbl, 0) < n_per_class:
                idx.append(i); counts[lbl] = counts.get(lbl, 0) + 1
            if len(idx) == n_per_class * 10:
                break
        imgs = torch.stack([dataset[i][0] for i in idx]).numpy()
        lbls = np.array([dataset[i][1] for i in idx])
        return imgs, lbls

    Xtr, ytr = _balanced(train, 500)
    Xva, yva = _balanced(test,  100)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump({"X_train": Xtr, "y_train": ytr, "X_val": Xva, "y_val": yva}, f)


def load_data():
    if not CACHE.exists():
        _build_subset()
    with open(CACHE, "rb") as f:
        d = pickle.load(f)
    X_train = torch.tensor(d["X_train"], dtype=torch.float32)
    y_train = torch.tensor(d["y_train"], dtype=torch.long)
    X_val   = torch.tensor(d["X_val"],   dtype=torch.float32)
    y_val   = torch.tensor(d["y_val"],   dtype=torch.long)
    return X_train, y_train, X_val, y_val
