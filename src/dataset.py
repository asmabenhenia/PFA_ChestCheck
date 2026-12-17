"""PyTorch Dataset that serves (image tensor, 14-slot label vector)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import PATHOLOGIES


class NIHDataset(Dataset):
    """hf_ds: HF dataset with images. df: rows to use (needs 'row' + 14 label columns)."""

    def __init__(self, hf_ds, df, transform):
        self.hf_ds = hf_ds
        self.rows = df["row"].to_numpy()
        self.Y = df[PATHOLOGIES].to_numpy(dtype=np.float32)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = self.hf_ds[int(self.rows[i])]["image"]
        return self.transform(img), torch.from_numpy(self.Y[i])


def make_loader(hf_ds, df, transform, batch_size=32, shuffle=False, num_workers=2):
    return DataLoader(NIHDataset(hf_ds, df, transform), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, pin_memory=True)
