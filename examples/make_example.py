"""Generate three deterministic, artificial inputs. No benchmark files are used."""

from pathlib import Path

import numpy as np


def make_example():
    row, col = np.indices((28, 28))
    stripes = ((col // 4) % 2).astype(np.float32)
    disk = ((row - 13.5) ** 2 + (col - 13.5) ** 2 < 80).astype(np.float32)
    gradient = (row + col).astype(np.float32) / np.float32(54)
    return np.stack([stripes, disk, gradient]).reshape(3, 784)


if __name__ == "__main__":
    np.save(Path(__file__).with_name("example.npy"), make_example(), allow_pickle=False)
