"""Train the CNN from convnet_distributed_cuda.py on one Apple GPU."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cn1 = nn.Conv2d(1, 16, 3)
        self.cn2 = nn.Conv2d(16, 32, 3)
        self.dp1 = nn.Dropout2d(0.10)
        self.dp2 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(12 * 12 * 32, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = F.relu(self.cn1(x))
        x = F.relu(self.cn2(x))
        x = self.dp1(F.max_pool2d(x, 2))
        x = self.dp2(F.relu(self.fc1(torch.flatten(x, 1))))
        return F.log_softmax(self.fc2(x), dim=1)


def train(epochs, batch_size):
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS unavailable. Use an Apple Silicon PyTorch environment with GPU access.")

    torch.manual_seed(0)
    device = torch.device("mps")
    model = ConvNet().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=0.5)

    # MNIST fits in unified memory (~180 MiB for all float32 images).
    root = Path(__file__).resolve().parent.parent / "data"
    dataset = datasets.MNIST(root, train=True, download=True)
    images = dataset.data.unsqueeze(1).to(device, dtype=torch.float32)
    images.div_(255).sub_(0.1302).div_(0.3069)
    labels = dataset.targets.to(device)

    model.train()
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(dataset)).to(device)
        total_loss = torch.zeros((), device=device)
        torch.mps.synchronize()
        start = time.perf_counter()
        for indices in order.split(batch_size):
            x = images.index_select(0, indices)
            y = labels.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            loss = F.nll_loss(model(x), y)
            loss.backward()
            optimizer.step()
            # Keep metrics on the GPU to avoid blocking after each batch.
            total_loss.add_(loss.detach(), alpha=len(indices))

        mean_loss = total_loss.item() / len(dataset)
        elapsed = time.perf_counter() - start
        print(f"MPS epoch {epoch}/{epochs}  loss {mean_loss:.6f}  "
              f"{elapsed:.2f}s  {len(dataset) / elapsed:.0f} images/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", default=1, type=int)
    parser.add_argument("--batch-size", default=512, type=int)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    train(args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
