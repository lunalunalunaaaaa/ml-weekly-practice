from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DIGITS = torch.tensor([3, 5, 8])


def boards():
    x = torch.zeros(3, 1, 12, 12)
    x[0, 0, 3, 2:5] = 1
    x[1, 0, 8, 7:10] = 1
    x[2, 0, 7:10, 8] = 1
    kernels = torch.zeros(2, 1, 3, 3)
    kernels[0, 0, 1, :] = 1
    kernels[1, 0, :, 1] = 1
    maps = F.conv2d(x, kernels)
    local = F.max_pool2d(maps, 2)
    scores = maps.amax((2, 3))
    assert maps.shape == (3, 2, 10, 10) and local.shape == (3, 2, 5, 5)
    assert maps[0, 0, 2, 2:4].tolist() == [3, 2]
    assert local[0, 0, :2, :2].tolist() == [[0, 0], [2, 3]]
    assert scores.tolist() == [[3, 1], [3, 1], [1, 3]]
    fig, axes = plt.subplots(3, 3, figsize=(8, 8), layout="constrained")
    for i, row in enumerate(axes):
        direction = ["horizontal", "vertical"][scores[i].argmax()]
        row[0].imshow(x[i, 0], cmap="Oranges")
        row[0].set_title(f"{'ABC'[i]}  /  {direction}")
        for j, name in enumerate(["Horizontal", "Vertical"]):
            ax = row[j+1]
            ax.imshow(maps[i, j], cmap="Blues", vmin=0, vmax=3)
            ax.set_title(f"{name}   max = {scores[i,j]:.0f}")
            for r, c in maps[i, j].nonzero().tolist():
                v = int(maps[i, j, r, c])
                ax.text(c, r, str(v), ha="center", va="center", color="white" if v > 1 else "black")
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            size = ax.images[0].get_array().shape[0]
            ticks = [k - .5 for k in range(1, size)]
            ax.set_xticks(ticks, minor=True)
            ax.set_yticks(ticks, minor=True)
            ax.tick_params(which="minor", length=0)
            ax.grid(which="minor", color="#a0b1bd", alpha=.35)
    fig.supxlabel("Local max: 5 × 5 regions per channel     /     Global max: one score, no location", fontsize=11)
    fig.savefig(OUT / "boards.png", dpi=150)
    plt.close(fig)


def samples(dataset, indices):
    x = dataset.data[indices].unsqueeze(1).float() / 255
    y = torch.searchsorted(DIGITS, dataset.targets[indices])
    assert torch.equal(DIGITS[y], dataset.targets[indices])
    return x, y


def gallery(x, labels, filename):
    fig, axes = plt.subplots(1, len(labels), figsize=(2*len(labels), 2.2), layout="constrained")
    for ax, img, label in zip(axes, x, labels):
        ax.imshow(img[0], cmap="gray", interpolation="nearest")
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    fig.savefig(OUT / filename, dpi=150)
    plt.close(fig)


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(64)])


def train():
    torch.manual_seed(42)
    data = MNIST(ROOT / "data", download=True)
    groups = []
    for digit in DIGITS:
        ids = (data.targets == digit).nonzero().flatten()
        groups.append(ids[torch.randperm(len(ids))[:1200]])
    ids = torch.stack(groups)
    train_set = TensorDataset(*samples(data, ids[:, :1000].flatten()))
    vx, vy = samples(data, ids[:, 1000:].flatten())
    loader = DataLoader(train_set, batch_size=64, shuffle=True)
    x, y = next(iter(loader))
    ids = torch.cat([(y == k).nonzero().flatten()[:2] for k in range(3)])
    gallery(x[ids], [f"Digit {d}" for d in DIGITS[y[ids]]], "batch.png")
    model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                          nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1568, 3))
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            print(layer, tuple(x.shape))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    initial = model[0].weight[0].detach().clone()
    records = ["epoch,loss,validation_correct,validation_total"]
    for epoch in range(6):
        model.train()
        total = 0
        if epoch:
            for i, (x, y) in enumerate(loader):
                optimizer.zero_grad()
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
                if epoch == 1 and i == 0:
                    print("First kernel before/after", initial, model[0].weight[0].detach())
                    assert not torch.equal(initial, model[0].weight[0])
        correct = int((predict(model, vx) == vy).sum())
        avg = f"{total / len(train_set):.6f}" if epoch else ""
        records.append(f"{epoch},{avg},{correct},{len(vy)}")
    (OUT / "training.csv").write_text("\n".join(records) + "\n")
    test = MNIST(ROOT / "data", train=False)
    indices = torch.isin(test.targets, DIGITS).nonzero().flatten()
    tx, ty = samples(test, indices)
    pred = predict(model, tx)
    correct = int((pred == ty).sum())
    bad = int((pred != ty).nonzero()[0, 0])
    good = int(((pred == ty) & (ty == ty[bad])).nonzero()[0, 0])
    pair = [good, bad]
    gallery(tx[pair], [f"True {DIGITS[ty[i]]}  /  Pred {DIGITS[pred[i]]}" for i in pair], "error.png")
    result = f"Test {correct}/{len(ty)} ({correct/len(ty):.2%})\nMNIST indices {indices[pair].tolist()}"
    print(*records, result, sep="\n")
    (OUT / "test.txt").write_text(result + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    boards()
    train()
