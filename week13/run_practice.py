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
# 按升序保存真实数字。模型输出列 0、1、2 分别对应 3、5、8。
DIGITS = torch.tensor([3, 5, 8])


# 实验一：用固定卷积核比较横线平移和旋转后的响应。
def boards():
    # 输入按 (图片数, 通道数, 高, 宽) 排列。切片 2:5 包含第 2、3、4 列。
    x = torch.zeros(3, 1, 12, 12)
    x[0, 0, 3, 2:5] = 1
    x[1, 0, 8, 7:10] = 1
    x[2, 0, 7:10, 8] = 1
    # 权重按 (输出通道, 输入通道, 核高, 核宽) 排列。核 0 数中间一行，核 1 数中间一列。
    kernels = torch.zeros(2, 1, 3, 3)
    kernels[0, 0, 1, :] = 1
    kernels[1, 0, :, 1] = 1
    # 每个位置共享同一组权重。步长 1、不补零，每边可放 12 - 3 + 1 = 10 个窗口。
    maps = F.conv2d(x, kernels)
    # 两种池化都从 maps 出发。局部池化在每个通道独立取 2×2 最大值，保留 5×5 个区域。
    local = F.max_pool2d(maps, 2)
    # 全局池化只消去高、宽两个维度，得到 (3, 2)，每行是同一块灯牌的横、竖最高分。
    scores = maps.amax((2, 3))
    # 核对老师给出的窗口得分、局部池化结果和方向分数，检查坐标及通道是否正确。
    assert maps.shape == (3, 2, 10, 10) and local.shape == (3, 2, 5, 5)
    assert maps[0, 0, 2, 2:4].tolist() == [3, 2]
    assert local[0, 0, :2, :2].tolist() == [[0, 0], [2, 3]]
    assert scores.tolist() == [[3, 1], [3, 1], [1, 3]]
    # 每行依次画原图和两个通道。热图统一使用 0～3 的色阶，便于跨图比较。
    fig, axes = plt.subplots(3, 3, figsize=(8, 8), layout="constrained")
    for i, row in enumerate(axes):
        # argmax 返回最高分的通道编号，0 对应横线，1 对应竖线。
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


# 用同一组索引取图片和标签，确保每张图与它的类别一一对应。
def samples(dataset, indices):
    # 增加灰度通道，(N, 28, 28) → (N, 1, 28, 28)，再将像素缩放到 [0, 1]。
    x = dataset.data[indices].unsqueeze(1).float() / 255
    # 已筛选的数字在 DIGITS 中的位置就是交叉熵所需的类别编号，例如 5 → 1。
    y = torch.searchsorted(DIGITS, dataset.targets[indices])
    # 用编号查回真实数字，检查映射是否可逆。
    assert torch.equal(DIGITS[y], dataset.targets[indices])
    return x, y


# 把样本与对应标题排成一行。img[0] 取出单通道图片的二维像素矩阵。
def gallery(x, labels, filename):
    fig, axes = plt.subplots(1, len(labels), figsize=(2*len(labels), 2.2), layout="constrained")
    for ax, img, label in zip(axes, x, labels):
        ax.imshow(img[0], cmap="gray", interpolation="nearest")
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    fig.savefig(OUT / filename, dpi=150)
    plt.close(fig)


# 验证和测试都关闭梯度记录。eval() 单独负责切换网络的运行模式。
@torch.no_grad()
def predict(model, x):
    model.eval()
    # 每批输出 (B, 3)，沿类别维取最高分的列号，再按原顺序拼成长度为 N 的预测向量。
    return torch.cat([model(batch).argmax(1) for batch in x.split(64)])


# 实验二：让 CNN 从数字分类误差中学习卷积核。
def train():
    # 固定 PyTorch 随机种子，便于复现抽样、参数初始化和批次顺序。
    torch.manual_seed(42)
    data = MNIST(ROOT / "data", download=True)
    groups = []
    for digit in DIGITS:
        # 找出当前数字的全部原始索引，用随机排列无放回抽取 1200 张。
        ids = (data.targets == digit).nonzero().flatten()
        groups.append(ids[torch.randperm(len(ids))[:1200]])
    # 堆叠成 (3, 1200)。每行前 1000 张训练，后 200 张验证，两个集合互不重叠。
    ids = torch.stack(groups)
    # 星号将 samples 返回的 (图片, 类别编号) 解包成 TensorDataset 的两个参数。
    train_set = TensorDataset(*samples(data, ids[:, :1000].flatten()))
    vx, vy = samples(data, ids[:, 1000:].flatten())
    # 每轮重新打乱 3000 张训练图，避免同一类别连续出现多个批次。
    loader = DataLoader(train_set, batch_size=64, shuffle=True)
    # 先检查一个批次，每类最多展示两张。这里的 ids 是批次内索引。
    x, y = next(iter(loader))
    ids = torch.cat([(y == k).nonzero().flatten()[:2] for k in range(3)])
    gallery(x[ids], [f"Digit {d}" for d in DIGITS[y[ids]]], "batch.png")
    # 补一圈零后卷积保持宽高。每张图从 1×28×28 变为 8×28×28，再池化为 8×14×14。
    model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                          # Flatten 保留批次维，每张图的 8×14×14 = 1568 个特征映射为三个分类分数。
                          nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1568, 3))
    # 训练前逐层检查形状，确认全连接层收到的特征数量正确。
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            print(layer, tuple(x.shape))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # detach 脱离计算图，clone 独立保存第一个核，避免参数更新时初始值也跟着改变。
    initial = model[0].weight[0].detach().clone()
    records = ["epoch,loss,validation_correct,validation_total"]
    # 第 0 轮只测初始验证准确率，第 1～5 轮才进入批次训练。
    for epoch in range(6):
        # 上一轮 predict 调用了 eval()，进入下一轮时切回训练模式。
        model.train()
        total = 0
        if epoch:
            for i, (x, y) in enumerate(loader):
                # 清除上批梯度，保留已经学到的权重和 Adam 的历史状态。
                optimizer.zero_grad()
                # 前向传播后直接把原始分数交给交叉熵，内部已包含 log_softmax。
                loss = F.cross_entropy(model(x), y)
                # 反向传播计算梯度。共享卷积核会累加各个窗口对同一权重的梯度贡献。
                loss.backward()
                # Adam 在这里更新卷积核、全连接层权重及各层偏置。
                optimizer.step()
                # 交叉熵默认按批次取平均。先乘实际批量再累加，最后一批只有 56 张。
                total += loss.item() * len(y)
                if epoch == 1 and i == 0:
                    print("First kernel before/after", initial, model[0].weight[0].detach())
                    assert not torch.equal(initial, model[0].weight[0])
        # 始终在相同的 600 张验证图上比较预测编号与真实编号。
        correct = int((predict(model, vx) == vy).sum())
        avg = f"{total / len(train_set):.6f}" if epoch else ""
        records.append(f"{epoch},{avg},{correct},{len(vy)}")
    (OUT / "training.csv").write_text("\n".join(records) + "\n")
    # 五轮训练结束后才读取官方测试集，保留其中全部 3、5、8。
    test = MNIST(ROOT / "data", train=False)
    indices = torch.isin(test.targets, DIGITS).nonzero().flatten()
    tx, ty = samples(test, indices)
    pred = predict(model, tx)
    correct = int((pred == ty).sum())
    # 取第一张错例，再找一张真实数字相同且判对的图片作对照。
    bad = int((pred != ty).nonzero()[0, 0])
    good = int(((pred == ty) & (ty == ty[bad])).nonzero()[0, 0])
    # good 和 bad 是筛选后的下标。indices[pair] 可还原为官方测试集中的原始索引。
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
