"""三个实践可复用的数据划分、训练集标准化和绘图网格。"""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SAMPLE_ROW = 107  # 原始数据的行号，从 0 开始；不是验证集内的位置。


@dataclass
class WineData:
    X_raw: np.ndarray
    X: np.ndarray
    y: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    scaler: StandardScaler


def prepare_data():
    """保留 class_1、class_2，按原始行号分层切分约 60%/20%/20%。"""
    wine = load_wine()
    columns = [wine.feature_names.index(name) for name in ("alcohol", "proline")]
    X_raw = wine.data[:, columns]
    y = (wine.target == 2).astype(int)  # class_1 → 0，class_2 → 1。
    rows = np.flatnonzero(wine.target != 0)

    train, rest = train_test_split(
        rows, test_size=0.4, random_state=42, stratify=y[rows]
    )
    val, test = train_test_split(
        rest, test_size=0.5, random_state=42, stratify=y[rest]
    )

    # fit 只查看训练集；transform 对其他行沿用训练集的均值和标准差。
    # 保留完整数组的原始行号，使用时通过 train、val、test 选取对应样本。
    scaler = StandardScaler().fit(X_raw[train])
    X = scaler.transform(X_raw)
    return WineData(X_raw, X, y, train, val, test, scaler)


def make_grid(data):
    """只根据训练、验证样本确定范围，测试集不参与绘图。"""
    shown = data.X[np.r_[data.train, data.val]]
    lo, hi = shown.min(axis=0) - 0.3, shown.max(axis=0) + 0.3
    gx, gy = np.meshgrid(
        np.linspace(lo[0], hi[0], 200),
        np.linspace(lo[1], hi[1], 200),
    )
    # 每行是一对坐标，作为一条待预测样本；预测后可 reshape 回网格。
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    return gx, gy, grid
