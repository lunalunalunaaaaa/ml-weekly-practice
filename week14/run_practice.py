import csv
from pathlib import Path
import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
# 训练和评估分别设置随机种子，评估不会消耗训练生成器的随机数。
TRAIN, EVAL = 42, 2026


# 将空格分隔的列名拆成 CSV 表头，每条记录写一行。
def save(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


# 走廊和冰湖共用的 Q-learning 更新规则。每步只修改实际选择的 (状态, 动作) 这一项。
def update(q, state, action, reward, nxt, terminated):
    old = q[state, action]
    # 终止时只计即时奖励。否则取下一行的最大 Q 值，用折扣因子 γ=0.9 折算未来收益。
    target = reward if terminated else reward + 0.9 * q[nxt].max()
    # target - old 是时间差分误差。学习率 α=0.5 表示每次向目标靠近一半。
    q[state, action] += 0.5 * (target - old)
    # 传入的 Q 表已经原地更新，返回三个数便于记录和核对计算过程。
    return old, target, q[state, action]


# 走廊的动作 0 向左一格，动作 1 向右一格。
def move(state, action):
    nxt = state + (-1, 1)[action]
    # 到格 0 或格 5 分别得 2 分或 8 分并结束本局。其他格默认得 0 分。
    return nxt, {0: 2, 5: 8}.get(nxt, 0), nxt in (0, 5)


# 实验一：两局都从格 1 连续向右走。六行对应位置，两列对应左、右，跨局保留同一张表。
def corridor():
    q = np.zeros((6, 2))
    rows = []
    for episode in (1, 2):
        state = 1
        while True:
            nxt, reward, done = move(state, 1)
            # 星号把 update 返回的旧值、目标和新值展开，写入本步记录的最后三列。
            rows.append((episode, state, nxt, reward, *update(q, state, 1, reward, nxt, done)))
            if done:
                break
            # 更新完出发格的 Q 值后，才把落脚格作为下一步的起点。
            state = nxt
    # 第一局 3→4 时格 4 的估值仍为 0，随后 4→5 学到 4。第二局 3→4 得到 0.5 × 0.9 × 4 = 1.8。
    assert [rows[i][-1] for i in (2, 3, 6)] == [0, 4, 1.8]
    save("corridor.csv", "episode state next reward old target new", rows)


# 实验二：固定 4×4 地图并关闭打滑。按所选方向移动，撞到边界则留在原地。
def lake():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)


# row 是当前格的所有动作价值。先找出并列最高分的动作编号，再随机选一个，避免总选第一列。
def greedy(row, rng):
    return int(rng.choice(np.flatnonzero(row == row.max())))


# 另开环境评估 100 局，全程不更新 Q 表。每次评估都从相同的随机种子开始。
def evaluate(q=None):
    rng = np.random.default_rng(EVAL)
    wins = 0
    with lake() as env:
        for i in range(100):
            state, _ = env.reset(seed=EVAL+i)
            route = [state]
            while True:
                # 不传 Q 表时四个方向等概率随机走，传入后只在最高分并列时随机选择。
                action = int(rng.integers(4)) if q is None else greedy(q[state], rng)
                state, reward, end, timeout, _ = env.step(action)
                route.append(state)
                if end or timeout:
                    # 只有到达终点才得 1 分，累加每局最后一步的奖励即可统计成功局数。
                    wins += int(reward)
                    break
    # 每局都会重建 route，因此返回的是第 100 局的实际路线。
    return wins, route


def train():
    # 每行记录已训练局数、最近 100 局训练成功数、独立评估成功数。训练前第二项留空。
    scores = [(0, None, evaluate()[0])]
    # 16 行对应格子 0～15。冰湖的动作编号 0、1、2、3 依次对应左、下、右、上。
    q = np.zeros((16, 4))
    rng = np.random.default_rng(TRAIN)
    # wins 每局记一次成败，log 按步记录零奖励但估值上升的经历。
    wins, log = [], []
    with lake() as env:
        for episode in range(1, 1001):
            # 新一局重置环境，继续沿用之前学到的 Q 表。
            state, _ = env.reset(seed=TRAIN+episode-1)
            while True:
                # ε-greedy：40% 的概率从全部动作中随机探索，60% 的概率选择当前估值最高的动作。
                action = int(rng.integers(4)) if rng.random() < 0.4 else greedy(q[state], rng)
                # 保留出发格 state，用 nxt 记录落脚格。end 表示到终点或掉洞，timeout 表示达到步数上限。
                nxt, reward, end, timeout, _ = env.step(action)
                # 超时结束本局，但下一格仍有未来收益。
                old, target, new = update(q, state, action, reward, nxt, end)
                # 即时奖励为 0 时，估值上升来自下一格已有的正估值。
                if reward == 0 and new > old:
                    log.append((episode, state, action, nxt, reward, old, target, new))
                if end or timeout:
                    # 真正终止和超时都要重开一局。上面的 update 只用 end 判断是否停止计入未来收益。
                    wins.append(int(reward))
                    break
                # 更新完出发格的 Q 值后，才把落脚格作为下一步的起点。
                state = nxt
            # 暂停训练，用固定的 Q 表评估 100 局，再与仍有随机探索的最近 100 局训练结果比较。
            if episode in (100, 500, 1000):
                count, route = evaluate(q)
                scores.append((episode, sum(wins[-100:]), count))
        # 训练结束后读取地图用于绘图，训练过程中只根据实际交互更新估值。
        layout = env.unwrapped.desc.astype(str).flatten()
    save("scores.csv", "episodes train_last100 eval100", scores)
    save("updates.csv", "episode state action next reward old target new", log)
    save("q.csv", "left down right up", q)
    # 列表下标从 0 开始，加 1 得到第一次成功的局号。图下展示 log 中第一条更新。
    print(scores, route, log[:1], wins.index(1)+1)
    plot(scores, layout, route, log[0])


def plot(scores, layout, route, sample):
    fig, (ax, grid) = plt.subplots(1, 2, figsize=(10, 5))
    fig.subplots_adjust(bottom=.24, wspace=.27)
    # 左图并排列出训练和评估的成功局数，横线表示该阶段还没有训练记录。
    for j, color, label in [(1, "#efa942", "Training"), (2, "#087f80", "Evaluation")]:
        for i, row in enumerate(scores):
            v = row[j]
            x = i + (j-1.5)*.37
            if v is not None:
                ax.bar(x, v, width=.34, color=color, label=label if i == 1 else None)
            ax.text(x, (v or 0)+2, str(v) if v is not None else "–", ha="center")
    ax.set(xticks=range(4), xticklabels=[r[0] for r in scores], ylim=(0, 115),
           xlabel="Episodes trained", title="Successes per 100 episodes")
    ax.legend(loc="upper left", frameon=False, fontsize=8, handlelength=1)
    grid.set(xlim=(0, 4), ylim=(4, 0), aspect="equal", title="Final evaluation  /  episode 100")
    grid.axis("off")
    # 右图按行还原地图。状态编号除以 4 的余数是列号，整数商是行号。
    for i, tile in enumerate(layout):
        x, y = i % 4, i // 4
        color = dict(S="#a3e1d5", F="#e2eff8", H="#344962", G="#ffd280")[tile]
        grid.add_patch(plt.Rectangle((x, y), 1, 1, fc=color, ec="white", lw=2))
        grid.text(x+.08, y+.24, str(i), color="white" if tile == "H" else "#223951")
        if tile == "H":
            grid.text(x+.5, y+.59, "Hole", ha="center", color="white")
    def center(i):
        return i % 4 + .5, i // 4 + .5
    # 把路线中相邻的状态配对，用箭头连接格子中心。
    for a, b in zip(route, route[1:]):
        grid.annotate("", center(b), center(a), arrowprops=dict(arrowstyle="->", lw=2.6, color="#087f80"))
    # 在图下注明种子、路线和一次零奖励更新的旧值、目标及新值。
    ep, s, a, n, r, old, target, new = sample
    caption = f"Seeds   train {TRAIN}   /   evaluation {EVAL}       •       Route   " + " → ".join(map(str, route))
    fig.text(.5, .105, caption, ha="center")
    direction = ["left", "down", "right", "up"][a]
    fig.text(.5, .045, f"Episode {ep}     {s} → {n} ({direction})     reward {r:g}     old Q {old:g}     target {target:g}     new Q {new:g}", ha="center")
    fig.savefig(OUT / "lake.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    corridor()
    train()
