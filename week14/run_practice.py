import csv
from pathlib import Path
import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
TRAIN, EVAL = 42, 2026


def save(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def update(q, state, action, reward, nxt, terminated):
    old = q[state, action]
    target = reward if terminated else reward + 0.9 * q[nxt].max()
    q[state, action] += 0.5 * (target - old)
    return old, target, q[state, action]


def move(state, action):
    nxt = state + (-1, 1)[action]
    return nxt, {0: 2, 5: 8}.get(nxt, 0), nxt in (0, 5)


def corridor():
    q = np.zeros((6, 2))
    rows = []
    for episode in (1, 2):
        state = 1
        while True:
            nxt, reward, done = move(state, 1)
            rows.append((episode, state, nxt, reward, *update(q, state, 1, reward, nxt, done)))
            if done:
                break
            state = nxt
    assert [rows[i][-1] for i in (2, 3, 6)] == [0, 4, 1.8]
    save("corridor.csv", "episode state next reward old target new", rows)


def lake():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)


def greedy(row, rng):
    return int(rng.choice(np.flatnonzero(row == row.max())))


def evaluate(q=None):
    rng = np.random.default_rng(EVAL)
    wins = 0
    with lake() as env:
        for i in range(100):
            state, _ = env.reset(seed=EVAL+i)
            route = [state]
            while True:
                action = int(rng.integers(4)) if q is None else greedy(q[state], rng)
                state, reward, end, timeout, _ = env.step(action)
                route.append(state)
                if end or timeout:
                    wins += int(reward)
                    break
    return wins, route


def train():
    scores = [(0, None, evaluate()[0])]
    q = np.zeros((16, 4))
    rng = np.random.default_rng(TRAIN)
    wins, log = [], []
    with lake() as env:
        for episode in range(1, 1001):
            state, _ = env.reset(seed=TRAIN+episode-1)
            while True:
                action = int(rng.integers(4)) if rng.random() < 0.4 else greedy(q[state], rng)
                nxt, reward, end, timeout, _ = env.step(action)
                # 超时结束本局，但下一格仍有未来收益。
                old, target, new = update(q, state, action, reward, nxt, end)
                if reward == 0 and new > old:
                    log.append((episode, state, action, nxt, reward, old, target, new))
                if end or timeout:
                    wins.append(int(reward))
                    break
                state = nxt
            if episode in (100, 500, 1000):
                count, route = evaluate(q)
                scores.append((episode, sum(wins[-100:]), count))
        layout = env.unwrapped.desc.astype(str).flatten()
    save("scores.csv", "episodes train_last100 eval100", scores)
    save("updates.csv", "episode state action next reward old target new", log)
    save("q.csv", "left down right up", q)
    print(scores, route, log[:1], wins.index(1)+1)
    plot(scores, layout, route, log[0])


def plot(scores, layout, route, sample):
    fig, (ax, grid) = plt.subplots(1, 2, figsize=(10, 5))
    fig.subplots_adjust(bottom=.24, wspace=.27)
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
    for i, tile in enumerate(layout):
        x, y = i % 4, i // 4
        color = dict(S="#a3e1d5", F="#e2eff8", H="#344962", G="#ffd280")[tile]
        grid.add_patch(plt.Rectangle((x, y), 1, 1, fc=color, ec="white", lw=2))
        grid.text(x+.08, y+.24, str(i), color="white" if tile == "H" else "#223951")
        if tile == "H":
            grid.text(x+.5, y+.59, "Hole", ha="center", color="white")
    def center(i):
        return i % 4 + .5, i // 4 + .5
    for a, b in zip(route, route[1:]):
        grid.annotate("", center(b), center(a), arrowprops=dict(arrowstyle="->", lw=2.6, color="#087f80"))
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
