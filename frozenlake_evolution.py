"""
    @Description: Truc quan hoa QUA TRINH HOC tren FrozenLake map lon (vd 24x24).
                  Khong show ket qua muot san, ma cho thay:
                    1) Learning process: agent that bai nhieu luc dau roi hoi phuc
                       (duong cong tho + duong lam muot chong nhau).
                    2) Policy evolution: duong di greedy cua agent tai nhieu moc
                       huan luyen -> tu di lung tung/roi ho -> tim ra duong toi uu.
                  Chay CA HAI model (Q-Learning & SARSA) SONG SONG de so sanh.

    @Note       : Map lon dung "reward shaping" theo khoang cach (--shaping_coef)
                  de agent hoc duoc thay vi ket 0%.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from frozenlake_qlearning import (
    train, make_env, generate_map, parse_goal, is_solvable,
)

# FrozenLake: 0=Trai 1=Xuong 2=Phai 3=Len -> (d_row, d_col)
MOVES = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
LABELS = {"q_learning": "Q-Learning (off-policy)", "sarsa": "SARSA (on-policy)"}


def run_one(cfg):
    """Huan luyen 1 thuat toan trong tien trinh rieng, tra ve q_table + snapshots."""
    env = make_env(cfg["desc"], "8x8", cfg["slippery"])
    q_table, history, snapshots = train(
        env, cfg["num_episodes"], cfg["alpha"], cfg["gamma"], cfg["epsilon"],
        cfg["epsilon_min"], cfg["epsilon_decay"], cfg["seed"],
        algorithm=cfg["algorithm"], verbose=False,
        shaping_coef=cfg["shaping_coef"], snapshot_every=cfg["snapshot_every"],
    )
    env.close()
    return {"algorithm": cfg["algorithm"], "q_table": q_table,
            "history": history, "snapshots": snapshots}


def find_cells(desc):
    """Tra ve toa do (start, goal) tren ban do."""
    start = goal = None
    for r, row in enumerate(desc):
        for c, ch in enumerate(row):
            if ch == "S":
                start = (r, c)
            elif ch == "G":
                goal = (r, c)
    return start, goal


def greedy_path(q_table, desc):
    """Di theo chinh sach greedy tu S. Tra ve (duong_di, trang_thai).
       trang_thai: 'reached' (toi qua), 'fell' (roi ho), 'loop'/'stuck' (that bai)."""
    nrow, ncol = len(desc), len(desc[0])
    start, _ = find_cells(desc)
    r, c = start
    path = [(r, c)]
    seen = {(r, c)}
    for _ in range(4 * nrow * ncol):
        s = r * ncol + c
        dr, dc = MOVES[int(np.argmax(q_table[s]))]
        nr, nc = min(max(r + dr, 0), nrow - 1), min(max(c + dc, 0), ncol - 1)
        path.append((nr, nc))
        cell = desc[nr][nc]
        if cell == "G":
            return path, "reached"
        if cell == "H":
            return path, "fell"
        if (nr, nc) == (r, c):
            return path, "stuck"          # dam tuong, khong di duoc
        if (nr, nc) in seen:
            return path, "loop"           # di vong tron
        seen.add((nr, nc))
        r, c = nr, nc
    return path, "loop"


def map_to_grid(desc):
    """Chuyen ban do chu -> mang so de to mau: 0=bang 1=ho 2=start 3=goal."""
    code = {"F": 0, "H": 1, "S": 2, "G": 3}
    return np.array([[code[ch] for ch in row] for row in desc])


def draw_map(ax, desc, path, status, title):
    """Ve ban do + duong di greedy len mot subplot."""
    cmap = ListedColormap(["#cfe8f5", "#1f2937", "#22c55e", "#f59e0b"])
    ax.imshow(map_to_grid(desc), cmap=cmap, vmin=0, vmax=3)
    ys = [p[0] for p in path]
    xs = [p[1] for p in path]
    color = {"reached": "#16a34a", "fell": "#ef4444",
             "loop": "#ef4444", "stuck": "#ef4444"}[status]
    ax.plot(xs, ys, "-", color=color, linewidth=1.6, alpha=0.9)
    ax.plot(xs[-1], ys[-1], "o", color=color, markersize=4)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def pick_snapshots(snapshots, targets):
    """Chon cac snapshot co so tap gan nhat voi cac moc trong 'targets'."""
    eps = np.array([ep for ep, _ in snapshots])
    chosen = []
    for t in targets:
        idx = int(np.argmin(np.abs(eps - t)))
        chosen.append(snapshots[idx])
    return chosen


def plot_evolution(results, desc, targets, out_path, subtitle):
    """Luoi subplot: moi hang la 1 model, moi cot la 1 moc huan luyen."""
    ncols = len(targets)
    fig, axes = plt.subplots(len(results), ncols,
                             figsize=(2.5 * ncols, 2.7 * len(results)))
    if len(results) == 1:
        axes = axes[None, :]
    status_en = {"reached": "REACHED", "fell": "fell in hole",
                 "loop": "looping", "stuck": "stuck"}
    for i, res in enumerate(results):
        for snap, ax in zip(pick_snapshots(res["snapshots"], targets), axes[i]):
            ep, q = snap
            path, status = greedy_path(q, desc)
            steps = len(path) - 1 if status == "reached" else None
            tail = f"{steps} steps" if steps else status_en[status]
            draw_map(ax, desc, path, status, f"ep {ep} - {tail}")
        axes[i][0].set_ylabel(LABELS[res["algorithm"]], fontsize=10)
    fig.suptitle(f"Evolution of the agent's path during training  ({subtitle})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.5)
    fig.savefig(out_path, dpi=110)
    print(f"Da luu bieu do tien hoa: {out_path}")


def plot_process(results, out_path, subtitle, w_noisy=50, w_smooth=500):
    """Duong cong hoc: net mo = tho (thay that bai/dao dong), net dam = xu huong."""
    colors = {"q_learning": "#2563eb", "sarsa": "#dc2626"}
    fig, ax = plt.subplots(figsize=(11, 5))
    for res in results:
        algo = res["algorithm"]
        h = np.asarray(res["history"])
        noisy = np.convolve(h, np.ones(w_noisy) / w_noisy, mode="valid") * 100
        smooth = np.convolve(h, np.ones(w_smooth) / w_smooth, mode="valid") * 100
        ax.plot(np.arange(len(noisy)), noisy, color=colors[algo], alpha=0.25, linewidth=0.8)
        ax.plot(np.arange(len(smooth)), smooth, color=colors[algo],
                linewidth=2.2, label=LABELS[algo])
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Learning process: many early failures, then recovery  ({subtitle})",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-2, 102)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    print(f"Da luu bieu do qua trinh hoc: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Truc quan hoa qua trinh hoc + tien hoa duong di tren FrozenLake")
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--goal", type=str, default="center")
    parser.add_argument("--num_holes", type=int, default=45)
    parser.add_argument("--num_episodes", type=int, default=15000)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--epsilon_min", type=float, default=0.05)
    parser.add_argument("--shaping_coef", type=float, default=0.06,
                        help="He so reward shaping theo khoang cach (0 = tat)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--slippery", action="store_true")
    args = parser.parse_args()

    goal = parse_goal(args.goal, args.size)
    desc = generate_map(args.size, goal, args.num_holes, args.seed)
    if not is_solvable(desc):
        raise ValueError("Ban do khong co duong di!")

    span = max(1, int(args.num_episodes * 0.7))
    epsilon_decay = (args.epsilon_min / args.epsilon) ** (1.0 / span)
    snapshot_every = max(1, args.num_episodes // 30)  # ~30 anh chup

    subtitle = f"map {args.size}x{args.size}, {args.num_holes} holes, goal at center"
    print("=" * 62)
    print("   TRUC QUAN HOA QUA TRINH HOC (Q-Learning vs SARSA)")
    print(f"   {subtitle} | episodes={args.num_episodes} | shaping={args.shaping_coef}")
    print("=" * 62)

    base = dict(desc=desc, slippery=args.slippery, num_episodes=args.num_episodes,
                alpha=args.alpha, gamma=args.gamma, epsilon=args.epsilon,
                epsilon_min=args.epsilon_min, epsilon_decay=epsilon_decay,
                seed=args.seed, shaping_coef=args.shaping_coef,
                snapshot_every=snapshot_every)
    configs = [dict(base, algorithm="q_learning"), dict(base, algorithm="sarsa")]

    print("\nDang huan luyen 2 model song song...")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_one, configs))
    results.sort(key=lambda r: 0 if r["algorithm"] == "q_learning" else 1)
    print(f"Xong sau {time.time() - t0:.1f}s.\n")

    for res in results:
        final = np.mean(res["history"][-1000:]) * 100
        print(f"  {res['algorithm']:11s} | ty le thang cuoi: {final:5.1f}%")

    # 6 moc huan luyen de show tien hoa (co ca luc that bai dau)
    targets = np.linspace(snapshot_every, args.num_episodes, 6).astype(int)
    tag = f"{args.size}x{args.size}"
    plot_evolution(results, desc, targets,
                   f"./plots/evolution_{tag}.png", subtitle)
    plot_process(results, f"./plots/process_{tag}.png", subtitle)


if __name__ == "__main__":
    main()
