"""
    @Description: So sanh Q-Learning vs SARSA tren cung mot ban do FrozenLake.
                  Chay HAI model SONG SONG (da tien trinh) roi ve bieu do so sanh:
                    1) Learning curve chong nhau (toc do hoc)
                    2) Bieu do cot ty le thang cuoi cung
                  Dung cho phan "So sanh model" trong bao cao.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib
matplotlib.use("Agg")            # khong can man hinh -> chi luu file anh
import matplotlib.pyplot as plt

from frozenlake_qlearning import (
    train, make_env, generate_map, parse_goal, is_solvable, ACTION_ARROWS,
)


def run_one(cfg):
    """Ham chay trong MOT tien trinh rieng: huan luyen 1 thuat toan roi tra ket qua.
       (Moi tien trinh tu tao env vi env khong the truyen qua process.)"""
    env = make_env(cfg["desc"], cfg["map_name"], cfg["slippery"])
    t0 = time.time()
    q_table, history = train(
        env, cfg["num_episodes"], cfg["alpha"], cfg["gamma"], cfg["epsilon"],
        cfg["epsilon_min"], cfg["epsilon_decay"], cfg["seed"],
        algorithm=cfg["algorithm"], verbose=False,
        shaping_coef=cfg["shaping_coef"],
    )
    env.close()
    return {
        "algorithm": cfg["algorithm"],
        "q_table": q_table,
        "history": history,
        "elapsed": time.time() - t0,
    }


def moving_average(x, w):
    return np.convolve(np.asarray(x), np.ones(w) / w, mode="valid")


def print_policy_from_desc(q_table, desc, title):
    """In luoi mui ten chinh sach da hoc, dua tren ban do desc."""
    nrow, ncol = len(desc), len(desc[0])
    print(f"\n--- Chinh sach [{title}] ---")
    for r in range(nrow):
        row = ""
        for c in range(ncol):
            cell = desc[r][c]
            s = r * ncol + c
            if cell == "H":
                row += " H "
            elif cell == "G":
                row += " G "
            else:
                row += f" {ACTION_ARROWS[int(np.argmax(q_table[s]))]} "
        print(row)


def plot_comparison(results, window, num_episodes, out_path, subtitle):
    """Ve 2 bieu do canh nhau: learning curve + bar chart ty le thang."""
    colors = {"q_learning": "#2563eb", "sarsa": "#dc2626"}
    labels = {"q_learning": "Q-Learning (off-policy)", "sarsa": "SARSA (on-policy)"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # (1) Learning curve chong nhau
    for res in results:
        algo = res["algorithm"]
        avg = moving_average(res["history"], window) * 100
        ax1.plot(np.arange(len(avg)), avg, label=labels[algo],
                 color=colors[algo], linewidth=1.8)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel(f"Success rate (%) - moving avg {window} eps")
    ax1.set_title("Learning speed: Q-Learning vs SARSA")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-2, 102)

    # (2) Bar chart ty le thang 500 tap cuoi
    algos = [res["algorithm"] for res in results]
    finals = [np.mean(res["history"][-500:]) * 100 for res in results]
    bars = ax2.bar([labels[a] for a in algos], finals,
                   color=[colors[a] for a in algos])
    for bar, val in zip(bars, finals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1,
                 f"{val:.1f}%", ha="center", va="bottom", fontweight="bold")
    ax2.set_ylabel("Success rate (%) - last 500 eps")
    ax2.set_title("Final performance")
    ax2.set_ylim(0, 105)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Q-Learning vs SARSA on FrozenLake  ({subtitle})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=110)
    print(f"\nDa luu bieu do so sanh: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="So sanh Q-Learning vs SARSA (chay song song) tren FrozenLake")
    parser.add_argument("--map_name", type=str, default="4x4", choices=["4x4", "8x8"])
    parser.add_argument("--num_episodes", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--epsilon_min", type=float, default=0.05)
    parser.add_argument("--epsilon_decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slippery", action="store_true")
    parser.add_argument("--custom", action="store_true",
                        help="Sinh ban do tuy chinh theo --size, --goal, --num_holes")
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--goal", type=str, default="center")
    parser.add_argument("--num_holes", type=int, default=None)
    parser.add_argument("--shaping_coef", type=float, default=0.0,
                        help="Reward shaping theo khoang cach (>0 giup map lon hoc duoc)")
    parser.add_argument("--window", type=int, default=100, help="Cua so trung binh truot")
    args = parser.parse_args()

    # Sinh ban do CHUNG cho ca 2 thuat toan (de so sanh cong bang)
    desc = None
    map_label = args.map_name
    if args.custom:
        goal = parse_goal(args.goal, args.size)
        if args.num_holes is None:
            args.num_holes = int(args.size * args.size * 0.25)
        desc = generate_map(args.size, goal, args.num_holes, args.seed)
        map_label = f"custom_{args.size}x{args.size}"
        if not is_solvable(desc):
            raise ValueError("Ban do khong co duong di!")

    if args.epsilon_decay is None:
        span = max(1, int(args.num_episodes * 0.7))
        args.epsilon_decay = (args.epsilon_min / args.epsilon) ** (1.0 / span)

    subtitle = f"map={map_label}, slippery={args.slippery}, episodes={args.num_episodes}"
    print("=" * 62)
    print("   SO SANH Q-LEARNING vs SARSA (chay song song)")
    print(f"   {subtitle}")
    if desc is not None:
        print("   " + "\n   ".join(desc))
    print("=" * 62)

    # Cau hinh chung cho 2 tien trinh, chi khac ten thuat toan
    base = {k: getattr(args, k) for k in
            ("map_name", "slippery", "num_episodes", "alpha", "gamma",
             "epsilon", "epsilon_min", "epsilon_decay", "seed", "shaping_coef")}
    base["desc"] = desc
    configs = [dict(base, algorithm="q_learning"),
               dict(base, algorithm="sarsa")]

    # --- Chay 2 model SONG SONG ---
    print("\nDang huan luyen 2 model song song...")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_one, configs))
    print(f"Xong sau {time.time() - t0:.1f}s (chay song song).")

    # Sap xep de q_learning luon dung truoc cho nhat quan mau sac
    results.sort(key=lambda r: 0 if r["algorithm"] == "q_learning" else 1)

    for res in results:
        final = np.mean(res["history"][-500:]) * 100
        print(f"  {res['algorithm']:11s} | ty le thang cuoi: {final:5.1f}% "
              f"| thoi gian train: {res['elapsed']:.1f}s")
        if desc is not None:
            print_policy_from_desc(res["q_table"], desc, res["algorithm"])

    out = f"./plots/compare_qlearning_vs_sarsa_{map_label}.png"
    plot_comparison(results, args.window, args.num_episodes, out, subtitle)


if __name__ == "__main__":
    main()
