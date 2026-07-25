"""
    @Description: Q-Learning tren moi truong FrozenLake-v1 (game luoi bang tron).
                  Dung lai dung tu tuong Q-Learning cua do an CartPole, nhung
                  trang thai da la so roi rac san nen KHONG can buoc discretize.
    @Note       : Agent hoc duong di tu o Start (S) toi o Goal (G) ma khong roi
                  vao Hole (H). Moi buoc khong tao thuong; toi dich duoc +1.
"""

import argparse
import time
import numpy as np
import gym
import matplotlib.pyplot as plt


# Ky hieu 4 hanh dong cua FrozenLake -> mui ten de in ra chinh sach da hoc
ACTION_ARROWS = {0: "<", 1: "v", 2: ">", 3: "^"}  # 0=Trai 1=Xuong 2=Phai 3=Len

def parse_goal(goal_arg, size):
    """Chuyen tham so --goal thanh toa do (row, col).
       'center' -> chinh giua; hoac dang 'r,c' -> toa do cu the."""
    if goal_arg == "center":
        return size // 2, size // 2
    try:
        r, c = (int(x) for x in goal_arg.split(","))
    except ValueError:
        raise ValueError("--goal phai la 'center' hoac dang 'hang,cot' vi du '3,3'")
    if not (0 <= r < size and 0 <= c < size):
        raise ValueError(f"Toa do qua ({r},{c}) nam ngoai luoi {size}x{size}")
    return r, c


def generate_map(size, goal, num_holes, seed, max_tries=2000):
    """Sinh ban do FrozenLake theo tham so: kich thuoc, vi tri qua, so ho.
       Ho duoc rai ngau nhien nhung LUON dam bao con duong di S -> G (kiem BFS).
    Args:
        size      : canh cua luoi vuong (size x size).
        goal      : toa do (row, col) cua o qua G.
        num_holes : so o ho H muon rai.
        seed      : seed de tai lap lai duoc ban do.
    Returns:
        desc      : danh sach chuoi (moi chuoi la mot hang) cho gym.make(desc=...).
    """
    rng = np.random.default_rng(seed)
    gr, gc = goal
    start = (0, 0)
    if goal == start:
        raise ValueError("O qua khong duoc trung o xuat phat (0,0)")

    # Cac o co the dat ho: tat ca tru S va G
    candidates = [(r, c) for r in range(size) for c in range(size)
                  if (r, c) != start and (r, c) != goal]
    max_holes = len(candidates)
    if num_holes > max_holes:
        raise ValueError(f"Qua nhieu ho: toi da {max_holes} cho luoi {size}x{size}")

    for _ in range(max_tries):
        grid = [["F"] * size for _ in range(size)]
        grid[0][0] = "S"
        grid[gr][gc] = "G"
        chosen = rng.choice(len(candidates), size=num_holes, replace=False)
        for idx in chosen:
            r, c = candidates[idx]
            grid[r][c] = "H"
        desc = ["".join(row) for row in grid]
        if is_solvable(desc):           # chi nhan ban do con duong di
            return desc
    raise RuntimeError("Khong sinh duoc ban do co duong di. Hay giam --num_holes.")


def is_solvable(desc):
    """Kiem tra bang BFS: co duong di tu S toi G ma khong di qua ho khong."""
    nrow, ncol = len(desc), len(desc[0])
    start = goal = None
    for r in range(nrow):
        for c in range(ncol):
            if desc[r][c] == "S":
                start = (r, c)
            elif desc[r][c] == "G":
                goal = (r, c)
    frontier, seen = [start], {start}
    while frontier:
        r, c = frontier.pop()
        if (r, c) == goal:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < nrow and 0 <= nc < ncol and (nr, nc) not in seen \
                    and desc[nr][nc] != "H":
                seen.add((nr, nc))
                frontier.append((nr, nc))
    return False


def _distance_potential(env, shaping_coef):
    """Tao ham the nang phi(s) = -khoang_cach_toi_qua (dung cho reward shaping).
       Tra ve mang phi[s] cho moi trang thai s. Neu shaping_coef=0 -> toan 0."""
    desc = env.unwrapped.desc.astype(str)
    nrow, ncol = desc.shape
    gr = gc = 0
    for r in range(nrow):
        for c in range(ncol):
            if desc[r, c] == "G":
                gr, gc = r, c
    phi = np.zeros(nrow * ncol)
    if shaping_coef != 0:
        for s in range(nrow * ncol):
            r, c = divmod(s, ncol)
            phi[s] = -shaping_coef * (abs(r - gr) + abs(c - gc))  # cang gan qua cang cao
    return phi


def train(env, num_episodes, alpha, gamma, epsilon, epsilon_min, epsilon_decay,
          seed, algorithm="q_learning", verbose=True, shaping_coef=0.0,
          snapshot_every=0):
    """Huan luyen Q-Learning hoac SARSA. Tra ve (q_table, success_history[, snapshots]).

    Khac biet cot loi giua 2 thuat toan nam o cach tinh gia tri muc tieu (TD target):
      * Q-Learning (off-policy): dung gia tri hanh dong TOT NHAT o trang thai ke tiep
                                 -> gamma * max_a' Q(s', a')
      * SARSA     (on-policy) : dung gia tri hanh dong THUC SU se chon tiep theo
                                 -> gamma * Q(s', a')  voi a' lay tu epsilon-greedy

    shaping_coef > 0 : bat "reward shaping" theo khoang cach -> moi buoc tien gan qua
                       duoc thuong nhe. Giup map lon (vd 24x24) hoc duoc thay vi ket 0%.
    snapshot_every   : neu > 0, luu ban sao q_table sau moi 'snapshot_every' tap
                       (de ve qua trinh tien hoa cua chinh sach).
    """
    np.random.seed(seed)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    env.action_space.seed(seed)  # tai lap duoc hanh dong ngau nhien

    q_table = np.zeros((n_states, n_actions))
    success_history = []  # 1 neu toi dich, 0 neu roi ho / het gio
    snapshots = []        # danh sach (episode, q_table copy) neu bat snapshot
    phi = _distance_potential(env, shaping_coef)  # the nang cho reward shaping

    def epsilon_greedy(state):
        """Chon hanh dong: kham pha (ngau nhien) hoac khai thac (tot nhat da biet)."""
        if np.random.rand() < epsilon:
            return env.action_space.sample()
        return int(np.argmax(q_table[state]))

    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed + episode)
        action = epsilon_greedy(state)   # SARSA can biet truoc hanh dong dau
        done = False
        reached_goal = 0

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_action = epsilon_greedy(next_state)  # hanh dong on-policy ke tiep

            # Reward shaping: thuong them cho viec tien lai gan qua (chi khi chua ket thuc)
            shaped = reward
            if not done:
                shaped += gamma * phi[next_state] - phi[state]

            # --- Diem khac nhau duy nhat giua Q-Learning va SARSA ---
            if algorithm == "q_learning":
                td_target = shaped + gamma * np.max(q_table[next_state]) * (not done)
            else:  # sarsa (on-policy, dung dung chuan)
                td_target = shaped + gamma * q_table[next_state, next_action] * (not done)

            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state, action = next_state, next_action
            if terminated and reward > 0:
                reached_goal = 1

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        success_history.append(reached_goal)

        if snapshot_every and (episode + 1) % snapshot_every == 0:
            snapshots.append((episode + 1, q_table.copy()))

        if verbose and (episode + 1) % 500 == 0:
            recent = np.mean(success_history[-500:]) * 100
            print(f"[{algorithm}] Episode {episode + 1}/{num_episodes} | "
                  f"Ty le toi dich 500 tap gan nhat: {recent:.1f}% | epsilon={epsilon:.3f}")

    if snapshot_every:
        return q_table, success_history, snapshots
    return q_table, success_history


def print_policy(q_table, env):
    """In chinh sach da hoc duoi dang luoi mui ten -> rat truc quan cho bao cao."""
    desc = env.unwrapped.desc.astype(str)          # ban do goc: S F H G
    nrow, ncol = desc.shape
    print("\n--- Chinh sach da hoc (huong di toi uu tai moi o) ---")
    for r in range(nrow):
        row = ""
        for c in range(ncol):
            cell = desc[r, c]
            s = r * ncol + c
            if cell == "H":
                row += " H "                        # ho bang -> khong di
            elif cell == "G":
                row += " G "                        # dich
            else:
                row += f" {ACTION_ARROWS[int(np.argmax(q_table[s]))]} "
        print(row)
    print("(< Trai  v Xuong  > Phai  ^ Len   H=Ho  G=Dich)\n")


def plot_success(success_history, window, path):
    """Ve ty le toi dich trung binh truot (learning curve)."""
    hist = np.array(success_history)
    avg = np.convolve(hist, np.ones(window) / window, mode="valid")
    plt.figure()
    plt.plot(avg)
    plt.xlabel("Episode")
    plt.ylabel(f"Ty le toi dich (trung binh {window} tap)")
    plt.title("Learning curve - Q-Learning tren FrozenLake")
    plt.grid(True, alpha=0.3)
    plt.savefig(path)
    print(f"Da luu bieu do: {path}")


def make_env(desc, map_name, is_slippery, render_mode=None):
    """Tao moi truong FrozenLake: dung ban do sinh dong (desc) hoac map co san."""
    if desc is not None:
        # Cho phep nhieu buoc hon o luoi lon -> agent co co hoi mo toi qua
        max_steps = max(100, len(desc) * len(desc) * 2)
        return gym.make("FrozenLake-v1", desc=desc, is_slippery=is_slippery,
                        max_episode_steps=max_steps, render_mode=render_mode)
    return gym.make("FrozenLake-v1", map_name=map_name,
                    is_slippery=is_slippery, render_mode=render_mode)


def demo(q_table, desc, map_name, is_slippery, episodes=5, delay=0.4):
    """Mo cua so truc quan cho agent choi bang chinh sach da hoc (greedy)."""
    env = make_env(desc, map_name, is_slippery, render_mode="human")
    print("\n--- DEMO TRUC QUAN: agent tu di toi dich ---")
    wins = 0
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        steps = 0
        while not done:
            env.render()
            time.sleep(delay)
            action = int(np.argmax(q_table[state]))   # khai thac hoan toan
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        result = "TOI DICH!" if reward > 0 else "roi ho / het gio"
        wins += int(reward > 0)
        print(f"  Tap {ep + 1}/{episodes}: {result} ({steps} buoc)")
        time.sleep(0.8)
    print(f"Ket qua demo: thang {wins}/{episodes} tap.")
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Q-Learning / SARSA tren FrozenLake-v1")
    parser.add_argument("--algorithm", type=str, default="q_learning",
                        choices=["q_learning", "sarsa"], help="Thuat toan hoc")
    parser.add_argument("--map_name", type=str, default="4x4", choices=["4x4", "8x8"])
    parser.add_argument("--slippery", action="store_true",
                        help="Bat mat bang tron (kho hon: agent co the truot lech huong)")
    parser.add_argument("--num_episodes", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.1, help="Toc do hoc")
    parser.add_argument("--gamma", type=float, default=0.99, help="He so chiet khau")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Ty le kham pha ban dau")
    parser.add_argument("--epsilon_min", type=float, default=0.05)
    parser.add_argument("--epsilon_decay", type=float, default=None,
                        help="Neu bo trong -> tu dong tinh de kham pha keo dai ~70%% qua trinh train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo", action="store_true", help="Mo cua so demo sau khi train")
    # --- Cac tham so cho ban do tuy chinh (bat bang --custom) ---
    parser.add_argument("--custom", action="store_true",
                        help="Sinh ban do tuy chinh theo --size, --goal, --num_holes")
    parser.add_argument("--size", type=int, default=8,
                        help="Canh luoi vuong (chi dung voi --custom). Vi du 5, 8, 10")
    parser.add_argument("--goal", type=str, default="center",
                        help="Vi tri qua: 'center' hoac 'hang,cot' vi du '3,3' (voi --custom)")
    parser.add_argument("--num_holes", type=int, default=None,
                        help="So o ho. Bo trong -> tu tinh ~25%% so o (voi --custom)")
    parser.add_argument("--shaping_coef", type=float, default=0.0,
                        help="Reward shaping theo khoang cach (>0 giup map lon hoc duoc)")
    args = parser.parse_args()

    # Neu bat --custom: sinh ban do theo tham so va kiem tra co duong di
    desc = None
    if args.custom:
        goal = parse_goal(args.goal, args.size)
        if args.num_holes is None:
            args.num_holes = int(args.size * args.size * 0.25)  # mac dinh ~25% la ho
        desc = generate_map(args.size, goal, args.num_holes, args.seed)

        # CANH BAO: map lon + phan thuong thua -> gan nhu chac chan ket 0% neu
        # khong bat reward shaping. Nhac nguoi dung tranh bay hay gap.
        if args.size >= 15 and args.shaping_coef == 0.0:
            print("!" * 60)
            print(f"  CANH BAO: map {args.size}x{args.size} rat lon nhung shaping_coef=0.")
            print("  Q-Learning thuan gan nhu se KET 0%% (phan thuong qua thua).")
            print("  Hay them:  --shaping_coef 0.06   de agent hoc duoc.")
            print("!" * 60)

    # Tu dong tinh toc do giam epsilon: dam bao KHONG tat kham pha qua som.
    # Muc tieu: epsilon giam tu gia tri dau ve epsilon_min sau ~70% so tap.
    # Day chinh la cach tranh bay "ket 0%%" tren map kho / slippery.
    if args.epsilon_decay is None:
        explore_span = max(1, int(args.num_episodes * 0.7))
        args.epsilon_decay = (args.epsilon_min / args.epsilon) ** (1.0 / explore_span)

    map_label = f"custom_{args.size}x{args.size}" if args.custom else args.map_name
    print("=" * 60)
    print(f"   {args.algorithm.upper()} tren FrozenLake-v1  (game luoi bang tron)")
    print(f"   Map: {map_label} | Slippery: {args.slippery} | "
          f"Episodes: {args.num_episodes}")
    if args.custom:
        print(f"   Qua tai: {args.goal} | So ho: {args.num_holes}")
        print("   " + "\n   ".join(desc))   # in ban do vua sinh
    print("=" * 60)

    env = make_env(desc, args.map_name, args.slippery)

    q_table, history = train(env, args.num_episodes, args.alpha, args.gamma,
                             args.epsilon, args.epsilon_min, args.epsilon_decay,
                             args.seed, algorithm=args.algorithm,
                             shaping_coef=args.shaping_coef)

    final = np.mean(history[-500:]) * 100
    print(f"\nTy le toi dich cuoi cung (500 tap cuoi): {final:.1f}%")

    print_policy(q_table, env)
    plot_success(history, window=100,
                 path=f"./plots/frozenlake_{args.algorithm}_{map_label}.png")
    env.close()

    if args.demo:
        demo(q_table, desc, args.map_name, args.slippery)


if __name__ == "__main__":
    main()
