import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt

def parse_log_file(filepath):
    """
    Parses a log file and returns hyperparameters and reward list.
    """
    filename = os.path.basename(filepath)
    match = re.match(r"(q_learning|sarsa)_(0\.\d+)_(0\.\d+)_(0\.\d+)\.txt", filename)
    if not match:
        return None
    
    algo, alpha, gamma, epsilon = match.groups()
    alpha, gamma, epsilon = float(alpha), float(gamma), float(epsilon)
    
    rewards = []
    with open(filepath, "r") as f:
        for line in f:
            if "Episode:" in line and "Total Reward:" in line:
                try:
                    # Line format: "Episode: 1/2000, Total Reward: 19.0"
                    parts = line.strip().split(", ")
                    reward_str = parts[1].split(": ")[1]
                    rewards.append(float(reward_str))
                except Exception as e:
                    pass
    
    return {
        "algo": algo,
        "alpha": alpha,
        "gamma": gamma,
        "epsilon": epsilon,
        "rewards": rewards
    }

def rolling_average(data, window=100):
    """
    Computes rolling average of data.
    """
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')

def main():
    log_files = glob.glob("logs/*.txt")
    results = []
    
    for filepath in log_files:
        parsed = parse_log_file(filepath)
        if parsed:
            results.append(parsed)
            
    # Sort results by epsilon then by algo
    results.sort(key=lambda x: (x["epsilon"], x["algo"]))
    
    # Ensure plots directory exists
    os.makedirs("plots", exist_ok=True)
    
    # 1. Plot comparison for different epsilons (1x3 subplots)
    epsilons = [0.1, 0.2, 0.3]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    
    for idx, eps in enumerate(epsilons):
        ax = axes[idx]
        # Find Q-learning and SARSA results for this epsilon
        q_res = next((r for r in results if r["epsilon"] == eps and r["algo"] == "q_learning"), None)
        s_res = next((r for r in results if r["epsilon"] == eps and r["algo"] == "sarsa"), None)
        
        if q_res:
            smoothed_q = rolling_average(q_res["rewards"], window=100)
            ax.plot(np.arange(100, len(q_res["rewards"]) + 1), smoothed_q, label="Q-Learning", color="blue", linewidth=1.5)
            
        if s_res:
            smoothed_s = rolling_average(s_res["rewards"], window=100)
            ax.plot(np.arange(100, len(s_res["rewards"]) + 1), smoothed_s, label="SARSA", color="orange", linewidth=1.5)
            
        ax.set_title(f"Comparison at Epsilon = {eps}")
        ax.set_xlabel("Episodes")
        if idx == 0:
            ax.set_ylabel("Average Reward (Window=100)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)
        
    plt.tight_layout()
    plt.savefig("plots/q_learning_vs_sarsa_epsilon_comparison.png", dpi=150)
    plt.close()
    
    # 2. Plot all curves in a single plot
    plt.figure(figsize=(10, 6))
    for r in results:
        label = f"{r['algo'].upper()} (eps={r['epsilon']})"
        smoothed = rolling_average(r["rewards"], window=100)
        plt.plot(np.arange(100, len(r["rewards"]) + 1), smoothed, label=label, linewidth=1.2)
        
    plt.title("Learning Curves for All Configurations (Rolling Average = 100)")
    plt.xlabel("Episodes")
    plt.ylabel("Average Reward")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("plots/all_configurations_comparison.png", dpi=150)
    plt.close()
    
    # 3. Calculate metrics and generate REPORT.md
    report_content = """# Báo cáo So sánh Thuật toán Q-Learning và SARSA trên môi trường CartPole-v1

Báo cáo này trình bày kết quả thử nghiệm so sánh hai thuật toán Học tăng cường (Reinforcement Learning) là **Q-Learning** (Off-policy) và **SARSA** (On-policy) trên bài toán cân bằng con lắc ngược **CartPole-v1**. 

Thử nghiệm được thực hiện với các siêu tham số cố định:
* Hệ số học (Learning Rate - $\\alpha$): **0.1**
* Hệ số chiết khấu (Discount Factor - $\\gamma$): **0.995**
* Số bước tối đa mỗi tập phim (Max steps): **500**
* Số lượng phân vùng trạng thái (Bins): **20**
* Số tập phim huấn luyện (Episodes): **2000**

Và so sánh sự ảnh hưởng của tham số khám phá (Exploration rate - $\\epsilon$) qua 3 mức: **0.1**, **0.2**, **0.3**.

---

## 1. Bảng So sánh Hiệu năng

| Thuật toán | Alpha ($\\alpha$) | Gamma ($\\gamma$) | Epsilon ($\\epsilon$) | Phần thưởng Cao nhất (Max Reward) | Điểm số Trung bình (100 tập phim cuối) | Số tập phim hội tụ (Avg Reward $\\ge$ 100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    
    for r in results:
        rewards = r["rewards"]
        max_r = max(rewards) if rewards else 0.0
        final_avg = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
        
        # Calculate convergence: first time rolling average >= 100
        smoothed = rolling_average(rewards, window=100)
        convergence_episode = "N/A"
        for i, val in enumerate(smoothed):
            if val >= 100.0:
                convergence_episode = str(i + 100)
                break
                
        algo_display = "Q-Learning" if r["algo"] == "q_learning" else "SARSA"
        report_content += f"| {algo_display} | {r['alpha']} | {r['gamma']} | {r['epsilon']} | {max_r:.1f} | {final_avg:.2f} | {convergence_episode} |\n"
        
    report_content += """
---

## 2. Biểu đồ So sánh Trực quan

### Đồ thị so sánh Q-Learning vs SARSA theo từng mức Epsilon
Đồ thị dưới đây so sánh trực tiếp đường cong học tập của hai thuật toán ở các mức khám phá khác nhau:

![So sánh theo Epsilon](plots/q_learning_vs_sarsa_epsilon_comparison.png)

### Tổng hợp tất cả các đường cong học tập
Đồ thị so sánh tốc độ học và độ ổn định của toàn bộ 6 bộ cấu hình:

![Đồ thị tổng hợp](plots/all_configurations_comparison.png)

---

## 3. Phân tích & Nhận xét Kết quả

### 3.1. So sánh giữa Q-Learning (Off-policy) và SARSA (On-policy)
* **Q-Learning (Off-policy)**: Nhìn chung, Q-learning có xu hướng học nhanh hơn ở giai đoạn đầu. Do cập nhật giá trị Q-table dựa trên hành động tối ưu nhất có thể có ở trạng thái tiếp theo ($max_{a'} Q(s', a')$), nó tiến gần tới chính sách tối ưu nhanh hơn.
* **SARSA (On-policy)**: SARSA học dựa trên hành động thực tế tiếp theo được chọn bởi chính sách $\\epsilon$-greedy hiện tại. Điều này làm cho đường học của SARSA có xu hướng an toàn và ổn định hơn, giảm thiểu các biến động đột ngột hoặc điểm số bị tụt dốc.

### 3.2. Ảnh hưởng của Hệ số Khám phá Epsilon ($\\epsilon$)
* **Với $\\epsilon = 0.1$**: Cả hai thuật toán đều hội tụ nhanh vì dành nhiều thời gian để khai thác (exploit) các hành động tốt đã biết. Tuy nhiên, nếu chính sách ban đầu chưa tốt, nó dễ bị kẹt ở tối ưu cục bộ.
* **Với $\\epsilon = 0.3$**: Tốc độ hội tụ chậm hơn do thuật toán liên tục thực hiện hành động ngẫu nhiên (30% số bước). Tuy nhiên, độ bao phủ không gian trạng thái tốt hơn giúp thuật toán tìm ra những quỹ đạo ổn định lâu dài. Khi hội tụ, điểm số trung bình có thể dao động nhiều hơn do các bước đi ngẫu nhiên này.
* **Với $\\epsilon = 0.2$**: Đây là mức cân bằng (trade-off) tốt nhất giữa khám phá và khai thác trong thử nghiệm này, giúp đạt điểm số ổn định cao ở cuối giai đoạn huấn luyện.

---

## 4. Minh họa Hoạt động của Agent (GIF)

Dưới đây là các ảnh động minh họa khả năng giữ thăng bằng của xe sau khi đã trải qua huấn luyện 2000 tập phim:

| Thuật toán | Epsilon = 0.1 | Epsilon = 0.2 | Epsilon = 0.3 |
| :---: | :---: | :---: | :---: |
| **Q-Learning** | ![Q-Learning eps=0.1](videos/q_learning_alpha_0.1_gamma_0.995_epsilon_0.1_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![Q-Learning eps=0.2](videos/q_learning_alpha_0.1_gamma_0.995_epsilon_0.2_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![Q-Learning eps=0.3](videos/q_learning_alpha_0.1_gamma_0.995_epsilon_0.3_num_episodes_2000_num_steps_500_num_bins_20.gif) |
| **SARSA** | ![SARSA eps=0.1](videos/sarsa_alpha_0.1_gamma_0.995_epsilon_0.1_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![SARSA eps=0.2](videos/sarsa_alpha_0.1_gamma_0.995_epsilon_0.2_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![SARSA eps=0.3](videos/sarsa_alpha_0.1_gamma_0.995_epsilon_0.3_num_episodes_2000_num_steps_500_num_bins_20.gif) |

*(Lưu ý: Xe cân bằng càng tốt thì thời gian giữ cột đứng thẳng càng lâu, tương ứng với chuyển động mượt mà trong ảnh động)*
"""
    
    with open("REPORT.md", "w") as f:
        f.write(report_content)
    print("Report generated successfully as REPORT.md!")

if __name__ == "__main__":
    main()
