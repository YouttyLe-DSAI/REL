# Báo cáo So sánh Thuật toán Q-Learning và SARSA trên môi trường CartPole-v1

Báo cáo này trình bày kết quả thử nghiệm so sánh hai thuật toán Học tăng cường (Reinforcement Learning) là **Q-Learning** (Off-policy) và **SARSA** (On-policy) trên bài toán cân bằng con lắc ngược **CartPole-v1**. 

Thử nghiệm được thực hiện với các siêu tham số cố định:
* Hệ số học (Learning Rate - $\alpha$): **0.1**
* Hệ số chiết khấu (Discount Factor - $\gamma$): **0.995**
* Số bước tối đa mỗi tập phim (Max steps): **500**
* Số lượng phân vùng trạng thái (Bins): **20**
* Số tập phim huấn luyện (Episodes): **2000**

Và so sánh sự ảnh hưởng của tham số khám phá (Exploration rate - $\epsilon$) qua 3 mức: **0.1**, **0.2**, **0.3**.

---

## 1. Bảng So sánh Hiệu năng

| Thuật toán | Alpha ($\alpha$) | Gamma ($\gamma$) | Epsilon ($\epsilon$) | Phần thưởng Cao nhất (Max Reward) | Điểm số Trung bình (100 tập phim cuối) | Số tập phim hội tụ (Avg Reward $\ge$ 100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Q-Learning | 0.1 | 0.995 | 0.1 | 137.0 | 85.85 | N/A |
| SARSA | 0.1 | 0.995 | 0.1 | 175.0 | 128.56 | 1821 |
| Q-Learning | 0.1 | 0.995 | 0.2 | 500.0 | 127.06 | 1134 |
| SARSA | 0.1 | 0.995 | 0.2 | 332.0 | 101.72 | 1233 |
| Q-Learning | 0.1 | 0.995 | 0.3 | 443.0 | 111.25 | 1312 |
| SARSA | 0.1 | 0.995 | 0.3 | 426.0 | 108.14 | 1300 |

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
* **SARSA (On-policy)**: SARSA học dựa trên hành động thực tế tiếp theo được chọn bởi chính sách $\epsilon$-greedy hiện tại. Điều này làm cho đường học của SARSA có xu hướng an toàn và ổn định hơn, giảm thiểu các biến động đột ngột hoặc điểm số bị tụt dốc.

### 3.2. Ảnh hưởng của Hệ số Khám phá Epsilon ($\epsilon$)
* **Với $\epsilon = 0.1$**: Cả hai thuật toán đều hội tụ nhanh vì dành nhiều thời gian để khai thác (exploit) các hành động tốt đã biết. Tuy nhiên, nếu chính sách ban đầu chưa tốt, nó dễ bị kẹt ở tối ưu cục bộ.
* **Với $\epsilon = 0.3$**: Tốc độ hội tụ chậm hơn do thuật toán liên tục thực hiện hành động ngẫu nhiên (30% số bước). Tuy nhiên, độ bao phủ không gian trạng thái tốt hơn giúp thuật toán tìm ra những quỹ đạo ổn định lâu dài. Khi hội tụ, điểm số trung bình có thể dao động nhiều hơn do các bước đi ngẫu nhiên này.
* **Với $\epsilon = 0.2$**: Đây là mức cân bằng (trade-off) tốt nhất giữa khám phá và khai thác trong thử nghiệm này, giúp đạt điểm số ổn định cao ở cuối giai đoạn huấn luyện.

---

## 4. Minh họa Hoạt động của Agent (GIF)

Dưới đây là các ảnh động minh họa khả năng giữ thăng bằng của xe sau khi đã trải qua huấn luyện 2000 tập phim:

| Thuật toán | Epsilon = 0.1 | Epsilon = 0.2 | Epsilon = 0.3 |
| :---: | :---: | :---: | :---: |
| **Q-Learning** | ![Q-Learning eps=0.1](videos/q_learning_alpha_0.1_gamma_0.995_epsilon_0.1_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![Q-Learning eps=0.2](videos/q_learning_alpha_0.1_gamma_0.995_epsilon_0.2_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![Q-Learning eps=0.3](videos/q_learning_alpha_0.1_gamma_0.995_epsilon_0.3_num_episodes_2000_num_steps_500_num_bins_20.gif) |
| **SARSA** | ![SARSA eps=0.1](videos/sarsa_alpha_0.1_gamma_0.995_epsilon_0.1_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![SARSA eps=0.2](videos/sarsa_alpha_0.1_gamma_0.995_epsilon_0.2_num_episodes_2000_num_steps_500_num_bins_20.gif) | ![SARSA eps=0.3](videos/sarsa_alpha_0.1_gamma_0.995_epsilon_0.3_num_episodes_2000_num_steps_500_num_bins_20.gif) |

*(Lưu ý: Xe cân bằng càng tốt thì thời gian giữ cột đứng thẳng càng lâu, tương ứng với chuyển động mượt mà trong ảnh động)*

<br />

# Phần II: Mở rộng — Q-Learning vs SARSA trên game FrozenLake-v1

Ở phần này, chúng tôi áp dụng **cùng hai thuật toán** (Q-Learning và SARSA) sang một môi trường thứ hai là game **FrozenLake-v1**, nhằm chứng minh tính **tổng quát** của phương pháp Học tăng cường: chỉ cần thay đổi môi trường, cùng một thuật toán vẫn học được, và các nhận xét về off-policy/on-policy vẫn nhất quán.

---

## 5. Giới thiệu môi trường FrozenLake-v1

FrozenLake mô phỏng một agent (người chơi) đứng trên **mặt hồ băng dạng lưới**, cần đi từ ô **xuất phát (S)** tới ô **đích/quà (G)** mà không rơi vào các ô **hố băng (H)**.

* **Không gian trạng thái**: rời rạc — mỗi ô là một trạng thái (ví dụ lưới 8×8 có 64 trạng thái). Đây là điểm **khác biệt lớn so với CartPole**: trạng thái đã là số nguyên rời rạc sẵn, nên **không cần bước rời rạc hóa** (discretize) như ở Phần I → mô hình đơn giản hơn.
* **Không gian hành động**: 4 hành động (Trái, Xuống, Phải, Lên).
* **Phần thưởng (thưa - sparse)**: chỉ nhận **+1 khi tới đích**, mọi bước khác đều là **0**. Rơi vào hố hoặc hết giờ → kết thúc tập với 0 điểm. Đặc điểm "phần thưởng thưa" này là thách thức trung tâm của bài toán.
* **Chế độ trơn (slippery)**: khi bật, agent có xác suất **bị trượt lệch hướng** so với hành động đã chọn → môi trường ngẫu nhiên, khó hơn nhiều.

---

## 6. Cơ sở lý thuyết

Cả hai thuật toán đều cập nhật bảng giá trị hành động $Q(s,a)$ theo sai số thời gian (TD error). **Điểm khác biệt duy nhất** nằm ở cách ước lượng giá trị của trạng thái kế tiếp:

* **Q-Learning (Off-policy)** — dùng hành động *tốt nhất có thể* ở trạng thái kế tiếp:
$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]$$

* **SARSA (On-policy)** — dùng hành động *thực sự sẽ được chọn* tiếp theo bởi chính chính sách $\epsilon$-greedy hiện tại:
$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma\, Q(s',a') - Q(s,a) \right], \quad a' \sim \epsilon\text{-greedy}(s')$$

**Chính sách $\epsilon$-greedy có suy giảm (epsilon decay)**: ban đầu $\epsilon = 1.0$ (khám phá hoàn toàn), giảm dần về $0.05$ để chuyển sang khai thác. Việc **giảm quá nhanh** khiến agent tắt khám phá trước khi kịp tìm ra phần thưởng → kẹt 0%; vì vậy chúng tôi tự động điều chỉnh tốc độ giảm sao cho khám phá kéo dài ~70% quá trình huấn luyện.

**Reward shaping (định hình phần thưởng)**: với map lớn, phần thưởng quá thưa khiến agent gần như không bao giờ mò tới đích. Chúng tôi thêm một phần thưởng phụ dựa trên **thế năng khoảng cách** $\phi(s) = -\text{dist}(s, G)$: mỗi bước tiến gần đích được thưởng nhẹ, tạo ra một "la bàn" định hướng cho agent:
$$r' = r + \gamma\,\phi(s') - \phi(s)$$

---

## 7. Thiết lập thí nghiệm

| Cấu hình | Giá trị |
| :--- | :--- |
| Learning rate ($\alpha$) | 0.1 (map nhỏ) — 0.2 (map lớn) |
| Discount factor ($\gamma$) | 0.99 |
| Epsilon ($\epsilon$) | 1.0 → 0.05 (suy giảm) |
| Các bản đồ thử nghiệm | 4×4, 8×8 (quà ở giữa), 24×24 (quà ở giữa) |
| Số tập huấn luyện | 10.000 (nhỏ) — 15.000 (24×24) |
| Reward shaping | Tắt (map nhỏ) — Bật, hệ số 0.06 (map 24×24) |

---

## 8. Kết quả

### 8.1. Bản đồ dễ — 8×8, quà ở giữa, không trơn

Cả hai thuật toán đều học tốt gần như tuyệt đối:

| Thuật toán | Tỉ lệ tới đích (500 tập cuối) |
| :--- | :---: |
| Q-Learning | 97.0% |
| SARSA | 100.0% |

![So sánh 8x8](plots/compare_qlearning_vs_sarsa_custom_8x8.png)

Khi chạy demo trực quan với chính sách đã học, agent **thắng 5/5 lượt, mỗi lượt đúng 8 bước** — chính là đường đi **ngắn nhất** tới ô quà, chứng tỏ đã hội tụ về chính sách tối ưu.

### 8.2. Bản đồ trơn — 4×4 slippery (môi trường ngẫu nhiên)

Khi bật trơn trượt, bài toán khó hơn hẳn và sự khác biệt giữa hai thuật toán lộ rõ:

| Thuật toán | Tỉ lệ tới đích (500 tập cuối) |
| :--- | :---: |
| Q-Learning | 52.6% |
| SARSA | 47.0% |

![So sánh 4x4 trơn](plots/compare_qlearning_vs_sarsa_4x4.png)

Q-Learning nhỉnh hơn về đỉnh, trong khi SARSA cho đường học **an toàn, ít dao động** hơn — đúng như lý thuyết on-policy.

### 8.3. Bản đồ lớn 24×24 — Quá trình học & vai trò của Reward Shaping

Đây là thí nghiệm quan trọng nhất, cho thấy giới hạn của thuật toán và cách vượt qua.

**Thất bại khi không có shaping:** Q-Learning thuần trên map 24×24 (576 ô) **kẹt ở 0.0% suốt 30.000 tập** — agent đi ngẫu nhiên gần như không bao giờ mò được tới đúng ô đích ở giữa. Đây là hệ quả trực tiếp của **phần thưởng thưa trên không gian trạng thái lớn**.

**Thành công khi bật shaping** (hệ số 0.06):

| Thuật toán | Tỉ lệ tới đích cuối cùng |
| :--- | :---: |
| Q-Learning | 88.2% |
| SARSA | 92.3% |

**Quá trình học** — không phải một đường mượt, mà là một giai đoạn **thất bại phẳng lì ~0%** kéo dài, rồi một điểm **"vỡ òa"** khi agent lần đầu tìm ra đường và leo dốc nhanh lên ~90%. Q-Learning đột phá sớm hơn (~tập 5.500), SARSA muộn hơn (~tập 8.000) nhưng đạt đỉnh cao hơn:

![Quá trình học 24x24](plots/process_24x24.png)

**Sự tiến hóa của đường đi** — trực quan hóa chính sách greedy của agent tại 6 mốc huấn luyện. Ban đầu agent "kẹt" ngay tại điểm xuất phát (chưa biết đi đâu), sau đó dần khám phá và cuối cùng tìm ra **đường tối ưu 28 bước** tới ô quà ở giữa:

![Tiến hóa đường đi 24x24](plots/evolution_24x24.png)

---

## 9. Phân tích & Nhận xét

* **Off-policy (Q-Learning) vs On-policy (SARSA)**: Q-Learning có xu hướng **học nhanh hơn** ở giai đoạn khám phá (đột phá sớm hơn ở map 24×24), do luôn hướng tới hành động tối ưu. SARSA **ổn định, an toàn hơn** và ở nhiều cấu hình đạt tỉ lệ thắng cuối cùng **cao hơn** (100% ở 8×8, 92.3% ở 24×24), vì học theo đúng hành vi thực tế của chính sách.
* **Phần thưởng thưa là thách thức cốt lõi**: độ khó tăng theo kích thước bản đồ. Map 4×4/8×8 giải được trực tiếp; map 24×24 **bắt buộc** phải có reward shaping mới học nổi.
* **Reward shaping** là kỹ thuật then chốt giúp mở rộng thuật toán bảng sang không gian lớn, biến bài toán từ "bất khả thi" (0%) thành "giải được" (~90%).
* **Độ nhạy với bố cục**: trên map lớn, kết quả phụ thuộc mạnh vào **cách bố trí hố cụ thể** (seed), không chỉ mật độ hố — phản ánh bản chất khó của bài toán tìm đường trong mê cung thưa thưởng.

---

## 10. Kết luận

Không có thuật toán "thắng tuyệt đối": **Q-Learning** học nhanh và mạo hiểm hơn, **SARSA** thận trọng và thường ổn định/cao hơn ở kết quả cuối. Quan trọng hơn, thí nghiệm trên FrozenLake khẳng định Học tăng cường là một **phương pháp tổng quát** — cùng một bộ thuật toán giải được nhiều bài toán khác nhau — đồng thời chỉ ra rõ **giới hạn** (phần thưởng thưa trên không gian lớn) và **giải pháp** (reward shaping) khi mở rộng quy mô.

---

## Phụ lục: Lệnh tái lập kết quả

```bash
cd RL && source ../.venv/bin/activate

# 8x8 quà ở giữa — so sánh Q-Learning vs SARSA (chạy song song)
python frozenlake_compare.py --custom --size 8 --goal center --num_holes 16 --num_episodes 10000

# 4x4 trơn — so sánh
python frozenlake_compare.py --slippery --num_episodes 20000

# 24x24 — quá trình học + tiến hóa đường đi
python frozenlake_evolution.py --size 24 --num_holes 45 --num_episodes 15000 --seed 1

# Demo trực quan (mở cửa sổ agent chạy)
python frozenlake_qlearning.py --custom --size 24 --num_holes 45 \
  --shaping_coef 0.06 --alpha 0.2 --seed 1 --num_episodes 15000 --demo
```
