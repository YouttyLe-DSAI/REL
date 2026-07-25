# Script thuyết trình — Q-Learning vs SARSA

*Lời nói cho từng slide (văn nói tự nhiên, không đọc nguyên bullet). Tổng thời lượng ước tính: **9–11 phút** cho 16 slide. Câu in nghiêng là gợi ý thao tác/ngữ điệu.*

---

## Slide 1 — Trang bìa
*(Đứng thẳng, nhìn xuống khán giả, mỉm cười)*

"Em xin chào thầy/cô và các bạn. Em là Lê Minh Tuấn, mã số sinh viên SE184475. Hôm nay em xin trình bày báo cáo: **Học tăng cường trong thực hành — So sánh Q-Learning và SARSA**, qua hai bài toán CartPole và FrozenLake. Em xin phép bắt đầu ạ."

---

## Slide 2 — Hôm nay chúng ta cùng tìm hiểu

"Bài trình bày hôm nay trả lời bốn câu hỏi: Học tăng cường là gì; hai thuật toán Q-Learning và SARSA khác nhau ở đâu; vì sao cùng một cặp thuật toán lại hợp với trò chơi này mà không hợp với trò chơi kia; và cuối cùng là nhìn kết quả thật để rút ra bài học.

Mục tiêu của em không chỉ là cho thấy con số, mà để mọi người hiểu được **trực giác đằng sau**, chứ không chỉ công thức."

---

## Slide 3 — Học tăng cường là gì?

"Trước hết, **Học tăng cường** là gì? Định nghĩa ngắn gọn: có một **agent** — tác nhân — tương tác với một **môi trường**. Ở mỗi bước, agent chọn một **hành động**, rồi nhận lại một **trạng thái mới** và một **phần thưởng**.

Mục tiêu của agent là chọn hành động sao cho **tổng phần thưởng** đạt lớn nhất theo thời gian.

Điểm quan trọng cần phân biệt với học có giám sát: agent ở đây **tự học** từ tín hiệu thưởng/phạt. Nó không được lập trình sẵn luật chơi, và cũng không có ai đưa ra 'đáp án đúng' để nó bắt chước. Vòng lặp hành động — nhận thưởng — học cứ lặp lại hàng nghìn lần cho tới khi agent tự rút ra được chính sách tốt."

---

## Slide 4 — Q-Learning vs SARSA: khác nhau ở một điều duy nhất

*(Slide lý thuyết quan trọng nhất — nói chậm)*

"Cả hai thuật toán đều học một bảng giá trị $Q(s,a)$, thể hiện 'hành động này ở trạng thái này tốt cỡ nào'. Và cả hai đều cập nhật bảng đó theo cùng một công thức sai số thời gian.

Khác biệt **duy nhất** nằm ở cách chúng ước lượng giá trị của trạng thái kế tiếp:

**Q-Learning** dùng giá trị của hành động **tốt nhất có thể** ở trạng thái sau — tức toán tử `max`. Nó giả định rằng từ giờ trở đi agent sẽ luôn hành động tối ưu. Vì mục tiêu học không phụ thuộc vào việc agent đang thật sự làm gì, nó được gọi là **off-policy**.

**SARSA** thì dùng giá trị của hành động mà agent **thực sự sẽ chọn tiếp theo** — kể cả khi hành động đó là một bước khám phá ngẫu nhiên. Vì mục tiêu học bám sát đúng hành vi thực tế, nó là **on-policy**.

Chỉ một chữ khác nhau trong công thức — `max` so với giá trị hành động đã lấy mẫu — nhưng hệ quả về hành vi lại rất khác. Phần tiếp theo sẽ nói rõ hệ quả đó là gì."

---

## Slide 5 — Hệ quả: vì sao off-policy "mạo hiểm", on-policy "an toàn"?

"Vì Q-Learning học chính sách **tham lam tối ưu**, nó coi như agent lúc nào cũng thực thi hoàn hảo. Hệ quả là trong môi trường có tính ngẫu nhiên, Q-Learning có thể chọn con đường tối ưu về mặt lý thuyết nhưng lại **đi sát vùng rủi ro** — vì nó không tính đến khả năng agent bị trượt, đi lệch hướng.

SARSA thì ngược lại: nó học đúng chính sách **đang thực sự chạy**, bao gồm cả những bước khám phá ngẫu nhiên. Vì có tính cả rủi ro đi lệch vào giá trị ước lượng, SARSA có xu hướng **ưu tiên con đường an toàn hơn**, dù có thể không phải đường ngắn nhất.

Sự khác biệt này thể hiện rõ nhất ở môi trường có tính ngẫu nhiên — ví dụ FrozenLake ở chế độ trơn trượt. Con số cụ thể em sẽ trình bày ở phần kết quả."

---

## Slide 6 — Hai kỹ thuật quan trọng khi huấn luyện

"Khi cài đặt, em dùng hai kỹ thuật quan trọng.

Thứ nhất là chính sách **epsilon-greedy**, để cân bằng giữa khám phá và khai thác: với xác suất epsilon, agent chọn hành động ngẫu nhiên để khám phá; còn lại thì chọn hành động tốt nhất đã biết để khai thác. Epsilon được cho **giảm dần** từ 1.0 xuống 0.05 — giai đoạn đầu ưu tiên khám phá để thu thập thông tin, giai đoạn sau ưu tiên khai thác để tối ưu hành vi.

Thứ hai là **reward shaping** — định hình phần thưởng. Trên bản đồ lớn, phần thưởng rất thưa vì chỉ được cộng điểm khi tới đích. Em cộng thêm một phần thưởng nhỏ mỗi khi agent tiến gần đích hơn. Nhờ vậy, agent có tín hiệu học ở **mọi bước**, thay vì phải chờ đến khi ngẫu nhiên chạm đích mới biết mình đi đúng hướng — đây là điều kiện bắt buộc để học được trên map lớn."

---

## Slide 7 — Hai "sân chơi" để thử nghiệm

"Em thử nghiệm trên hai môi trường có đặc tính trái ngược nhau.

Bên trái là **CartPole** — giữ một cây gậy thăng bằng trên xe trượt. Trạng thái ở đây là 4 giá trị số thực **liên tục** — vị trí, vận tốc, góc nghiêng, tốc độ góc — nên em phải rời rạc hóa thành 20 khoảng mỗi chiều mới dùng được bảng Q. Phần thưởng thì dày: cứ mỗi bước còn giữ được thăng bằng là cộng $+1$.

Bên phải là **FrozenLake** — agent đi từ ô xuất phát tới ô quà, tránh các hố băng. Trạng thái ở đây rời rạc sẵn — không cần rời rạc hóa. Nhưng phần thưởng rất thưa: chỉ nhận $+1$ khi tới đúng đích, còn lại là 0."

---

## Slide 8 — Bài học then chốt: "sân chơi" quyết định độ khó

"Bảng này tóm tắt sự khác biệt giữa hai môi trường theo ba trục: mật độ thưởng, cách biểu diễn trạng thái, và tính ngẫu nhiên.

CartPole có thưởng dày, trạng thái liên tục phải rời rạc hóa, và gần như tất định. Thách thức chính của nó là **biểu diễn trạng thái** sao cho hợp lý.

FrozenLake có thưởng thưa, trạng thái rời rạc sẵn, và khi bật chế độ trơn trượt thì rất ngẫu nhiên. Thách thức chính của nó là **khám phá** — vì thưởng thưa nên agent khó tình cờ tìm ra tín hiệu học.

Điều này dẫn tới một ý quan trọng: **cùng một cặp thuật toán, nhưng khó ở những chỗ khác nhau** trên hai môi trường. Đây chính là lý do vì sao kết quả thực nghiệm ở phần sau lại khác biệt rõ rệt giữa hai bài toán."

---

## Slide 9 — CartPole: thưởng dày ⇒ Q-Learning tỏa sáng

"Kết quả đầu tiên, trên CartPole. Nhìn bảng và biểu đồ, epsilon bằng 0.2 là điểm cân bằng tốt nhất: Q-Learning đạt phần thưởng tối đa 500 điểm và hội tụ sớm nhất, chỉ sau 1134 tập.

Khi epsilon quá nhỏ — 0.1 — agent dễ kẹt ở tối ưu cục bộ vì khám phá không đủ. Khi epsilon quá lớn — 0.3 — quá trình học dao động mạnh vì đi ngẫu nhiên quá nhiều.

Vì sao Q-Learning làm tốt hơn ở đây? Vì thưởng có ở **mọi bước**, nên cách học tham lam, mạo hiểm của Q-Learning phát huy đúng thế mạnh — nó không cần phải thận trọng vì môi trường gần như tất định."

---

## Slide 10 — FrozenLake 8×8 (dễ): cả hai đều học được

"Chuyển sang FrozenLake, bản đồ 8×8 không trơn trượt — đây là cấu hình dễ. Cả hai thuật toán đều học rất tốt: Q-Learning đạt 97%, SARSA đạt 100%.

Khi em chạy demo trực quan, agent thắng cả 5 trên 5 lượt, và mỗi lượt đúng 8 bước — đúng bằng độ dài đường đi ngắn nhất. Điều này cho thấy agent đã hội tụ về chính sách tối ưu thật sự, không lãng phí bước nào."

---

## Slide 11 — FrozenLake 4×4 trơn: khi "an toàn" có giá trị

"Khi bật chế độ trơn trượt trên map 4×4, bài toán trở nên ngẫu nhiên hơn hẳn — và đây là lúc khác biệt giữa hai thuật toán lộ rõ.

Q-Learning đạt 52.6%, cao hơn một chút về đỉnh. SARSA đạt 47.0%, thấp hơn, nhưng học theo chính sách có tính cả rủi ro khám phá, nên đường học của nó **mượt và ổn định hơn**, ít dao động hơn.

Kết quả này khớp đúng với lý thuyết đã nói ở slide 5: off-policy mạo hiểm hơn một chút để đổi lấy tốc độ, on-policy an toàn hơn để đổi lấy sự ổn định."

---

## Slide 12 — FrozenLake 24×24: khi thuật toán "bó tay"

*(Slide trọng tâm — nói chậm, nhấn mạnh)*

"Đây là thí nghiệm quan trọng nhất của báo cáo, trên bản đồ lớn 24×24 với 576 ô.

Nếu **không** dùng reward shaping, Q-Learning thuần kẹt ở 0% suốt 30 nghìn tập — vì phần thưởng quá thưa, agent gần như không bao giờ tình cờ tới được đích để nhận tín hiệu học.

Khi **bật** reward shaping, cả hai đều học được: Q-Learning đạt 88.2%, SARSA đạt 92.3%.

Nhìn biểu đồ bên phải: cả hai đều có một giai đoạn thất bại phẳng ở gần 0% khá dài, rồi đến một điểm 'vỡ òa' leo dốc lên nhanh. Bài học rút ra: với map lớn và thưởng thưa, reward shaping là **bắt buộc**, không phải tùy chọn."

---

## Slide 13 — Agent tự học ra đường đi như thế nào?

"Slide này minh họa trực quan quá trình học đó. Mỗi ô là đường đi của agent tại một mốc huấn luyện, hàng trên là Q-Learning, hàng dưới là SARSA.

Ban đầu, agent kẹt ngay tại điểm xuất phát, chưa biết đi đâu. Rồi qua quá trình mò mẫm khám phá, nó dần tìm ra hướng đi đúng. Đến cuối, cả hai thuật toán đều tìm được đường đi tối ưu 28 bước tới ô quà ở giữa bản đồ. Không ai lập trình sẵn đường đi này cho agent — nó hoàn toàn tự học."

---

## Slide 14 — Bài học rút ra

"Từ toàn bộ thí nghiệm, em rút ra bốn điểm:

Một, Học tăng cường là học qua thử–sai cộng với phần thưởng, không cần lập trình luật chơi trước.

Hai, Q-Learning off-policy mạo hiểm và học nhanh hơn; SARSA on-policy an toàn và ổn định hơn — và khác nhau chỉ ở một chi tiết duy nhất: dùng nước đi tốt nhất hay nước đi thực tế để ước lượng.

Ba, chính 'sân chơi' quyết định độ khó: thưởng dày như CartPole thì dễ học; thưởng thưa cộng map lớn như FrozenLake 24×24 thì bắt buộc phải có reward shaping.

Bốn, không có thuật toán nào thắng tuyệt đối — việc chọn thuật toán phải dựa vào đặc điểm cụ thể của bài toán."

---

## Slide 15 — Hướng phát triển: từ Q-Learning & SARSA đi tiếp đâu?

"Mỗi hướng phát triển sau đây sinh ra để khắc phục một hạn chế cụ thể của hai thuật toán nền tảng.

Q dùng `max` nên hơi lạc quan, còn SARSA chỉ dùng một mẫu nên có nhiễu — hướng khắc phục là **Expected SARSA**, lấy kỳ vọng trên mọi nước đi thay vì một mẫu hay một giá trị lớn nhất, giúp ổn định hơn cả hai.

Q hay đánh giá quá cao giá trị do thiên lệch của toán tử `max` — hướng khắc phục là **Double Q-Learning**, dùng hai bảng Q độc lập để giảm hiện tượng thổi phồng giá trị.

Bảng Q cộng với việc rời rạc hóa không mở rộng nổi khi không gian trạng thái lớn — hướng khắc phục là **Deep Q-Network**, thay bảng Q bằng một mạng nơ-ron, cho phép chơi được cả những game nhận đầu vào là ảnh thô.

Epsilon-greedy khám phá kiểu mò mù khi thưởng thưa — hướng khắc phục là **UCB hoặc Boltzmann**, khám phá có định hướng, ưu tiên những vùng trạng thái còn chưa chắc chắn.

Và bước nhảy lớn nhất: từ việc học một bảng giá trị, chuyển sang **học thẳng chính sách** — Policy Gradient, Actor-Critic — cho phép xử lý cả những hành động liên tục mà bảng Q không biểu diễn được."

---

## Slide 16 — Cảm ơn & Q&A

"Bài trình bày của em đến đây là hết. Em xin cảm ơn thầy/cô và các bạn đã lắng nghe. Em rất mong nhận được câu hỏi và góp ý ạ."

---

## Mẹo trình bày

- **Thời lượng:** ~30–40 giây mỗi slide; slide 4, 5, 12, 13 nói kỹ hơn (~1 phút) vì là phần lý thuyết cốt lõi và kết quả trọng tâm.
- **Nhấn mạnh** các con số chốt: *500 điểm*, *0% → 88–92%*, *5/5 lượt đúng 8 bước*, *đường tối ưu 28 bước*.
- Đừng đọc nguyên văn bullet trên slide — nhìn khán giả, diễn đạt lại bằng lời của mình.
- Nếu bị hỏi *"Q-Learning và SARSA khác nhau ở đâu?"* → chỉ vào slide 4: một bên dùng `max` (giả định hành động tối ưu), một bên dùng giá trị hành động đã thực sự lấy mẫu.
- Nếu bị hỏi *"vì sao SARSA an toàn hơn?"* → chỉ vào slide 5: vì mục tiêu học của SARSA đã tính cả xác suất agent đi lệch hướng do khám phá ngẫu nhiên.
- Nếu bị hỏi *"reward shaping có làm sai lệch kết quả không?"* → trả lời: dùng dạng thế năng (potential-based shaping) nên về mặt lý thuyết **bảo toàn chính sách tối ưu**, chỉ tăng tốc độ hội tụ chứ không đổi đáp án đúng.
- Nếu bị hỏi *"vì sao map 24×24 ban đầu bị 0%?"* → trả lời: phần thưởng quá thưa, agent gần như không bao giờ tình cờ chạm đích để nhận tín hiệu học đầu tiên; reward shaping giải quyết đúng vấn đề này bằng cách cho tín hiệu ở mọi bước.
