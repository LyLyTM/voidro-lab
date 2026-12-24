# voidro-lab — Giá trị của thông tin trong tối ưu bền vững phân phối (DRO)

Lab số học chính xác (exact arithmetic) kiểm chứng trên mô hình tự định nghĩa
phân rã ba thành phần của chi phí worst-case vượt chi phí nominal trong
distributionally robust optimization: chuyển sang quyết định DRO, biết phân
phối thật, và riêng tập mơ hồ (ambiguity set).

**Nguồn cảm hứng (chỉ đọc abstract):** Kevin-Martin Aigner, Martin Betz,
Florian Rösel, Lars Weidner, *The Value of Information and the
Distributionally Robust Solution*, arXiv:2612.39687 (nộp 23/12/2026),
https://arxiv.org/abs/2612.39687. Theo abstract: lượng chi phí kỳ vọng
worst-case của quyết định nominal vượt chi phí nominal của nó phân rã thành
ba phần không âm (lợi khi chuyển sang quyết định DRO, lợi khi biết phân phối
thật, phần do riêng ambiguity set); phần đầu chặn được bằng các bài toán
stochastic mà không cần giải DRO, phần thứ hai giới hạn độ chặt của các chặn
đó; khi phần thứ hai triệt tiêu, một bài toán stochastic đơn lẻ có cùng giá
trị tối ưu với bài toán DRO. Số liệu ứng dụng của tác giả (capacity planning,
unit commitment, facility location) không được tái lập ở đây.

> **Lab này KHÔNG tái lập taxonomy, chặn hay thí nghiệm của tác giả.** Chỉ
> abstract được đối chiếu. Mọi mô hình và con số dưới đây là tự định nghĩa
> tường minh trong lab, kiểm chứng bằng census hữu hạn và số học chính xác.
> Chúng minh họa cơ chế, không chứng minh hay bác bỏ kết quả của bài báo.

## Mô hình tự định nghĩa

- Hữu hạn quyết định `x`, hữu hạn kịch bản `s`, ma trận chi phí `C[x][s]`
  là `Fraction` chính xác.
- Phân phối nominal `p0`; ambiguity set `P` là danh sách hữu hạn tường minh
  các phân phối (thường là lưới mẫu số cố định trong bóng L1 quanh `p0`).
- `vN = min_x E_p0[C_x]`, `xN` một quyết định tối ưu nominal,
  `supN = sup_{q∈P} E_q[C_xN]`, `vDRO = min_x sup_{q∈P} E_q[C_x]`,
  `supV = sup_{q∈P} v*(q)` với `v*(q) = min_x E_q[C_x]`.
- Phân rã telescoping của phần vượt `supN − vN`:
  - **switch** `= supN − vDRO` (chuyển sang quyết định DRO),
  - **know** `= vDRO − supV` (biết phân phối thật),
  - **ambiguity** `= supV − vN` (riêng ambiguity set).
  switch và know luôn `≥ 0`; ambiguity `≥ 0` khi `p0 ∈ P` (vì
  `supV ≥ v*(p0) = vN`), và có thể âm khi `p0 ∉ P` — census bảng 7 cho thấy.
- Kèm theo: bóng L1 liên tục exact (chuyển khối lượng tham lam), quyết định
  trộn trên lưới trọng số, chặn switch bằng một bài toán stochastic tại `q`,
  chứng nhân cùng giá trị `v*(q) = vDRO`, và EVPI theo prior trên `P`.

## Chính xác số học

Thư viện chuẩn thuần. Mọi đại lượng là `Fraction`; census lớn dùng số nguyên
đã co giãn (chi phí nguyên × tử số phân phối), vẫn exact. `float` chỉ để in
xấp xỉ (ký hiệu `~`); không bất đẳng thức nào dựa vào float.

## Phát hiện chính (số exact, kiểm chứng bằng test)

1. **Census 3×3** (262.144 ma trận chi phí `{0,1,2,3}`, `p0` đều, `P` bóng
   L1 bán kính 1 lưới mẫu số 6, `|P|=25`): ambiguity chiếm phần lớn nhất —
   trung bình 119291/262144 ≈ 0,4551, dương ở 225.726/262.144 ma trận, tỉ lệ
   trung bình ~64,6% của phần vượt; know trung bình ~0,2504 (dương
   139.008, tỉ lệ ~29,1%); switch nhỏ nhất — trung bình ~0,0720, dương chỉ
   30.384/262.144 (~11,6%, đúng số ma trận mà quyết định nominal không tối
   ưu DRO), tỉ lệ ~6,3%. Cả ba thành phần đều có max 3/2.
2. **Phá hòa nominal là một quyết định thật:** 52.708/262.144 ma trận có hòa
   nominal, và ở 30.672 trong số đó chọn quyết định hòa nào làm đổi `supN`
   (ví dụ tay: `[[0,2],[1,1]]`, `p0=(1/2,1/2)` — chọn quyết định mong manh
   cho phần vượt 1 toàn switch, chọn quyết định bền cho phần vượt 0).
   Phân rã phụ thuộc phá hòa; lab phơi bày cả ba cách chọn.
3. **Bán kính:** census 2×2, bán kính 0 → 1/4 → 1/2 → 1: trung bình
   ambiguity 0 → 17/128 → 125/512 → 225/512, know 0 → 1/64 → 25/512 →
   71/512, switch 0 → 1/128 → 5/256 → 3/64; bất đồng nominal/DRO bão hòa
   12/256 từ bán kính 1/2 (hai kịch bản: bán kính ≥ 1 là toàn simplex).
   Ambiguity lớn lên trước, switch lớn lên sau và chậm nhất.
4. **Lưới ambiguity có thể exact hoặc hụt tùy căn chỉnh:** bán kính 1,
   `p0` đều 3 kịch bản, lưới mẫu số 6 chứa mọi đỉnh của bóng liên tục —
   gap 0 trên cả 64 hàng chi phí (mẫu số 3 hụt trung bình 5/32, max 1/2).
   Nhưng bán kính 1/2 với mẫu số 6 hụt trung bình 5/32 (exact chỉ 4/64) vì
   khối lượng chuyển được `r/2 = 1/4` không phải bội của bước lưới 1/6;
   mẫu số 12 lại exact 64/64. Điều kiện thực hành: `r × mẫu số` chẵn.
5. **Chặn bằng bài toán stochastic:** census 3×2 (4.096 ma trận), chặn trên
   `switch ≤ supN − v*(q)`: độ chùng trung bình 1019/2048 ≈ 0,4976 tại
   `q=p0`, 887/2048 tại `q` worst cho nominal, 417/2048 ≈ 0,2036 tại `q`
   oracle đạt `supV` — và độ chùng tối thiểu đúng bằng know, như abstract
   gợi ý phần know giới hạn độ chặt. Chặn dưới qua quyết định tối ưu tại
   `q` chặt hơn nhiều (gap trung bình 39/2048 → 21/4096). Ở dung sai 1%
   chi phí nominal: switch thật ≤ dung sai ở 3.824/4.096 ma trận, nhưng
   chặn trên chỉ chứng nhận được 1.184 (q=p0) tới 2.660 (oracle) — tránh
   giải DRO bằng chặn trên là bảo thủ đáng kể trong census này.
6. **Quyết định trộn giết phần know:** census 2×2, `vDRO_trộn − supV`
   trung bình 11/64 (thuần) → 5/64 → 7/128 → 23/512 khi mẫu số trộn
   1 → 2 → 4 → 8; exact ở 204 → 216 → 220 → 220 trên 256 ma trận (trần
   minimax trên bao lồi của `P`). Ví dụ `[[0,3],[3,0]]`: know thuần 3/2,
   trộn 1/2–1/2 cho giá trị DRO đúng `supV = 3/2`.
7. **Chứng nhân cùng giá trị:** census 3×3, 123.136/262.144 ma trận có
   `q ∈ P` với `v*(q) = vDRO` (tương đương know = 0). Census 2×3 chi phí
   `{0,1,2}`: lưới mịn hơn trong cùng bóng không thêm chứng nhân nào
   (477/729 cả hai) — nhưng nói chung chứng nhân có thể cần bao lồi:
   `[[2,2],[3,1],[1,3]]`, `P` hai đỉnh, không đỉnh nào đạt `vDRO=2` mà
   trung điểm thì đạt (test kiểm chứng).
8. **`p0` ngoài `P` phá tính không âm của phần thứ ba:** census 2×2,
   `p0=(1,0)`, `P={(0,1)}`: ambiguity âm ở 86/256 ma trận, min −3, trung
   bình đúng 0; switch và know vẫn không âm. Giả thiết `p0 ∈ P` là chịu lực.
9. **EVPI theo prior ≠ know worst-case:** census 2×3, prior đều trên `P`:
   know trung bình 88/729 ≈ 0,1207, EVPI trung bình 569/6075 ≈ 0,0937,
   nhưng EVPI > know ở 126/729 ma trận và bằng nhau ở 387/729 — know không
   chặn EVPI theo từng instance, nó là đại lượng worst-case không prior.
10. **Bất biến và nhiễu:** cộng hằng số toàn cục hay thêm quyết định bị trội
    không đổi thành phần nào (0/81 ma trận đổi); dịch chi phí theo kịch bản
    `(0,+2)` đổi thành phần ở 67/81 — phân rã không bất biến theo phép dịch
    mà mọi quyết định cùng chịu. Quét ngẫu nhiên seed cố định, quyết
    định = kịch bản 2 → 8: tỉ lệ know tăng ~14,4% → ~76,0%, ambiguity tụt
    ~82,4% → ~16,4%, switch chỉ ~3,2% → ~7,6% trong khi bất đồng
    nominal/DRO tăng 141 → 705 trên 2.000 mẫu — càng nhiều quyết định,
    phần vượt càng là giá của việc không biết phân phối, không phải giá
    của việc chọn sai quyết định nominal.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 10 bảng, ~64 giây
```

## Giới hạn

- `P` hữu hạn tường minh; bóng liên tục chỉ xử lý exact cho worst-case của
  một quyết định (bảng 3), DRO liên tục đầy đủ chưa làm.
- Census chi phí nguyên nhỏ; chi phí tương quan/cấu trúc bài toán thật
  (capacity planning, unit commitment) ngoài phạm vi.
- Phá hòa nominal mặc định lấy chỉ số nhỏ nhất; hai cách phá hòa cực trị có
  sẵn để so.
- Chưa đọc toàn văn: taxonomy thông tin, điều kiện stochastic order và
  thuật toán chặn của tác giả chưa đối chiếu.

## English summary

Exact-arithmetic lab for the three-part decomposition of the nominal
decision's worst-case excess cost in distributionally robust optimization
(switch to the DRO decision / know the true distribution / ambiguity set
alone), inspired only by the abstract of arXiv:2612.39687. Finite decisions
and scenarios, explicit finite ambiguity sets, all quantities `Fraction`.
Headline census (3×3, 262,144 cost matrices): the ambiguity part dominates
(~64.6% mean share), the switch part is smallest (~6.3%, positive in only
~11.6% of matrices), nominal tie-breaking changes the decomposition in
30,672 tied cases, grid ambiguity sets are exact iff the radius aligns with
the grid step, stochastic-problem upper bounds on the switch gain have slack
at least the know part, mixing decisions drives the know part toward zero,
and `p0 ∉ P` can make the ambiguity part negative. Standard library only;
22 tests, 10 benchmark tables.

## Giấy phép

MIT — xem `LICENSE`.
