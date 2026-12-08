# LAB 22 · Báo cáo phục vụ Trợ lý Vận hành

**Sinh viên** Mai Xuân Khang · **MSSV** 2A202603722

**Ngày đo** 08/12/2026 (UTC+07) · **Python** 3.14.7 trên Windows x64

**Máy** AMD Ryzen 7 7840HS (8 nhân, 16 luồng), RAM lắp đặt 32 GiB, NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB theo `nvidia-smi`), Windows 11 Home build 26300. Ổ chạy lab còn khoảng 147 GiB trước khi tải. Máy dùng nguồn AC.

**Engine** llama.cpp 1.1.1-dev, build b12977, commit `1579b0254`, bản Windows x64 CUDA 13.5, driver NVIDIA 621.47. SHA-256 của hai gói phát hành khớp digest công bố. [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

Cả bốn task dùng họ Qwen3-0.6B (tier smoke) vì thiếu base logits 8B của giảng viên. Tạo Q4_K_M và Q8_0 bằng `llama-quantize` từ cùng GGUF BF16. SHA-256 của BF16 khớp manifest repo. [Nguồn GGUF BF16](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF)

## Khuyến nghị

Với tải LogiX-VN đã đo, dùng **llama.cpp b12977 CUDA, Qwen3-0.6B-Q8_0, 1 slot**, đặt system và schema tool cố định ở đầu prompt. Ở knee **5.714 req/s** tải đến, TTFT p95 **0.570 s**, ITL p95 **6.0 ms** và goodput **4.730 req/s**. Q8_0 qua hai cửa gate bắt buộc. Đây là cấu hình thử nghiệm trên laptop cho workload và SLO dưới đây.

| Chỉ tiêu | Giá trị | Bằng chứng |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 5.714 | `results/sweep.json` |
| SLO đã chốt trước khi đo | TTFT p95 ≤ 2 s, ITL p95 ≤ 100 ms | Thiết kế thí nghiệm |

## 1 · KV calculator

Với GQA chuẩn, số byte/token = 2 × số layer × số KV head × chiều head × byte/phần tử. Hệ số 2 tính cả K và V. F16 dùng 2 B/phần tử. Cache Q8_0 dùng 34 B cho mỗi block 32 phần tử. Bộ đệm KV tính bằng byte/token × số cell / 2²⁰, chưa gồm trọng số hay vùng làm việc.

| Model | Layer | KV head | Head dim | B/token F16 | MiB tại 4096 | MiB tại 32768 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 | 3584 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 | 3584 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 | 4608 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 | 4608 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 | 5120 |

Qwen3-8B dùng 306 MiB tại 4096 cell nếu cache là Q8_0 theo công thức. Đối chiếu cấp phát thực dùng **trọng số Qwen3-0.6B-Q4_K_M**, `-c 4096 -np 1 -v`. Hai phép đo cùng 4096 cell, cùng kiểu K/V trong từng lần. Lấy cấp phát thật trên `CUDA0` sau lượt thử fit 0.00 MiB.

| Kiểu cache | Tính (MiB) | CUDA0 (MiB) | Sai lệch |
|---|---:|---:|---:|
| F16 | 448.00 | 448.00 | 0.00% |
| Q8_0 (`-fa on`) | 238.00 | 238.00 | 0.00% |

Không có phần KV cấp phát trên CPU trong hai phép đối chiếu. Kết quả và đường dẫn log theo từng cache nằm trong [kv.json](../results/kv.json).

## 2 · Thứ tự prompt

Dự đoán trước khi đo là A tái sử dụng nhiều token hơn và cho TTFT thấp hơn B. Reuse 256 khó cứu B khi token giờ ở đầu đổi. Đo Qwen3-0.6B-Q4_K_M, `-np 1 -c 8192`, tối đa 8 token sinh và một lượt warm-up ngoài mẫu cho mỗi biến thể. Dùng cùng danh sách câu hỏi và thời điểm qua từng lượt.

| Bố cục và reuse | Lượt | TTFT trung vị (ms) | cache_n trung vị | prompt_n trung vị |
|---|---:|---:|---:|---:|
| A:0 | 20 | 12.53 | 2990 | 42.5 |
| B:0 | 20 | 263.22 | 14 | 3018.5 |
| B:256 | 20 | 234.22 | 14 | 3018.5 |

A nhận token đầu sau khoảng **13 ms**, nhanh hơn B:0 khoảng **21 lần**. B:256 có TTFT trung vị thấp hơn B:0 ~29 ms, nhưng `cache_n` và `prompt_n` giữ nguyên. Token giờ thay đổi cắt prefix chung, nên mức chênh TTFT này chưa cho thấy B:256 phục hồi cache. Trong trim-demo, bỏ đoạn ghi chú ở đầu đưa `cache_n` ở lượt sau từ 3 lên 3002 khi bật reuse 256. TTFT lượt đó giảm từ 228.61 xuống 78.54 ms. Hai lượt minh họa cho khả năng tái sử dụng khi prompt mới bỏ một đoạn cũ. [prompt_order.json](../results/prompt_order.json)

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng được ghi trước phép đo lúc **15:56:56** (UTC+07, 08/12/2026). Mean KLD ≤ 0.05 giới hạn sai khác phân phối. Tỉ lệ trùng top-1 ≥ 90% giữ ổn định token có xác suất cao nhất. Giảm tối đa 5 điểm phần trăm trên 30 task tương ứng tối đa một câu đúng bị mất. [Gate đã chốt](gate.json)

Tính base logits từ BF16 bằng `data/logix/kld_text.txt`, 8 chunk × 512 token. Base sinh ra có kích thước 619931604 B. Dùng chung base, context và số chunk cho cả ba bản. Cửa 3 chấm 30 câu LogiX theo luật starter, greedy (`temperature=0`, seed 0, tối đa 32 token), BF16 làm tham chiếu. Cả 90 lần inference trả kết quả qua HTTP/SSE. `llama-bench` chạy 3 lần mỗi pha, số tốc độ là mean ± độ lệch chuẩn.

| Bản | GiB | pp512 (token/s) | tg128 (token/s) | Mean KLD | Top-1 (%) | PPL / BF16 | VI /30 | Tụt điểm (điểm %) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0.369 | 23068.9 ± 1622.3 | 349.1 ± 3.3 | 0.057526 | 85.441 | 1.040683 | 16/30 | +16.67 | Trượt |
| Qwen3-0.6B-Q8_0 | 0.596 | 23900.1 ± 1516.3 | 271.5 ± 4.8 | 0.001486 | 97.794 | 0.998733 | 22/30 | −3.33 | Qua |
| Qwen3-0.6B-BF16 | 1.116 | 17785.7 ± 612.8 | 161.5 ± 1.0 | 0.000000 | 100.000 | 1.000001 | 21/30 | 0.00 | Qua (tham chiếu) |

Q4_K_M decode nhanh hơn Q8_0 khoảng 29%, nhưng trượt cả KLD, top-1 và điểm tiếng Việt. Q8_0 giữ cả ba chỉ tiêu trong ngưỡng. Chênh một câu giữa Q8_0 và BF16 trên tập nhỏ chưa đủ để kết luận bản quant chính xác hơn. Prefill của cả hai bản quant đo được cao hơn BF16 trong lần chạy này. Q4_K_M có mean prefill thấp hơn Q8_0 khoảng 3.5%, còn độ lệch chuẩn của cả hai bản lớn hơn chênh lệch đó. Kết quả phụ thuộc cả kernel CUDA, kiểu weights và điều kiện máy. [quant.json](../results/quant.json)

![Quant ladder](../results/quant.svg)

### Cửa 2 · Thử truy xuất mã ở context dài

Thử bổ sung trên hai bản quant với cùng bản ghi và prompt tiếng Anh. Dùng `-np 1`, KV F16, Flash Attention, 4 luồng CPU và offload 29/29 layer. Ở context 16.384 và 32.768, server xử lý lần lượt 16.320 và 32.704 token prompt, với một mã bàn giao sáu chữ số được chèn ở khoảng 10%, 50% hoặc 90% văn bản nhiễu. Tắt cache prompt, cấp tối đa 12 token trả lời và chấm đúng khi toàn bộ câu trả lời trùng mã sau khi bỏ khoảng trắng đầu cuối.

| Bản | Một bản ghi (97 token) | Có nhiễu (960 token) | Context 16K | Context 32K | Đối chứng không có mã (16K/32K) |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 1/1 | 0/1 | 0/3 | 0/3 | 0/2 |
| Q8_0 | 1/1 | 0/1 | 0/3 | 0/3 | 1/2 |

Q4_K_M tìm đúng mã ở một mẫu 16K, vị trí 90%, nhưng trả thêm nhãn và dấu chấm nên trượt tiêu chí đầu ra. Q8_0 báo vắng bản ghi ở cả sáu mẫu dài có mã. GPU đạt tối đa 70.34 °C và tổng VRAM lấy mẫu cao nhất là 6597 MiB trong phép thử bổ sung. Trong đối chứng âm, các câu như `None.` đúng ý nhưng trượt định dạng `NONE` đã chốt. Cả hai bản cũng trượt khi prompt có nhiễu ở 960 token, vì vậy phép thử chưa tách được ảnh hưởng của chiều dài khỏi ảnh hưởng của dữ liệu nhiễu. Khuyến nghị chỉ áp dụng cho tải sweep với context 4096 mỗi slot. [Chi tiết thử needle](../results/quant.json)

## 4 · Knee

Dự đoán trước khi đo là 2 slot có thể cân bằng throughput và ITL tốt hơn 1 hoặc 4 slot. Đo đúng bản Q8_0 qua gate. Dùng prefix chung, context 4096 mỗi slot, warm-up hai đợt trên toàn bộ slot và 32 token sinh với `ignore_eos`. Mỗi điểm phát 20 request theo lịch đến Poisson open-loop với cùng seed 22. Starter chọn thang rate từ thời gian phục vụ một request ở 1 slot và dừng từng đường sau hai điểm liên tiếp có `stable=false` trong lần đo này.

ITL p50/p95 tính trên trung bình khoảng cách giữa các sự kiện token nội dung của từng request. Goodput đếm request có TTFT ≤ 2 s và ITL trung bình ≤ 100 ms, chia cho thời gian đo. Knee quét từ rate thấp lên, dừng ở lỗi, mất ổn định theo tiêu chí starter hoặc p95 TTFT vượt 2 s. Kiểm tra riêng p95 ITL tại các điểm knee.

| Slot | Tải đến (req/s) | TTFT p95 (s) | ITL p50 / p95 (ms) | Throughput (token/s) | Hoàn thành (req/s) | Goodput (req/s) | Stable | Lỗi |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 2.857 | 0.297 | 5.4 / 5.7 | 86.4 | 2.779 | 2.779 | Có | 0 |
| 1 | 4.286 | 0.388 | 5.5 / 5.8 | 126.4 | 4.065 | 4.065 | Có | 0 |
| **1** | **5.714** | **0.570** | **5.5 / 6.0** | **147.1** | **4.730** | **4.730** | **Có** | **0** |
| 1 | 7.143 | 0.952 | 5.5 / 6.0 | 156.4 | 5.029 | 5.029 | Không | 0 |
| 1 | 8.571 | 1.212 | 5.5 / 5.8 | 162.6 | 5.230 | 5.230 | Không | 0 |
| 2 | 2.857 | 0.331 | 7.5 / 8.8 | 86.5 | 2.773 | 2.773 | Có | 0 |
| 2 | 4.286 | 0.383 | 7.8 / 12.6 | 125.9 | 4.043 | 4.043 | Có | 0 |
| **2** | **5.714** | **0.780** | **8.8 / 12.9** | **136.3** | **4.354** | **4.354** | **Có** | **0** |
| 2 | 7.143 | 1.262 | 8.4 / 12.4 | 142.6 | 4.542 | 4.542 | Không | 0 |
| 2 | 8.571 | 1.973 | 7.6 / 8.1 | 138.3 | 4.391 | 4.171 | Không | 0 |
| 4 | 2.857 | 0.226 | 9.0 / 18.4 | 86.5 | 2.769 | 2.769 | Có | 0 |
| **4** | **4.286** | **0.596** | **15.5 / 22.8** | **115.0** | **3.658** | **3.658** | **Có** | **0** |
| 4 | 5.714 | 1.153 | 11.2 / 12.4 | 124.1 | 3.958 | 3.958 | Không | 0 |
| 4 | 7.143 | 1.665 | 11.5 / 12.1 | 126.9 | 4.048 | 4.048 | Không | 0 |

Cả ba knee đáp ứng hai SLO. 1 và 2 slot cùng đạt knee 5.714 req/s, nhưng tại đó 1 slot phục vụ thêm 0.376 req/s goodput và có ITL p95 thấp hơn 6.9 ms. Điều này trái với dự đoán ưu thế của 2 slot. 4 slot mất ổn định sớm hơn, tại 5.714 req/s. Trong cả ba đường, điểm vi phạm đầu tiên do hàng đợi theo tiêu chí `stable`, dù TTFT p95 vẫn dưới 2 s. Goodput cao hơn ở vài điểm sau knee đi kèm hàng đợi dài ra trong cửa sổ đo. Sweep có 14 điểm, tổng cộng 280 request đo và 0 lỗi. Vòng rỗng trên biểu đồ là điểm mất ổn định. [sweep.json](../results/sweep.json)

![Knee](../results/sweep.svg)

## Giới hạn

- Log khởi động verbose xác nhận 29/29 layer offload lên CUDA cho ba GGUF 0.6B. Engine vẫn dùng vùng `CPU_Mapped`, ví dụ 157.65 MiB với Q8_0. Q8_0 ở 4 slot dùng 1792 MiB KV F16 trên CUDA0, gấp bốn lần cấu hình 1 slot. `nvidia-smi` đo tổng VRAM của cả máy, gồm ứng dụng nền, với mức cao nhất quan sát được là 4812 MiB. Nhiệt độ GPU cao nhất lấy mẫu trong đợt benchmark chính là 67.82 °C. Windows từ chối truy cập cảm biến ACPI dùng để tìm nhiệt CPU và vùng nhiệt còn đọc được không xác định là CPU. Vì vậy chưa xác minh được ngưỡng 90 °C của CPU. Các phép đo chạy tuần tự và công cụ inference dùng 4 luồng CPU.
- Kết quả áp dụng cho tier 0.6B, máy và điều kiện tải này. Chỉ có 3 lần lặp mỗi pha tốc độ, một seed và 20 request mỗi rate, nên p95 TTFT lấy giá trị thứ 19. Prefix dùng chung đã làm nóng cache và câu trả lời cố định 32 token. Tập KLD chỉ có 8 chunk, còn tập VI có 30 câu. Phép thử needle chỉ dùng ba vị trí ở mỗi độ dài và dữ liệu tổng hợp. Chưa đo tier 8B.

### Tái lập

Thiết lập `LLAMA_BIN_DIR` và thêm thư mục chứa bốn exe cùng CUDA runtime vào `PATH` của phiên PowerShell. Server dùng loopback, cổng 8792, tắt web UI. Giữ kiểu KV F16 mặc định trừ lượt KV Q8_0. Ba biến môi trường bên dưới tương đương `-ngl 99 -t 4 -tb 4` cho server và perplexity. Lượt đo llama-bench dùng cờ tường minh `-ngl 99 -t 4`.

```powershell
$env:PYTHONUTF8 = '1'
$env:LLAMA_ARG_N_GPU_LAYERS = '99'
$env:LLAMA_ARG_THREADS = '4'
$env:LLAMA_ARG_THREADS_BATCH = '4'
$q4 = 'models/Qwen3-0.6B-Q4_K_M.gguf'
$q8 = 'models/Qwen3-0.6B-Q8_0.gguf'
$bf16 = 'models/Qwen3-0.6B-BF16.gguf'

python tools/get_models.py --tier smoke
python steps/1_kv.py --model $q4 --config data/configs/Qwen3-0.6B.json --ctx 4096 --cache-types f16 q8_0
python steps/2_prompt_order.py --model $q4 --turns 20 --variants A:0 B:0 B:256 --trim-demo
python steps/3_quant.py --models $q4 $q8 $bf16 --base-model $bf16 --ctx 512 --chunks 8 --repeats 3
python steps/4_sweep.py --model $q8 --np 1 2 4 --rates 2.857 4.286 5.714 7.143 8.571 11.429 14.286 17.143 --n 20 --n-predict 32 --prefix shared --seed 22 --slo-ttft 2 --slo-itl 0.1
```

Lệnh Task 3 ở trên tái lập phần KLD và task tiếng Việt. Để tái lập tốc độ với đúng số luồng và offload đã đo, chạy lệnh bên dưới cho ba GGUF. Bản ghi `results/quant.json` có cờ và ba mẫu riêng cho mỗi pha. Trên máy đo, `results/logs/run_quant.py` gọi starter với các cờ bench đó để lưu cả tốc độ lẫn gate trong một lần. Log native và script thử needle cũng nằm trong thư mục log cục bộ.

```powershell
foreach ($model in ($q4, $q8, $bf16)) {
    llama-bench.exe -m $model -p 512 -n 128 -r 3 -o json -ngl 99 -t 4
}
```
