# LAB 21 · Báo cáo

Sinh viên: Truong Loi Vi · MSSV: 2A202603441 · Lớp: L3A · Track: 3
Đường: LogiX · Model: `Qwen/Qwen3-0.6B` · Máy train/evaluate: Google Colab Tesla T4, CUDA FP16
Repo: `K5-L3A-Track3-Day21-TruongLoiVi-2A202603441-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Adapter: `adapters/n21-lora` (live, khôi phục từ backup Colab đã xác minh) · GGUF: đã export và lưu ngoài repository trên Google Drive.
Link adapter / GGUF: [Google Drive — adapter và GGUF](https://drive.google.com/drive/folders/1bsN0gQrwqwjXYnulmQv7oQ9q1zRSW93B?usp=sharing). Repository chỉ lưu JSON evidence, không lưu model/GGUF. Công cụ AI đã dùng: OpenAI Codex và ChatGPT.

## 1 · Mask audit

CP1 đã chạy với row `A-0002`, decision 3/4. `results/mask_audit.json` ghi 37/1194 token (3.1%) có loss ở mode `decision`; tool response không được giám sát và prompt inference là prefix của training text. Chi tiết cùng năm nhận xét kỹ thuật có trong `submission/mask_audit.md`.

## 2 · Dataset và train

Pipeline LogiX: 1,058 trajectory → 782 verdict PASS → 727 sau dedupe. Train tool contract tạo 1,040 row quyết định từ 360 task train; mỗi contract có 60 task dev và không có dev `task_id` trong pool train.

Training live trên Tesla T4 hoàn tất 130/130 step trong 702.8 giây. Config: LoRA r=16, α=32, dropout 0.05, `all-linear`, learning rate 2e-4, một epoch, effective batch 8, max length 1,536 và seed 21. Adapter có 10,092,544 / 606,142,464 (1.67%) trainable parameters. Loss được ghi mỗi 5 step; loss cuối trong `train_meta.json` là 0.0045 (giá trị đã làm tròn). Không dùng train loss để kết luận chất lượng benchmark.

## 3 · Base vs adapted trên cùng dev task IDs

Mỗi run dùng 60 task dev, k=3 và temperature 0.7; tất cả result JSON mang nhãn `live`. Base tool zero-shot đạt pass¹/pass³ = 0.1000/0.0667. Base few-shot là baseline mạnh nhất và được dùng trong `compare.json`.

| | prompt | pass¹ | pass³ | tokens / solved | format |
|---|---|---:|---:|---:|---:|
| base tool (prompt tốt nhất) | few | 0.3000 | 0.2500 | 13,025 | 1.0000 |
| adapted tool | zero | 0.9833 | 0.97 (0.9667 raw) | 3,402 | 1.0000 |
| regression SQL base | few | 0.2889 | 0.1833 | 1,746 | 0.6667 |
| regression SQL adapted | few | 0.2944 | 0.2000 | 1,735 | 0.9556 |

Kết luận: adapter thắng baseline base few-shot trên Contract A (pass³ 0.2500 → 0.9667) và dùng ít token hơn cho mỗi lượt PASS (13,025 → 3,402). Contract B không suy giảm trong lần đo này: pass³ 0.1833 → 0.2000, delta +0.0167. Các số chính xác và mọi trial nằm trong `results/*.json`; `results/summary.md` là bảng làm tròn để đọc nhanh.

## 4 · Export

CP4 đã merge adapter, export F16, quantize Q8_0/Q4_K_M và chạy round-trip với `llama-server`. `results/export.json` xác nhận chat template có trong GGUF, template kwargs đã được gửi, và toàn bộ run dùng cùng 30 task dev tool (k=3) như HF baseline trên slice đó.

| file | MB | pass¹ | pass³ | format | tokens / solved |
|---|---:|---:|---:|---:|---:|
| adapted HF trước export · cùng task | — | 0.9778 | 0.9667 | 1.0000 | — |
| n21-f16 | 1,198.18 | 1.0000 | 1.0000 | 1.0000 | 2,986 |
| n21-Q8_0 | 639.45 | 1.0000 | 1.0000 | 1.0000 | 2,986 |
| n21-Q4_K_M | 396.70 | 0.9556 | 0.9000 | 1.0000 | 3,109 |

F16 và Q8_0 đều PASS mọi trial trên slice CP4. Đây là một lần lấy mẫu 30 task, nên không kết luận export làm model tốt hơn HF baseline. Q4_K_M có regression thực tế so với HF baseline cùng slice: pass³ giảm 0.9667 → 0.9000 (−0.0667), pass¹ giảm 0.9778 → 0.9556, và token/solved tăng 2,986 → 3,109 so với F16/Q8_0. GGUF không nằm trong repository; các file được giữ trên Google Drive theo backup Colab.

## 5 · Điều chúng tôi chưa chắc và bước chạy tiếp theo

CP1–CP4 có bằng chứng artifact local sau khi khôi phục backup Colab; phép đo dùng một seed và CP4 chỉ đo slice 30 task. Cần giữ adapter/GGUF external backup và không suy diễn kết quả slice này thành benchmark khác.
