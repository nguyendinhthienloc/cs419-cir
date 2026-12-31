# Bắt đầu từ đây (cho người làm tiếp)

Đọc trang này trước (5 phút), rồi mở notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhthienloc/cs419-cir/blob/main/notebooks/team_start.ipynb)

## 1. Nhiệm vụ là gì
**Composed Image Retrieval (CIR):** cho một ảnh (có khi hai) và một câu yêu cầu sửa, ví dụ "cái váy này nhưng màu đỏ", trả về tối đa 50 ảnh trong kho, ảnh đúng nhất đứng đầu.

Sản phẩm cuối là **một file `.zip`** chứa `submission.csv`, header `input_id,image_ids`. Code tự ghi, tự kiểm tra và tự đặt tên file này. Bạn train kiểu gì, dùng model gì cũng được, miễn ra được file đó và đúng luật.

**Luật cứng:**
- Chỉ dùng model open-weight, không gọi API trả phí. **Tổng mọi model ≤ 4 tỉ tham số.**
- **Không train hay tune trên PinPoint** (tập test private).
- **Không train trên CIRR val** (tập test public). Chọn epoch bằng phần train-dev tách từ CIRR train; script đã làm sẵn.
- Dữ liệu train khác thì được, nếu license công khai và có ghi vào [SOURCES.md](SOURCES.md).

**Hạn:** Codabench đã đóng, báo cáo và code nộp **31/12/2026**. File `.zip` mới vẫn chấm được trên máy với CIRR val, nhưng PinPoint thì không có đáp án để tự chấm.

## 2. Đang ở đâu rồi
| Tập test | Hệ thống tốt nhất | Điểm Codabench |
|---|---|---|
| Public (CIRR val) | Sub #10: Qwen3-VL-Embedding-2B + LoRA, BGE-VL-large và base đã fine-tune, SigLIP2 + Combiner (3.894B) | **0.7558** (R@1 60.92, mAP@10 72.16) |
| Private (PinPoint) | s03: Qwen3-Emb + LoRA và BGE-VL-base, sau đó Qwen3-VL-Reranker-2B xếp lại top 20 (3.937B) | **0.2258** (s01: 0.2182) |

**Cái gì có tác dụng:** fine-tune BGE-VL trên CIRR (+8 đến +9 R@1 mỗi model khi chạy riêng), Combiner (+8), LoRA cho Qwen3-Emb (+3.6 khi chạy riêng), rerank.
**Đã thử, không đáng làm lại:** thêm LaSCo; LoRA cả phần vision (hòa, train chậm hơn 1.6 lần); trung bình các LoRA; caption của Qwen2-VL khi đã có Qwen3-Emb.

Mọi kết quả nằm trong [EXPERIMENTS.md](EXPERIMENTS.md), bối cảnh kỹ thuật ở [HANDOFF.md](HANDOFF.md).

## 3. Còn gì để làm
Bắt buộc trước 31/12:
- [x] Điền các chỗ `[...]` màu đỏ trong [report/](../report): tên thành viên, đóng góp.
- [x] s02 chưa từng được nộp nên không có điểm. Hạng cuối: private 13/17, public 11/15 (EXPERIMENTS.md §22).

Ý tưởng để thử:
- [ ] Fine-tune `Qwen3-VL-Reranker-2B`. Hiện nó chạy zero-shot; repo chưa có script train.
- [ ] Train LoRA của Qwen3-Emb trên CIRR + FashionIQ. Thêm FashionIQ giúp BGE-VL-base hợp ảnh sản phẩm hơn (§21).
- [ ] Chỉ rerank những query mà stage 1 không chắc. Trên CIRR, cách này giữ chất lượng với khoảng 50% chi phí (§16).
- [ ] Dùng trọng số fusion chọn trên FashionIQ val (`1/1/1/2`, §21) thay cho trọng số chọn trên CIRR.

## 4. Link
Các link Drive chỉ mở được khi chủ thư mục đã share cho email Google của bạn. Đừng chuyển sang "Anyone with the link": ảnh thuộc về chủ của các dataset, và báo cáo cam kết không phát tán lại.

| Thứ | Link | Cỡ |
|---|---|---|
| **Thư mục gốc** | [cs419-cir](https://drive.google.com/drive/folders/1HevlXMvcuNqs_JJlRdxoGS4PRnDQVJ8X) | |
| **Nơi nộp `.zip` mới** | [team-submissions](https://drive.google.com/drive/folders/16SJk5eWflKnOqgFMUlEfazRk0aNiiLuW) | |
| Ảnh CIRR train (16,939) | [cirr_train.zip](https://drive.google.com/file/d/1_GUqmTSa9pXIOVvLSjKHvZY0zM8LZ1Zf/view) | 1.8 GB |
| Ảnh CIRR val (2,297) | [parquet](https://drive.google.com/file/d/1SiVfFpHsDWdFBRVEh6J1dmXFbuZqESPI/view) | 244 MB |
| Đáp án CIRR val | [cap.rc2.val.json](https://drive.google.com/file/d/1fDEKyGQiQULrvAeVDBOqJ9CvYwaraZCj/view) | 1.6 MB |
| Ảnh PinPoint (109,598), chỉ để tạo submission | [pinpoint_images.zip](https://drive.google.com/file/d/1ujg4krduKVOqtoQet4nQoRn-yD4jP7Eq/view) | 7.0 GB |
| CSV của FashionIQ, LaSCo, UltraEdit (không có ảnh) | [data/extra](https://drive.google.com/drive/folders/1Cs5zr9oAC2SwP-ItNamEttBiomnBzgnn) | |
| Mọi weights đã fine-tune | [cache/finetuned](https://drive.google.com/drive/folders/1ggMHdvCCumJ1nS83-V42kR5Uq-oC3akb) | |
| LoRA tốt nhất của Qwen3-Emb | [llm-s1200](https://drive.google.com/drive/folders/1bKeX7AqL-kn7hrMIm3yJOTOPBPuWD8yq) | 70 MB |
| BGE-VL-large, BGE-VL-base | [large](https://drive.google.com/drive/folders/1Ur904bPCevG_CYPuVUzAT59h8jg4ytx6), [base](https://drive.google.com/drive/folders/1Oq7yTwZ91OnvqxDKBThTHaXx2sdqrtPa) | base 600 MB |
| Combiner | [combiner.pt](https://drive.google.com/file/d/1KIoUZ16RoNgrIDjLfVMPtrSBeq4gUl-M/view) | |
| Embedding đã tính sẵn | [cache](https://drive.google.com/drive/folders/1J3WLNwX6118iLPt_c9C7v2YIJsfwkVu5) | |
| Kết quả các lần chạy | [outputs](https://drive.google.com/drive/folders/1xaYDIzyseD94wXS2ICkuCh9C69sloV2j) | |
| Zip kết quả (s02 không nộp) | [s01](https://drive.google.com/file/d/17KDxJnMt5n0jkQhNNaOMB6gQkmujNQ7w/view), [s02](https://drive.google.com/file/d/1BXIwYDrX4WDvkAWWGMWwSJmvbhseyv5U/view), [s03 (tốt nhất)](https://drive.google.com/file/d/1CyRhnw8sBimtk9wjFAEPjEOTlIGKgk-R/view) | 4 MB |

Link công khai: [repo](https://github.com/nguyendinhthienloc/cs419-cir), [Codabench](https://www.codabench.org/competitions/18798/), [PinPoint](https://github.com/pinterest/pinpoint-dataset), [ảnh CIRR val trên HF](https://huggingface.co/datasets/royokong/cirr_imgs), [ảnh CIRR train trên HF](https://huggingface.co/datasets/pingzhili/nlvr2).
Model gốc: [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B), [Qwen3-VL-Reranker-2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B), [BGE-VL-large](https://huggingface.co/BAAI/BGE-VL-large), [BGE-VL-base](https://huggingface.co/BAAI/BGE-VL-base), [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch14-384).

CSV của câu hỏi, danh sách ảnh và đáp án train nằm sẵn trong repo, ở `data/codabench/`. Ảnh và weights thì không nằm trong git.

## 5. Cách làm
1. Mở link **Thư mục gốc**, chọn **Organize → Add shortcut → My Drive**, giữ tên `cs419-cir`.
2. Mở [notebook](https://colab.research.google.com/github/nguyendinhthienloc/cs419-cir/blob/main/notebooks/team_start.ipynb), chọn GPU (L4 là đủ), chạy từ trên xuống.
3. Notebook chép embedding và weights sang `MyDrive/cir-work` **của bạn** (cần vài GB trống), nên bạn không thể làm hỏng bản gốc.
4. Bước kiểm tra phải ra **R@1 ≈ 58.12**. Ra số khác thì dừng lại, đừng train.
5. Train, tạo `.zip`, rồi ô cuối chép file sang `team-submissions`.

| Muốn train | Script | Thời gian trên L4 |
|---|---|---|
| BGE-VL-base | `scripts/finetune_bgevl.py --model BAAI/BGE-VL-base` | khoảng 20 phút (4 epoch) |
| BGE-VL-large | `scripts/finetune_bgevl.py --model BAAI/BGE-VL-large --batch 64` | khoảng 1 giờ 45 (5 epoch) |
| LoRA Qwen3-Emb | `scripts/finetune_qwen3emb.py` | khoảng 2 giờ (1 epoch) |
| Combiner | `scripts/train_combiner.py` | không cần ảnh, dùng embedding có sẵn |

**Dùng model hoàn toàn khác:** xếp hạng theo cách của bạn, rồi gọi `write_submission` và `validate_submission` trong `cir/submission.py` để ra `.zip` đúng định dạng.

## 6. Dễ vấp
- Colab bị reset là mất `/content`. LoRA Qwen3 chạy tiếp được bằng `--resume`; `finetune_bgevl.py` thì **không**, phải chạy lại từ đầu.
- Train lại sẽ ghi đè weights cũ trong `cir-work` của bạn. Muốn giữ thì đổi tên thư mục trước.
- Sau khi train phải chạy lại `eval_retriever.py --split private`, nếu không `.zip` vẫn dùng embedding cũ.
- Đừng đặt `CIR_IMAGE_ROOT` khi chấm CIRR val; dùng `--image-root` riêng cho lệnh private.
- Mỗi lần chạy đặt một tên mới, ví dụ `private-s04-ten-ban`. Ghi kết quả vào EXPERIMENTS.md, dùng AI thì ghi vào [AI_USAGE.md](AI_USAGE.md).

Muốn đưa code lên repo: fork rồi mở pull request, hoặc nhờ chủ repo thêm làm collaborator.
