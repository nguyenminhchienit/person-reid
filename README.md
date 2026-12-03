# CECA + SMIO + H-TCAW — Hướng dẫn chạy code

Repo này là bản mở rộng của **CECA** (*Tackling Alignment Ambiguity in Person Retrieval through Conversational Attribute Mining*, CVPR 2026) cho bài toán truy hồi người từ văn bản sang ảnh (text-to-image person retrieval). Repo bổ sung hai thành phần mới:

| Thành phần | Vai trò | File chính |
|---|---|---|
| **SMIO** — *Summary-Modulated Interaction Operator* | Tinh chỉnh token ảnh của gallery, dùng bản tóm tắt (summary) do MLLM sinh ra làm tín hiệu điều biến | [model/smio.py](2026-CVPR-CECA/model/smio.py) |
| **H-TCAW** — *Hybrid Triangular Consistency-Aware Weighting* | Đánh trọng số cho từng mẫu trong loss căn chỉnh summary–text–image, dựa trên độ nhất quán tam giác ở mức token | [model/tcaw.py](2026-CVPR-CECA/model/tcaw.py) |

Hai module được ghép vào mô hình ở [model/build.py](2026-CVPR-CECA/model/build.py). Toàn bộ mã nguồn nằm trong thư mục [2026-CVPR-CECA/](2026-CVPR-CECA/). **Mọi lệnh bên dưới đều chạy từ thư mục này.**

---

## Mục lục

1. [Cấu trúc thư mục](#1-cấu-trúc-thư-mục)
2. [Tóm tắt phương pháp](#2-tóm-tắt-phương-pháp)
3. [Cài đặt môi trường](#3-cài-đặt-môi-trường)
4. [Chuẩn bị dữ liệu](#4-chuẩn-bị-dữ-liệu)
5. [Kiểm tra nhanh bằng unit test](#5-kiểm-tra-nhanh-bằng-unit-test)
6. [Huấn luyện trên máy local / server](#6-huấn-luyện-trên-máy-local--server)
7. [Huấn luyện trên Kaggle (GPU T4)](#7-huấn-luyện-trên-kaggle-gpu-t4)
8. [Các cấu hình và thí nghiệm so sánh](#8-các-cấu-hình-và-thí-nghiệm-so-sánh)
9. [Ablation study: rank R của SMIO](#9-ablation-study-rank-r-của-smio)
10. [Đánh giá checkpoint](#10-đánh-giá-checkpoint)
11. [Đọc log và các chỉ số theo dõi](#11-đọc-log-và-các-chỉ-số-theo-dõi)
12. [Lỗi thường gặp](#12-lỗi-thường-gặp)

---

## 1. Cấu trúc thư mục

```
2026-CVPR-CECA/
├── train.py                     # Điểm vào huấn luyện (train + test cuối với best.pth/last.pth)
├── test.py                      # Đánh giá lại một checkpoint đã lưu
├── configs/                     # Cấu hình YAML cho từng biến thể
│   ├── ceca_baseline.yaml       # CECA gốc (tắt TCAW)
│   ├── tcaw.yaml                # H-TCAW (hybrid_bc), mixer BCM
│   ├── tcaw_with_tri_loss.yaml  # TCAW chế độ triangular_jsd
│   ├── triangular_jsd.yaml      # TCAW chế độ triangular_jsd
│   └── smio.yaml                # ★ Phương pháp đề xuất: SMIO + H-TCAW
├── model/
│   ├── build.py                 # Mô hình RDE/CECA, ghép SMIO + H-TCAW vào forward & loss
│   ├── smio.py                  # ★ SMIO
│   ├── tcaw.py                  # ★ H-TCAW (masked softmax, Bhattacharyya, JSD, trọng số lai)
│   ├── objectives.py            # Loss TAL/TRL/… và các thành phần loss CAWL
│   └── ChatCrossEmbeddingLayer.py  # Lớp TSE (token selection embedding) cho ảnh/văn bản
├── datasets/                    # Đọc CUHK-PEDES / ICFG-PEDES / RSTPReid + summary JSON
├── processor/processor.py       # Vòng lặp train/eval, ghi TensorBoard (gồm các chỉ số smio/*, tcaw)
├── solver/build.py              # Optimizer (SMIO dùng lr riêng 1e-3)
├── utils/options.py             # Toàn bộ tham số dòng lệnh + đọc YAML
├── tests/                       # Unit test cho SMIO và H-TCAW
├── data/
│   ├── RSTP_CECA.json           # Summary MLLM cho RSTPReid (đã kèm sẵn)
│   └── bpe_simple_vocab_16e6.txt.gz  # Tokenizer CLIP
├── noiseindex/                  # Chỉ số nhiễu cho thí nghiệm noisy correspondence (0.2/0.5/0.8)
├── kaggle_ceca_p100_train.ipynb # Notebook Kaggle chạy phương pháp chính
└── ablation_study/              # 4 notebook ablation rank SMIO (R = 8/16/32/64) trên RSTPReid
```

---

## 2. Tóm tắt phương pháp

### 2.1. Luồng tổng quát

Với mỗi mẫu huấn luyện gồm **ảnh** `I`, **câu truy vấn** `T` (caption) và **summary** `S` (mô tả ảnh do MLLM sinh ra, lấy từ file JSON):

1. Backbone CLIP ViT-B/16 mã hoá ra token ảnh `V ∈ R^{B×Nv×512}`, token caption và token summary.
2. **SMIO** tinh chỉnh token ảnh `V → V'`, có điều kiện theo vector toàn cục của summary (token EOS). Caption **không bao giờ** đi vào SMIO.
3. `V'` đi qua lớp TSE để ra đặc trưng ảnh tinh chỉnh. Đặc trưng gallery là `0.7 · ảnh + 0.3 · summary`.
4. Tổng loss:

   ```
   L = L_BGE + L_TSE + L_H-TCAW
   ```

   - `L_BGE`, `L_TSE`: loss căn chỉnh toàn cục và loss TSE (mặc định là `TAL`, kế thừa từ RDE/CECA).
   - `L_H-TCAW`: loss căn chỉnh ba chiều summary–text–image, có trọng số theo từng mẫu.

### 2.2. SMIO ([model/smio.py](2026-CVPR-CECA/model/smio.py))

SMIO coi summary là **một cách diễn giải ngữ nghĩa của ảnh**, không phải một phương thức ngang hàng với ảnh. Vì vậy SMIO không dùng cross-attention ảnh–summary và không cộng thẳng đặc trưng summary vào token ảnh. Với `R` kênh low-rank:

```
v̂   = LayerNorm(V)                          # [B, Nv, D]
m   = tanh( W_s · LayerNorm(s) )             # [B, R]   — điều biến từ summary (s = token EOS của summary)
e   = v̂ · Aᵀ                                 # [B, Nv, R] — "bằng chứng thị giác" theo R hướng nguồn
Δ   = (e ⊙ m) · B                            # [B, Nv, D]
V'  = V + η · Dropout(Δ)
```

- `A` (source directions), `B` (target directions) và `W_s` (summary directions) đều có kích thước `R × D`. `B` được khởi tạo nhỏ (×0.01), nên lúc đầu SMIO gần như là phép đồng nhất.
- **Tính an toàn trước ảo giác (hallucination):** phần hiệu chỉnh trên kênh `r` là `m_r(S) · (v̂ᵀ a_r) · b_r`. Nếu ảnh không có bằng chứng theo hướng `a_r` (tức `v̂ᵀ a_r ≈ 0`), summary dù điều biến mạnh đến đâu cũng không tạo ra được hiệu chỉnh. Unit test `test_visual_evidence_safety_when_source_projection_is_zero` kiểm tra đúng tính chất này.
- SMIO **không phải FiLM** (không có dạng `γ(S)·V + β(S)`).
- Số tham số của SMIO là `3·R·D + 4·D`: R=8 → ~14.3K, R=16 → ~26.6K, R=32 → ~51.2K, R=64 → ~100.4K tham số.
- Biến thể `static_low_rank` dùng cùng toán tử nhưng cố định `m = 1`, tức bỏ điều biến từ summary. Biến thể này dùng để ablation.

### 2.3. H-TCAW ([model/tcaw.py](2026-CVPR-CECA/model/tcaw.py))

Loss CAWL của CECA có ba thành phần cho mỗi mẫu `i`: `L_s2t` (summary→text), `L_s2v` (summary→image) và `L_t2v` (text↔image). H-TCAW gộp chúng lại:

```
L_H-TCAW = mean_i [ w_i · (L_s2t,i + L_s2v,i) + (1 − w_i) · L_t2v,i ]
```

Trọng số `w_i` là trọng số **lai** giữa hai nguồn tin cậy:

1. **Tin cậy toàn cục (CAWL):** `α_cawl = sqrt(p_s2t · p_s2v)`, trong đó `p_s2t`, `p_s2v` là xác suất của cặp dương trong ma trận tương đồng toàn cục.
2. **Tin cậy tam giác ở mức token (chế độ `hybrid_bc`):** với các token hợp lệ (bỏ BOS/EOS/padding của văn bản và CLS của ảnh):
   ```
   P_st = softmax(s·tᵀ / τ)      # summary → text, trực tiếp
   P_sv = softmax(s·vᵀ / τ)      # summary → image
   P_vt = softmax(v·tᵀ / τ)      # image → text
   P̃_st = P_sv · P_vt            # summary → text, gián tiếp qua ảnh
   c_k  = Σ_j sqrt(P_st[k,j] · P̃_st[k,j])       # hệ số Bhattacharyya cho từng token summary k
   α_tri = mean_k c_k  (detach, không truyền gradient)
   ```
   Một token summary được tin cậy khi đường trực tiếp summary→text và đường gián tiếp summary→image→text cùng chỉ về một chỗ.
3. **Trộn:**
   ```
   w = normalize( (1 − β) · normalize(α_cawl) + β · normalize(α_tri) )   # normalize: chia cho tổng batch
   ```
   `β = tcaw_blend_weight` (mặc định 0.30), `τ = tcaw_token_temperature` (mặc định 0.07).

Ngoài `hybrid_bc` (khuyến nghị), code còn hai chế độ để so sánh. `cawl` chỉ dùng tin cậy toàn cục, tương đương CECA. `triangular_jsd` dùng Jensen–Shannon thay cho Bhattacharyya, rồi đưa qua gate tương đối được kẹp trong `[0.2, 5.0]`.

---

## 3. Cài đặt môi trường

Yêu cầu: Python ≥ 3.9, GPU NVIDIA có CUDA. Mô hình chạy ở fp16, nên cần GPU từ kiến trúc Turing (T4, sm_75) trở lên.

```bash
# 1) PyTorch: chọn bản đúng với CUDA của máy, xem https://pytorch.org
pip install torch torchvision

# 2) Các thư viện còn lại
pip install ftfy regex prettytable easydict pyyaml scipy scikit-learn tensorboard pillow
```

**Trọng số CLIP ViT-B/16:**
- Nếu có Internet, để mặc định `--pretrain_choice ViT-B/16`, code sẽ tự tải về.
- Nếu không có Internet, tải sẵn file `ViT-B-16.pt` rồi truyền `--pretrain_choice /đường/dẫn/ViT-B-16.pt`.

---

## 4. Chuẩn bị dữ liệu

### 4.1. Cấu trúc thư mục dataset

`--root_dir` phải trỏ tới **thư mục cha** chứa các thư mục dataset. Tên thư mục dataset phải đúng như sau:

```
<root_dir>/
├── RSTPReid/
│   ├── imgs/                    # ảnh
│   └── data_captions.json       # annotation (id, img_path, captions, split)
├── CUHK-PEDES/
│   ├── imgs/
│   └── reid_raw.json
└── ICFG-PEDES/
    ├── imgs/
    └── ICFG-PEDES.json
```

### 4.2. File summary (chat JSON)

Mỗi ảnh cần một summary do MLLM sinh ra. Với RSTPReid, file đã có sẵn ở [data/RSTP_CECA.json](2026-CVPR-CECA/data/RSTP_CECA.json) (20.505 mục). Mỗi mục có dạng:

```json
{
  "id": 0,
  "img_path": "0000_c14_0031.jpg",
  "captions": ["The man is wearing a grey jacket ..."],
  "split": "train",
  "dialogue": [{"summary": "The man in the image is a strong man wearing a grey jacket ..."}]
}
```

Code ghép summary với ảnh qua `img_path` (hoặc `file_path` / `image_path`) và lấy trường `summary` trong `dialogue`. Đường dẫn file JSON được truyền bằng `--chat_json_map`:

```bash
--chat_json_map '{"RSTPReid": "/abs/path/2026-CVPR-CECA/data/RSTP_CECA.json"}'
```

Nên bật `--require_chat`: khi một ảnh không tìm thấy summary, quá trình train sẽ dừng ngay với lỗi `KeyError: Chat not found`, thay vì âm thầm train với summary rỗng.

> Các dataset khác dùng file tương ứng: `CUHK-PEDES_CECA.json` cho CUHK-PEDES và `ICFG-PEDES_CECA.json` cho ICFG-PEDES. Hai file này không có sẵn trong repo, bạn cần tự chuẩn bị.

---

## 5. Kiểm tra nhanh bằng unit test

Nên chạy bước này trước khi train, để chắc chắn SMIO và H-TCAW hoạt động đúng. Bước này chạy được trên CPU, mất vài giây:

```bash
cd 2026-CVPR-CECA
python -m unittest discover -s tests -v
```

Kết quả mong đợi: `Ran 30 tests ... OK`, gồm 8 test SMIO và 22 test H-TCAW. Các test kiểm tra:

- **SMIO:** shape; `η = 0` cho ra phép đồng nhất; gradient đến được cả 3 bộ hướng; cùng ảnh nhưng khác summary thì output khác nhau; `static_low_rank` bỏ qua summary; caption không đi vào SMIO; tính an toàn bằng chứng thị giác.
- **H-TCAW:** masked softmax không sinh NaN (kể cả dưới autocast); mask bỏ BOS/EOS/padding; đường đi nhất quán cho confidence bằng 1; trọng số batch có tổng bằng 1; `α` bị detach trong `hybrid_bc`; output không đổi khi thêm padding.

---

## 6. Huấn luyện trên máy local / server

### 6.1. Lệnh chuẩn: SMIO + H-TCAW trên RSTPReid

Đây là đúng cấu hình mà notebook Kaggle dùng:

```bash
cd 2026-CVPR-CECA

DATASET=RSTPReid
ROOT_DIR=/path/to/datasets          # thư mục chứa RSTPReid/
CHAT_JSON=$(pwd)/data/RSTP_CECA.json

CUDA_VISIBLE_DEVICES=0 python train.py \
  --config_file configs/smio.yaml \
  --mixer_type smio \
  --smio_rank 8 --smio_eta 0.10 --smio_dropout 0.10 \
  --tcaw_confidence_mode hybrid_bc \
  --tcaw_token_temperature 0.07 \
  --tcaw_blend_weight 0.30 \
  --use_adaptive_gate \
  --dataset_name $DATASET \
  --root_dir $ROOT_DIR \
  --chat_json_map "{\"$DATASET\": \"$CHAT_JSON\"}" \
  --require_chat \
  --chat_dir chats --chat_exts ".txt,.json" \
  --pretrain_choice ViT-B/16 \
  --name CECA_${DATASET}_smio \
  --output_dir logs \
  --loss_names TAL+smio_sr0.3_tau0.015_margin0.1_n0.0 \
  --img_aug --txt_aug \
  --batch_size 64 --test_batch_size 256 \
  --sampler random --num_instance 4 \
  --select_ratio 0.3 --tau 0.015 --margin 0.1 \
  --noisy_rate 0.0 --noisy_file ./noiseindex/${DATASET}_0.0.npy \
  --num_epoch 60 --num_workers 4 --seed 1 \
  --log_period 100 --eval_period 1
```

Lưu ý:
- `--loss_names` **phải chứa** tên loss gốc (`TAL`, `TRL`, `InfoNCE` hoặc `SDM`) đứng trước dấu `+`. Phần sau dấu `+` chỉ là nhãn, được dùng để đặt tên thư mục log.
- Với `--noisy_rate 0.0`, file `noise index` không cần tồn tại. Để chạy thí nghiệm có nhiễu, đặt `--noisy_rate 0.2` (hoặc `0.5` / `0.8`); file tương ứng đã có sẵn trong `noiseindex/`.
- Trên Windows (PowerShell), thay `\` cuối dòng bằng backtick `` ` ``. Chuỗi JSON của `--chat_json_map` cần được đặt trong dấu nháy đơn.

### 6.2. Cách YAML và tham số dòng lệnh phối hợp

File trong `configs/*.yaml` chỉ đặt **giá trị mặc định**. Mọi tham số truyền trên dòng lệnh đều **ghi đè** YAML. Ví dụ, `configs/smio.yaml` ghi `RANK: 8`, nhưng nếu truyền `--smio_rank 32` thì mô hình dùng R = 32. Các khoá YAML được ánh xạ như sau:

| YAML | Tham số dòng lệnh |
|---|---|
| `MODEL.MIXER_TYPE` | `--mixer_type` |
| `MODEL.TCAW.ENABLED` | `--tcaw_enabled` / `--no_tcaw` |
| `MODEL.TCAW.CONFIDENCE_MODE` | `--tcaw_confidence_mode` |
| `MODEL.TCAW.TOKEN_TEMPERATURE` | `--tcaw_token_temperature` |
| `MODEL.TCAW.BLEND_WEIGHT` | `--tcaw_blend_weight` |
| `SMIO.RANK` / `ETA` / `DROPOUT` | `--smio_rank` / `--smio_eta` / `--smio_dropout` |

### 6.3. Các tham số quan trọng

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--mixer_type` | `bcm` (YAML smio → `smio`) | Bộ tinh chỉnh gallery: `bcm` (CECA gốc), `none`, `static_low_rank`, `smio` |
| `--smio_rank` | 8 | Số kênh low-rank `R` của SMIO |
| `--smio_eta` | 0.10 | Hệ số `η` của phần hiệu chỉnh; `η = 0` cho ra phép đồng nhất. Notebook giới hạn trong `[0, 0.30]` |
| `--smio_dropout` | 0.10 | Dropout trên `Δ` |
| `--tcaw_confidence_mode` | `hybrid_bc` | `hybrid_bc` (H-TCAW), `triangular_jsd`, `cawl` |
| `--tcaw_token_temperature` | 0.07 | Nhiệt độ `τ` của softmax token-level |
| `--tcaw_blend_weight` | 0.30 | `β`: tỉ lệ đóng góp của tin cậy tam giác so với CAWL |
| `--no_tcaw` | — | Tắt H-TCAW, quay về loss CAWL gốc của CECA |
| `--use_adaptive_gate` | tắt | Bật adaptive gate trong lớp TSE (cấu hình chính có bật) |
| `--lr` | 1e-5 | lr của backbone CLIP. SMIO và các lớp TSE dùng lr cố định 1e-3 (đặt trong `solver/build.py`) |
| `--num_epoch` | 60 | Optimizer Adam, scheduler cosine, warmup 5 epoch |

### 6.4. Kết quả đầu ra

Mỗi lần chạy tạo một thư mục `<output_dir>/<dataset_name>/<thời_gian>_<name>_<loss_names>/` gồm:

- `train_log.txt`: toàn bộ log, gồm tham số, loss và bảng R1/R5/R10/mAP/mINP sau mỗi epoch.
- `configs.yaml`: toàn bộ tham số của lần chạy, dùng lại khi chạy `test.py`.
- `best.pth`: checkpoint có **R1 cao nhất của hàng `BGE+TSE`** trên tập test.
- `last.pth`: checkpoint ở epoch cuối.
- `events.out.tfevents.*`: log TensorBoard.

Sau khi train xong, `train.py` tự đánh giá lại cả `best.pth` và `last.pth`, rồi in bảng kết quả cuối vào log.

---

## 7. Huấn luyện trên Kaggle (GPU T4)

Kaggle đã ngừng hỗ trợ P100, nên hãy chọn **Settings → Accelerator → GPU T4 x2**. Code chỉ train trên 1 GPU.

### 7.1. Chuẩn bị input cho notebook

Thêm các mục sau làm **Input** của notebook (dạng dataset hoặc file zip/tar, notebook tự giải nén):

1. **Mã nguồn**: thư mục `2026-CVPR-CECA/`, hoặc file zip của thư mục đó.
2. **Dataset**: thư mục `RSTPReid/` có `imgs/` và `data_captions.json`.
3. **Summary JSON**: `RSTP_CECA.json`. File này đã có trong `data/` của mã nguồn, notebook tự tìm thấy.
4. *(Tuỳ chọn)* `ViT-B-16.pt`. Nếu không có, cần bật Internet để tải CLIP.

### 7.2. Notebook phương pháp chính

Mở [kaggle_ceca_p100_train.ipynb](2026-CVPR-CECA/kaggle_ceca_p100_train.ipynb) rồi bấm **Run All**. Notebook này dùng được trên T4: bước cài lại torch chỉ chạy khi phát hiện P100, nên trên T4 sẽ được bỏ qua. Các bước trong notebook:

| Mục | Việc làm |
|---|---|
| 0 | Kiểm tra GPU |
| 1 | Tạo đường dẫn, giải nén input |
| 2 | Tìm mã nguồn, chép sang `/kaggle/working/CECA`, ghi lại bản SMIO/H-TCAW, rồi kiểm tra các đoạn code bắt buộc có mặt |
| 3 | Cài thư viện còn thiếu, chạy thử CUDA |
| 4 | **Cấu hình chính**: `DATASET_NAME`, `MIXER_TYPE`, `SMIO_RANK`, `SMIO_ETA`, `EXPERIMENTS`, … |
| 5 | Tự tìm dataset, summary JSON và trọng số CLIP |
| 7–8 | Dựng lệnh `train.py` rồi chạy (log được in trực tiếp ra màn hình) |
| 9 | In phần cuối `train_log.txt` và các scalar TensorBoard |
| 10 | Nén log/checkpoint thành `ceca_logs_<dataset>.zip` để tải về |

Muốn chạy thêm baseline để so sánh, thêm tên thí nghiệm vào biến `EXPERIMENTS` ở mục 4, ví dụ `EXPERIMENTS = ['smio', 'bcm']`. Các tên hợp lệ là `bcm`, `no_mixer`, `static_low_rank` và `smio`.

> Một phiên Kaggle bị giới hạn 12 giờ. Sau epoch đầu tiên, hãy xem `Time per batch` trong log để ước lượng tổng thời gian 60 epoch.

---

## 8. Các cấu hình và thí nghiệm so sánh

| Thí nghiệm | Lệnh (thay cho các tham số tương ứng ở mục 6.1) | Mixer gallery | Loss căn chỉnh summary |
|---|---|---|---|
| CECA gốc | `--config_file configs/ceca_baseline.yaml --mixer_type bcm` | BCM | CAWL |
| H-TCAW + BCM | `--config_file configs/tcaw.yaml --mixer_type bcm` | BCM | H-TCAW |
| Không mixer | `--config_file configs/tcaw.yaml --mixer_type none` | — | H-TCAW |
| Low-rank tĩnh | `--config_file configs/tcaw.yaml --mixer_type static_low_rank` | SMIO với `m = 1` | H-TCAW |
| **SMIO + H-TCAW (đề xuất)** | `--config_file configs/smio.yaml --mixer_type smio` | **SMIO** | **H-TCAW** |
| SMIO + CAWL | `--config_file configs/smio.yaml --mixer_type smio --no_tcaw` | SMIO | CAWL |
| SMIO + TCAW-JSD | `... --tcaw_confidence_mode triangular_jsd` | SMIO | TCAW (JSD) |

Bảng này giúp tách riêng đóng góp của từng thành phần:
- So **Low-rank tĩnh** với **SMIO** để thấy vai trò của điều biến từ summary.
- So **SMIO + CAWL** với **SMIO + H-TCAW** để thấy vai trò của H-TCAW.

---

## 9. Ablation study: rank R của SMIO

Thư mục [ablation_study/](2026-CVPR-CECA/ablation_study/) có 4 notebook Kaggle (đã chỉnh cho T4), mỗi notebook chạy một giá trị R trên RSTPReid:

| Notebook | R |
|---|---|
| [ablation_smio_rank_R8_RSTPReid.ipynb](2026-CVPR-CECA/ablation_study/ablation_smio_rank_R8_RSTPReid.ipynb) | 8 |
| [ablation_smio_rank_R16_RSTPReid.ipynb](2026-CVPR-CECA/ablation_study/ablation_smio_rank_R16_RSTPReid.ipynb) | 16 |
| [ablation_smio_rank_R32_RSTPReid.ipynb](2026-CVPR-CECA/ablation_study/ablation_smio_rank_R32_RSTPReid.ipynb) | 32 |
| [ablation_smio_rank_R64_RSTPReid.ipynb](2026-CVPR-CECA/ablation_study/ablation_smio_rank_R64_RSTPReid.ipynb) | 64 |

- Ngoài R, mọi tham số khác giữ nguyên để so sánh công bằng: η = 0.10, dropout = 0.10, `hybrid_bc`, β = 0.30, τ = 0.07, seed 1, 60 epoch, batch 64.
- Log của mỗi rank nằm riêng trong `ceca_logs_ablation/smio_rank_R{R}/`. Notebook kiểm tra `train_log.txt` có đúng `smio_rank=R` không.
- Mục 10 của mỗi notebook in bảng kết quả, rồi lưu `ablation_smio_rank_R{R}_RSTPReid.json`. File này gồm: epoch validation tốt nhất, kết quả test của `best.pth`/`last.pth` cho BGE/TSE/BGE+TSE, số tham số, thời gian mỗi batch, bộ nhớ GPU cao nhất và tên GPU.

Chạy trên máy local chỉ cần đổi `--smio_rank` trong lệnh ở mục 6.1:

```bash
for R in 8 16 32 64; do
  python train.py --config_file configs/smio.yaml --mixer_type smio --smio_rank $R \
    --name CECA_RSTPReid_smio_R$R ...   # các tham số còn lại giống mục 6.1
done
```

---

## 10. Đánh giá checkpoint

```bash
cd 2026-CVPR-CECA
python test.py \
  --config_file logs/RSTPReid/<thư_mục_run>/configs.yaml \
  --checkpoint best.pth,last.pth
```

- `--config_file` là file `configs.yaml` mà `train.py` đã lưu. Mô hình được dựng lại với đúng `mixer_type`, `smio_rank`, … của lần train đó.
- `--output_dir` (tuỳ chọn) dùng khi đã chuyển checkpoint sang thư mục khác.
- Kết quả in ra có ba hàng t2i:
  - `BGE`: đặc trưng toàn cục.
  - `TSE`: đặc trưng token selection (gallery = 0.7·ảnh + 0.3·summary).
  - `BGE+TSE`: trung bình hai ma trận tương đồng trên. **Đây là kết quả chính để báo cáo.**

---

## 11. Đọc log và các chỉ số theo dõi

Xem bằng TensorBoard:

```bash
tensorboard --logdir logs
```

| Nhóm | Chỉ số | Cách đọc |
|---|---|---|
| Loss | `bge_loss`, `tse_loss`, `merge_loss` (= `loss_tcaw`), `loss_total` | `merge_loss` là `L_H-TCAW` |
| SMIO | `smio/delta_to_visual_ratio` | Độ lớn hiệu chỉnh `‖η·Δ‖ / ‖V‖`. Phải nhỏ hơn 1 nhiều, vì SMIO chỉ là một hiệu chỉnh dư (residual). Nếu tăng đều qua các epoch, hãy giảm `η` |
| SMIO | `smio/input_output_cosine` | Độ tương đồng cosine giữa V và V' sau pooling. Giá trị gần 1 nghĩa là SMIO chỉ hiệu chỉnh nhẹ, đúng như thiết kế |
| SMIO | `smio/modulation_mean/std/min/max` | Phân bố của `m = tanh(·)`. Nếu `std ≈ 0` thì summary gần như không điều biến gì |
| H-TCAW | `alpha_cawl_*`, `alpha_tri_*` | Hai nguồn tin cậy trước khi trộn |
| H-TCAW | `weight_hybrid_*` | Trọng số cuối cùng (tổng trong batch ≈ 1, nên mean ≈ 1/B) |
| H-TCAW | `bhattacharyya_overlap_*`, `direct_indirect_cosine_mean` | Mức nhất quán giữa đường trực tiếp và đường gián tiếp qua ảnh |
| H-TCAW | `summary/query/image_valid_tokens_mean` | Số token hợp lệ sau khi áp mask; giúp kiểm tra tokenizer và summary |

---

## 12. Lỗi thường gặp

| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `KeyError: Chat not found for: ...` | Ảnh không có summary trong JSON. Kiểm tra lại đường dẫn `--chat_json_map` và kiểm tra `img_path` trong JSON có khớp tên ảnh không |
| `RuntimeError: '.../data_captions.json' is not available` | `--root_dir` đang trỏ sai. Nó phải là thư mục **cha** của `RSTPReid/` |
| `No valid content tokens after removing padding/BOS/EOS` | Có summary hoặc caption rỗng. Bật `--require_chat` và làm sạch file JSON |
| `no kernels for sm_60` / `CUDA error: no kernel image` | Bản torch không hỗ trợ GPU đang dùng (ví dụ P100 với torch mới). Trên Kaggle, hãy chuyển sang T4 |
| CUDA out of memory | Giảm `--test_batch_size` (ví dụ 128), sau đó mới tính đến giảm `--batch_size` |
| `ImportError` liên quan PIL | Cài lại Pillow: `pip install --force-reinstall pillow==10.4.0` |
| `--smio_rank` truyền vào nhưng có vẻ không có tác dụng | Kiểm tra `configs.yaml` của run, hoặc tìm dòng `smio_rank=` trong `train_log.txt`. Tham số dòng lệnh luôn ghi đè YAML |

---

## Giấy phép & ghi nhận

- Giấy phép: [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0).
- Mã nguồn được phát triển dựa trên [IRRA](https://github.com/anosorae/IRRA) (Apache 2.0) và CECA (CVPR 2026).
