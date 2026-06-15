# Cải tiến WeCLIP với DINOv2 và Self-Training cho WSSS trên Pascal VOC 2012

Repository chứa mã nguồn của bốn biến thể trong đồ án và các notebook train, infer sẵn sàng chạy.

## 1. Các biến thể

| Tên trong báo cáo | Thư mục | Mô tả ngắn |
|---|---|---|
| WeCLIP | `WeCLIP/` | Phương pháp cơ sở, chỉ dùng CLIP frozen |
| DenseWeCLIP | `DenseWeCLIP/` | Thêm nhánh DINOv2 frozen song song với CLIP |
| ReWeCLIP | `ReWeCLIP/` | Self-training cập nhật pseudo labels theo độ tin cậy |
| DenseRe-WeCLIP | `DenseRe-WeCLIP/` | Kết hợp DINOv2 và self-training |

## 2. Cấu trúc thư mục

```
code đồ án upload github/
├── WeCLIP/              mã nguồn biến thể cơ sở
├── DenseWeCLIP/         mã nguồn biến thể DINOv2
├── ReWeCLIP/            mã nguồn biến thể self-training
├── DenseRe-WeCLIP/      mã nguồn biến thể kết hợp
├── train_notebooks/     notebook huấn luyện sẵn sàng chạy
├── infer_notebooks/     notebook inference sẵn sàng chạy
├── .gitignore
└── README.md
```

## 3. Notebook sẵn có, chạy được ngay

Mỗi biến thể đã có sẵn một notebook train và một notebook infer, đặt trong các thư mục tương ứng:

- `train_notebooks/WeCLIP.ipynb`, `train_notebooks/DenseWeCLIP.ipynb`, `train_notebooks/ReWeCLIP.ipynb`, `train_notebooks/DenseRe-WeCLIP.ipynb`
- `infer_notebooks/WeCLIP.ipynb`, `infer_notebooks/DenseWeCLIP.ipynb`, `infer_notebooks/ReWeCLIP.ipynb`, `infer_notebooks/DenseRe-WeCLIP.ipynb`

Đây là cách dùng được khuyến nghị để tái lập kết quả thí nghiệm nhanh nhất. Các notebook được viết cho nền tảng có GPU như Kaggle hoặc Google Colab và **tự thiết lập toàn bộ từ đầu**, cụ thể:

- Tự **tải mã nguồn của biến thể cùng dataset Pascal VOC 2012 và trọng số CLIP ViT-B/16 trực tiếp từ Hugging Face**, kèm checkpoint đã huấn luyện đối với notebook infer.
- Tự dựng môi trường conda với Python 3.8, PyTorch 1.13.1 và CUDA 11.7.
- Tự tải DINOv2 qua `torch.hub` ở lần chạy đầu đối với DenseWeCLIP và DenseRe-WeCLIP.
- Tự huấn luyện hoặc inference rồi hiển thị kết quả.

Vì vậy khi chạy bằng notebook, bạn **không cần clone hay tải mã nguồn trong các subfolder của repository này, cũng không cần tự cài đặt dataset hay trọng số theo Mục 4**. Chỉ cần mở notebook trên Kaggle hoặc Colab có GPU, đảm bảo có internet, và chạy lần lượt các cell. Trường `HF_TOKEN` trong notebook đã được để trống, bạn chỉ cần điền token Hugging Face của mình nếu muốn truy cập repository riêng tư.

Các subfolder mã nguồn `WeCLIP/`, `DenseWeCLIP/`, `ReWeCLIP/`, `DenseRe-WeCLIP/` được giữ kèm để tham khảo và để chạy thủ công trên máy cục bộ. Nếu chọn cách chạy thủ công này, hãy làm theo Mục 4, 5 và 6.

## 4. Chạy thủ công trên máy cục bộ: các file cần cài đặt và vị trí copy

Phần này chỉ cần khi bạn chạy mã nguồn trực tiếp thay vì dùng notebook ở Mục 3. Mã nguồn trong repository không kèm các file nặng tải từ nguồn ngoài, nên cần chuẩn bị các thành phần sau.

### 4.1. Trọng số CLIP ViT-B/16

Bắt buộc cho cả bốn biến thể. Tải file `ViT-B-16.pt` từ link chính thức của OpenAI:

```
https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
```

Copy vào thư mục `pretrained/` của từng biến thể:

```
<tên biến thể>/pretrained/ViT-B-16.pt
```

### 4.2. Dataset Pascal VOC 2012 kèm augmented annotations

Bắt buộc cho cả bốn biến thể. Tải và giải nén:

```bash
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
tar -xvf VOCtrainval_11-May-2012.tar
```

Tải thêm augmented annotations `SegmentationClassAug` từ SBD và giải nén vào `VOCdevkit/VOC2012`. Cấu trúc cuối cùng:

```
VOCdevkit/
└── VOC2012
    ├── Annotations
    ├── ImageSets
    ├── JPEGImages
    ├── SegmentationClass
    ├── SegmentationClassAug
    └── SegmentationObject
```

Chỉ cần một bản dataset duy nhất dùng chung, không phải sao chép cho từng biến thể. Đường dẫn được khai báo trong config.

### 4.3. Trọng số DINOv2

Chỉ cần cho DenseWeCLIP và DenseRe-WeCLIP. Không phải tải thủ công. Ở lần chạy đầu, mã nguồn tự `git clone` DINOv2 và tải trọng số `dinov2_vitl14_reg` qua `torch.hub`, chỉ cần có internet.

### 4.4. Checkpoint đã huấn luyện cho inference

Để chạy inference, cần một checkpoint `.pth`. Bạn có thể tự huấn luyện hoặc dùng checkpoint đã có, ví dụ `WeCLIP_model_iter_30000.pth`.

## 5. Chỉnh config

Trước khi chạy, sửa ba đường dẫn trong `<tên biến thể>/configs/voc_attn_reg.yaml`:

1. `dataset.root_dir` trỏ tới `your/path/VOCdevkit/VOC2012`
2. `dataset.name_list_dir` trỏ tới `your/path/<tên biến thể>/datasets/voc`
3. `clip_init.clip_pretrain_path` trỏ tới `your/path/<tên biến thể>/pretrained/ViT-B-16.pt`

## 6. Chạy bằng dòng lệnh

```bash
# huấn luyện trên VOC
python scripts/dist_clip_voc.py --config your/path/configs/voc_attn_reg.yaml

# inference trên VOC
python test_msc_flip_voc.py --model_path your/path/WeCLIP_model_iter_30000.pth
```

## 7. Bảng tóm tắt thành phần cần tải

| Biến thể | CLIP ViT-B/16 | VOC2012 kèm Aug | DINOv2 ViT-L/14 |
|---|:---:|:---:|:---:|
| WeCLIP | Cần | Cần | Không |
| DenseWeCLIP | Cần | Cần | Tự động qua torch.hub |
| ReWeCLIP | Cần | Cần | Không |
| DenseRe-WeCLIP | Cần | Cần | Tự động qua torch.hub |
