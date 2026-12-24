# sam3-find

Công cụ dòng lệnh dùng SAM3 để gán label YOLO nháp từ tên đối tượng. Không cần file config, agent, API key hay tải ảnh lên mạng.

Người dùng cần kiểm tra lại label được tạo và bổ sung các đối tượng bị bỏ sót trước khi huấn luyện.

## Cài đặt

Yêu cầu Python 3.12, GPU NVIDIA hỗ trợ CUDA và file checkpoint `sam3.pt`.

```bash
uv tool install /duong-dan/toi/sam3-find
```

Khi mã nguồn có bản cập nhật, chạy lại với `--force`:

```bash
uv tool install --force /duong-dan/toi/sam3-find
```

## Bắt đầu nhanh

Chuyển vào thư mục dự án có sẵn ảnh trong `datasets/images/`.

```bash
export SAM3_CHECKPOINT=/duong-dan/toi/sam3.pt
sam3-find --check
sam3-find pothole --preview 2
sam3-find pothole
```

Với một dự án mới cần nhiều class, truyền toàn bộ tên đối tượng ngay từ lần gán label đầu tiên:

```bash
sam3-find pothole "manhole cover"
```

## Cú pháp và tùy chọn

```text
sam3-find [-h] [--threshold THRESHOLD] [--preview N]
          [--checkpoint PATH] [--check]
          [OBJECT ...]
```

- `OBJECT`: tên đối tượng cần tìm, đồng thời là tên class và cụm từ gửi cho SAM3; thứ tự là class id (`0`, `1`, ...). Không được để trống hoặc trùng tên khi bỏ qua hoa thường.
- `--threshold THRESHOLD`: score thấp nhất để giữ box, từ `0.1` đến `1` (mặc định `0.5`). Ngưỡng thấp hơn như `0.4` giúp giảm số đối tượng bị bỏ sót nhưng làm tăng số box sai.
- `--preview N`: vẽ box lên `N` ảnh đầu trong `work/preview/`, không tạo label và không kiểm tra hay ghi `datasets/data.yaml`.
- `--checkpoint PATH`: đường dẫn tới `sam3.pt`; hỗ trợ mở rộng `~`. Nếu không truyền, công cụ đọc biến môi trường `SAM3_CHECKPOINT`. Công cụ không đọc file `.env`.
- `--check`: kiểm tra GPU, checkpoint và thư mục `datasets/images/`. Không dùng chung với `OBJECT` hoặc `--preview`.
- `-h`, `--help`: hiển thị hướng dẫn dòng lệnh.

Các tên lệnh cũ (`run`, `preview`, `doctor`, `init`, `compile`) không được dùng ở đầu dòng; công cụ báo lỗi và hiển thị lệnh đúng.

## Cấu trúc thư mục

- `datasets/images/`: ảnh đầu vào (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`). Hai ảnh trùng tên gốc (ví dụ `a.jpg` và `a.png`) gây lỗi.
- `datasets/labels/`: file label YOLO đầu ra (`*.txt`). Ảnh không có box tạo file rỗng. Ảnh lỗi không có file label và được thử lại ở lần chạy sau.
- `datasets/data.yaml`: ghi ở lượt gán label đầu tiên để khóa class id. Nếu `datasets/labels/` đã có file `.txt` mà thiếu `data.yaml`, công cụ từ chối chạy. File có sẵn không bị ghi đè; nếu khác danh sách hoặc thứ tự `OBJECT`, công cụ dừng và in cả hai thứ tự.
- `work/cache/`: cache box thô theo ảnh, cùng định dạng với `anno-sam3` (`work/cache/datasets/<ten-anh>.json`).
- `work/preview/`: ảnh vẽ box khi chạy `--preview N`.

## Gán lại label với threshold khác

`sam3-find` không ghi đè file `.txt` đã tồn tại trong `datasets/labels/`, nên đổi `--threshold` không tác động tới ảnh đã có label.

Để gán lại với threshold mới:

1. Xóa các file `.txt` cần gán lại trong `datasets/labels/`.
2. Chạy lại `sam3-find OBJECT --threshold NEW_THRESHOLD`.

Cache trong `work/cache/` được giữ nguyên và tái sử dụng, nên lượt chạy lại không gọi lại SAM3 trên những cụm từ đã có trong cache.

## Chọn cụm từ

- Dùng danh từ tiếng Anh ngắn.
- Đặt cụm nhiều từ trong dấu ngoặc kép, ví dụ `"manhole cover"`. Gõ `manhole cover` không ngoặc kép tạo thành hai class riêng (`0 = manhole`, `1 = cover`); kiểm tra dòng `Classes:` in ở đầu lượt chạy.

## Kết quả đo và giới hạn

Lần đo đầu dùng 100 ảnh đường chưa dùng khi chọn cụm từ, với 94 ổ gà và IoU ≥ 0,5. Hai dòng đầu dùng ngưỡng `0.4`.

| Cấu hình | Đúng | Sai | F1 |
|---|---:|---:|---:|
| 4 cụm từ từ `compile` (`anno-sam3`) | 66 | 99 | 0,51 |
| Một cụm từ `pothole` | 67 | 56 | 0,62 |
| 4 cụm từ + judge Gemini, threshold tối ưu (`0.7`) | 54 | 20 | 0,64 |
| Một cụm từ `pothole`, threshold tối ưu (`0.5`) | 61 | 26 | 0,67 |

Hai ngưỡng tối ưu trong bảng trên được chọn trên chính tập ảnh dùng để tính kết quả, nên F1 ở hai cấu hình này chỉ mang tính tham khảo.

Lần đo thứ hai dùng 100 ảnh chưa từng được sử dụng trước đó, với 108 ổ gà, IoU ≥ 0,5 và một cụm từ `pothole`. Cả hai ngưỡng được ấn định trước khi chạy.

| Ngưỡng | Đúng | Sai | Bỏ sót | F1 |
|---|---:|---:|---:|---:|
| `0.4` | 80 | 82 | 28 | 0,59 |
| `0.5` | 72 | 41 | 36 | 0,65 |

Cả hai lần đo chỉ đánh giá đối tượng ổ gà.

Trên RTX 3050 Laptop 4 GB, với một cụm từ và ảnh kích thước khoảng 3680 × 2760 pixel, thời gian xử lý mỗi ảnh có trung vị 10 giây, trung bình 11,4 giây và tối đa 31 giây. Các số liệu này chưa tính thời gian nạp mô hình.

## Công cụ đánh giá

Thư mục `tools/` có hai script so sánh label với tập chuẩn `TRUTH` (gồm `data.yaml` và `labels/`), ghép class theo tên:

```bash
uv run --project /duong-dan/toi/sam3-find python /duong-dan/toi/sam3-find/tools/score.py PROJECT TRUTH [--ignore NAME ...]
uv run --project /duong-dan/toi/sam3-find python /duong-dan/toi/sam3-find/tools/visualize.py PROJECT TRUTH OUT [--ignore NAME ...]
```
