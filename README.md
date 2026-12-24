# anno

Công cụ dòng lệnh dùng SAM3 để tạo mask dạng đa giác YOLO và box nháp từ danh sách class trong `datasets/data.yaml`. Không cần API key hay tải ảnh lên mạng.

Kiểm tra và chỉnh sửa mask hoặc box trước khi huấn luyện model.

## Cài đặt

Yêu cầu Python 3.12, GPU NVIDIA hỗ trợ CUDA và file checkpoint `sam3.pt`.

```bash
uv tool install /duong-dan/toi/anno
```

Khi cập nhật mã nguồn, chạy lại với `--force`:

```bash
uv tool install --force /duong-dan/toi/anno
```

## Bắt đầu nhanh

Chạy trong thư mục dự án:

```bash
export SAM3_CHECKPOINT=/duong-dan/toi/sam3.pt
anno init        # chép ảnh vào datasets/images/ và sửa datasets/data.yaml
anno doctor
anno preview 5
anno mask
anno box
anno visual
anno zip
```

## Danh sách lệnh

- `anno help` (hoặc `anno`, `anno -h`, `anno --help`): hiển thị hướng dẫn.
- `anno init`: tạo `datasets/images`, `datasets/masks`, `datasets/labels` và file mẫu `datasets/data.yaml` (không thay đổi file đã có).
- `anno doctor [--checkpoint PATH]`: kiểm tra GPU, checkpoint, `datasets/data.yaml` và `datasets/images`.
- `anno preview [N] [--threshold FLOAT] [--checkpoint PATH]`: vẽ mask và box lên `N` ảnh đầu (mặc định `5`) trong `work/preview/`, không ghi file mask hay label.
- `anno mask [--threshold FLOAT] [--checkpoint PATH]`: tìm đối tượng từ `datasets/data.yaml` và ghi `datasets/masks/<ten-anh>.txt`.
- `anno box [--force]`: tạo box YOLO trong `datasets/labels/<ten-anh>.txt` từ hình chữ nhật nhỏ nhất bao quanh mask. Không ghi đè file label đã có trừ khi truyền `--force`; khi không truyền `--force`, lệnh báo số file box cũ hơn file mask.
- `anno visual`: ghi `work/visual/index.html` hiển thị mask và box (tùy chọn), có công tắc bật/tắt cho mask, box, từng class và bộ lọc ảnh có/không có đối tượng.
- `anno zip [--mask]`: đóng gói `images/`, `labels/` và `data.yaml` (chép nguyên bản) vào `dataset.zip`. Truyền `--mask` để đóng gói đa giác từ `datasets/masks/` vào `labels/`. Ảnh thiếu file label (hoặc mask khi dùng `--mask`) bị bỏ qua và được đếm; file cũ giữ nguyên nếu quá trình đóng gói gặp lỗi.

Tùy chọn chung:
- `--threshold FLOAT`: score thấp nhất giữ lại, từ `0.1` đến `1` (mặc định `0.5`).
- `--checkpoint PATH`: đường dẫn tới `sam3.pt` (hỗ trợ `~`). Nếu bỏ qua, công cụ đọc biến môi trường `SAM3_CHECKPOINT`. Công cụ không đọc `.env`.

## Cấu trúc thư mục

- `datasets/images/`: ảnh đầu vào (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`). Công cụ chỉ dùng ảnh nằm trực tiếp trong `datasets/images/`, không quét thư mục con. Hai ảnh trùng tên gốc (ví dụ `a.jpg` và `a.png`) gây lỗi.
- `datasets/data.yaml`: danh sách class ở khóa `names` (dạng list hoặc mapping, id liên tiếp từ `0` đến `n-1`). Không cho phép tên rỗng, tên trùng (bỏ qua hoa thường), khóa trùng và `<<`.
- `datasets/masks/`: file đa giác YOLO (`*.txt`). Ảnh không có đối tượng tạo file rỗng; detection không tạo được đa giác bị bỏ qua và được đếm.
- `datasets/masks/classes.json`: lưu danh sách class mà `anno mask` đã dùng. Nếu `datasets/data.yaml` khác danh sách này, `mask`, `box`, `visual` và `zip` đều dừng và in cả hai danh sách. Cả bốn lệnh cũng dừng nếu `datasets/masks/` hoặc `datasets/labels/` đã có file `.txt` mà thiếu `classes.json`. Khi đang chạy, `anno mask` kiểm tra lại trước mỗi lần ghi mask.
- `datasets/labels/`: file box YOLO (`*.txt`).
- `work/cache/masks/`: cache mask theo ảnh (`work/cache/masks/<ten-anh>.json`, gồm phiên bản định dạng, chữ ký checkpoint, kích thước/mtime ảnh, score, box và đa giác). Cache box cũ trong `work/cache/datasets/` không bị đọc hoặc xóa.
- `work/preview/`: ảnh vẽ thử từ `anno preview`.
- `work/visual/index.html`: trang xem mask và box từ `anno visual`.
- `dataset.zip`: gói dữ liệu đầu ra từ `anno zip`.

## Chạy lại sau khi sửa threshold, mask hoặc class

- Đổi threshold: xóa hoặc di chuyển các file `.txt` cần tạo lại trong `datasets/masks/` (giữ nguyên `classes.json` nếu class không đổi), rồi chạy `anno mask --threshold GIA_TRI_MOI`. Cache trong `work/cache/masks/` được tái sử dụng. Sau đó chạy `anno box --force` nếu cần cập nhật box.
- Sau khi sửa mask trong `datasets/masks/`: chạy `anno box --force` để cập nhật lại box. Lưu ý `--force` ghi đè toàn bộ file box có file mask tương ứng, kể cả file đã chỉnh sửa trực tiếp; để tạo lại một vài ảnh, xóa các file box đó trong `datasets/labels/` rồi chạy `anno box` không có `--force`.
- Khi `datasets/data.yaml` khác `datasets/masks/classes.json`: khôi phục `datasets/data.yaml`, hoặc dừng tiến trình `anno mask` đang chạy, di chuyển `datasets/masks` và `datasets/labels` sang nơi khác rồi chạy lại `anno mask`.

## Kết quả đo và giới hạn

Hai lần đo đầu dùng box của chính SAM3, lần thứ ba dùng box tạo từ mask bằng `anno box`. Chất lượng mask chưa được đo vì bộ dữ liệu chỉ có label dạng box.

Lần đo đầu dùng 100 ảnh đường chưa dùng khi chọn cụm từ, gồm 94 ổ gà, IoU ≥ 0,5. Hai dòng đầu dùng threshold `0.4`.

| Cấu hình | Đúng | Sai | F1 |
|---|---:|---:|---:|
| 4 cụm từ từ `compile` (`anno-sam3`) | 66 | 99 | 0,51 |
| Một cụm từ `pothole` | 67 | 56 | 0,62 |
| 4 cụm từ + judge Gemini, threshold tối ưu (`0.7`) | 54 | 20 | 0,64 |
| Một cụm từ `pothole`, threshold tối ưu (`0.5`) | 61 | 26 | 0,67 |

Hai threshold tối ưu trong bảng trên được chọn trên chính bộ ảnh chấm điểm nên chỉ dùng tham khảo.

Lần đo thứ hai dùng 100 ảnh mới (108 ổ gà, IoU ≥ 0,5) với một cụm từ `pothole`. Hai threshold được chọn trước khi chạy.

| Threshold | Đúng | Sai | Bỏ sót | F1 |
|---|---:|---:|---:|---:|
| `0.4` | 80 | 82 | 28 | 0,59 |
| `0.5` | 72 | 41 | 36 | 0,65 |

Lần đo thứ ba chạy `anno mask` và `anno box` trên đúng 100 ảnh của lần thứ hai, threshold `0.5`. Kết quả có 143 mask, tương ứng đủ 143 box của SAM3; IoU giữa box tạo từ mask và box của SAM3 có trung vị 0,94, thấp nhất 0,79. Điểm không đổi: 72 đúng, 41 sai, 36 bỏ sót, F1 0,65.

Cả ba lần đo chỉ đánh giá ổ gà.

Thời gian xử lý mỗi ảnh trên RTX 3050 Laptop 4 GB, với một cụm từ và ảnh khoảng 3680 × 2760 pixel, chưa tính thời gian nạp model:

| Lần đo | Trung vị | Trung bình | Tối đa |
|---|---:|---:|---:|
| Thứ hai (chỉ box) | 10 giây | 11,4 giây | 31 giây |
| Thứ ba (mask) | 5,8 giây | 6,0 giây | 14 giây |

Hai lần chạy không cùng điều kiện máy, nên bảng này không cho thấy tạo mask nhanh hơn chỉ tạo box.

## Công cụ đánh giá

Hai script trong `tools/` so sánh `datasets/labels` với thư mục chuẩn `TRUTH` (gồm `data.yaml` và `labels/`), ghép class theo tên:

```bash
uv run --project /duong-dan/toi/anno python /duong-dan/toi/anno/tools/score.py PROJECT TRUTH [--ignore NAME ...]
uv run --project /duong-dan/toi/anno python /duong-dan/toi/anno/tools/visualize.py PROJECT TRUTH OUT [--ignore NAME ...]
```
