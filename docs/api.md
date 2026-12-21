# Gọi API VoxCPM2 trên RunPod

Worker nhận một đoạn văn bản và trả về file âm thanh wav 48kHz. File wav là dữ liệu nhị phân nên **không đi qua phản hồi JSON của RunPod** (giới hạn khoảng 10MB). Người gọi tạo sẵn một link upload tạm (presigned PUT, ví dụ Cloudflare R2), worker ghi file vào đó và chỉ trả về thông tin mô tả. Không có khoá R2 hay khoá RunPod nào nằm trong cấu hình endpoint.

Danh sách đầy đủ các trường input nằm ở [README](../README.md#input). Tài liệu này nói về cách gọi.

## Thông tin cần có

| Thông tin | Lấy ở đâu | Ghi chú |
| --- | --- | --- |
| `ENDPOINT_ID` | RunPod → Serverless → endpoint `worker-voxcpm2` | Không phải bí mật |
| `RUNPOD_API_KEY` | RunPod → Settings → API Keys | Chỉ cần quyền gọi endpoint. Giữ ở server, không đưa xuống trình duyệt |
| Link upload tạm | Tự tạo từ bucket R2 | Xem phần "Tạo link upload" |

Địa chỉ gọi: `https://api.runpod.ai/v2/$ENDPOINT_ID/...`, kèm header `Authorization: Bearer $RUNPOD_API_KEY`.

## Quy trình gọi một lần

```mermaid
sequenceDiagram
    participant C as Client
    participant R as RunPod endpoint
    participant W as Worker GPU
    participant S as R2
    C->>S: 1. Ký link upload tạm (PUT)
    C->>R: 2. POST /run {input: text, output_upload_url}
    R-->>C: 3. {id, status: IN_QUEUE}
    R->>W: 4. Giao job (bật worker nếu chưa có)
    W->>S: 5. PUT file wav
    W-->>R: 6. Trả metadata
    C->>R: 7. GET /status/{id} (lặp lại)
    R-->>C: 8. COMPLETED + output
    C->>S: 9. Tải wav bằng link GET tạm
```

## Gọi bằng curl

Tạo job (`/run` trả về ngay, không giữ kết nối):

```bash
curl -s -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "text": "(Giọng nữ trẻ, nhẹ nhàng)Xin chào, đây là thử nghiệm.",
      "cfg_value": 2.0,
      "inference_timesteps": 10,
      "seed": 42,
      "output_upload_url": "https://<bucket>.r2.cloudflarestorage.com/results/abc.wav?X-Amz-Signature=..."
    }
  }'
```

Phản hồi: `{"id": "c96bbf6c-...-e1", "status": "IN_QUEUE"}`.

Hỏi trạng thái cho đến khi kết thúc:

```bash
curl -s "https://api.runpod.ai/v2/$ENDPOINT_ID/status/$JOB_ID" \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
```

Kết quả khi xong:

```json
{
  "id": "c96bbf6c-...-e1",
  "status": "COMPLETED",
  "delayTime": 20135,
  "executionTime": 3200,
  "output": {
    "model": "openbmb/VoxCPM2",
    "format": "wav",
    "sample_rate": 48000,
    "duration_sec": 1.76,
    "size_bytes": 169004
  }
}
```

Các lệnh khác:

| Việc cần làm | Lệnh |
| --- | --- |
| Xem số worker và job đang chờ | `GET /health` |
| Huỷ job | `POST /cancel/{id}` |
| Xoá hàng đợi | `POST /purge-queue` (cẩn thận, huỷ mọi job đang chờ) |

### Trạng thái job

`IN_QUEUE` → `IN_PROGRESS` → một trong `COMPLETED`, `FAILED`, `CANCELLED`, `TIMED_OUT`.

### Cách phát hiện lỗi

Chỉ cần kiểm tra `status`. Mọi lỗi đều làm job kết thúc với `FAILED` (hoặc `TIMED_OUT` nếu chạy quá thời gian), và thông báo lỗi nằm ở trường `error` của phản hồi `/status`:

- **Lỗi input**: thiếu `text`, quá 2000 ký tự, có prompt audio mà thiếu `prompt_text`, gửi cả URL lẫn base64 cho cùng một audio, không tải được file mẫu, wav inline vượt 8MB.
- **Lỗi hệ thống**: upload lên link tạm thất bại (link hết hạn, sai chữ ký), worker gặp ngoại lệ.

Handler trả lỗi input dưới dạng `{"error": "..."}`, và SDK `runpod` chuyển khoá `error` này thành lỗi của job, nên client không cần tìm lỗi trong `output`. Mình đọc mã nguồn SDK để xác nhận, chưa thử gọi thật một job lỗi trên endpoint.

## Các cách đưa giọng mẫu vào

| Mục đích | Trường cần gửi |
| --- | --- |
| Tạo giọng theo mô tả | Mô tả đặt trong ngoặc ở đầu `text`: `(Giọng nữ trẻ)Nội dung...` |
| Nhân bản giọng, điều khiển được phong cách | `reference_audio` (URL) hoặc `reference_audio_base64` |
| Nhân bản giọng độ giống cao nhất | `reference_audio` + `prompt_audio` + `prompt_text` (đúng nguyên văn lời trong prompt audio) |

Mỗi loại audio chỉ gửi một trong hai dạng (URL **hoặc** base64). `prompt_text` bắt buộc khi có prompt audio và bị từ chối khi không có.

## Tạo link upload và link tải (Python)

```python
import boto3

s3 = boto3.client(
    "s3",
    endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
    aws_access_key_id=R2_ACCESS_KEY_ID,
    aws_secret_access_key=R2_SECRET_ACCESS_KEY,
    region_name="auto",
)

key = "results/abc.wav"
upload_url = s3.generate_presigned_url(
    "put_object",
    Params={"Bucket": BUCKET, "Key": key, "ContentType": "audio/wav"},
    ExpiresIn=1800,
)
# sau khi job COMPLETED:
download_url = s3.generate_presigned_url(
    "get_object", Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=600
)
```

Lưu ý: worker gửi header `Content-Type: audio/wav`, nên link PUT phải được ký với đúng `ContentType` đó, nếu không R2 sẽ từ chối. Link nên sống lâu hơn thời gian chờ job (script mẫu dùng 1800 giây).

## Không có `output_upload_url`

Nếu bỏ qua `output_upload_url`, wav được trả về ngay trong `output.audio_base64`. Chỉ dùng cho câu ngắn: nếu dung lượng sau khi mã hoá base64 vượt 8MB, job thất bại với lỗi `...provide output_upload_url`. Môi trường thật luôn nên truyền `output_upload_url`.

## Nên dùng `/run` hay `/runsync`

Dùng `/run` rồi hỏi `/status`. `/runsync` giữ kết nối suốt thời gian chạy, dễ hết thời gian chờ khi worker đang cold start.

## Thời gian chờ

Endpoint đặt **không giữ worker thường trực** (active workers = 0) để không tốn tiền khi rảnh. Vì vậy job đầu tiên sau một khoảng nghỉ phải chờ worker khởi động và nạp model.

| Giai đoạn | v1.0.1 | v1.0.2, lần đầu sau khi đổi image | v1.0.2, chạy lại sau khi worker đã nghỉ |
| --- | --- | --- | --- |
| Chờ worker (`delayTime`) | khoảng 20 giây | khoảng 527 giây | khoảng 2,3 giây |
| Chạy trong handler (`executionTime`) | khoảng 98 giây | khoảng 5,2 giây | khoảng 8,8 giây |

Từ v1.0.2 model được nạp khi worker khởi động (`setup()`), nên không còn bị tính vào thời gian chạy của job đầu. Số đo là của câu ngắn (3 đến 4 giây âm thanh), chỉ mới đo mỗi cột một lần.

Lần đầu sau khi đổi image rất chậm (khoảng 9 phút chờ), nhiều khả năng do máy phải tải image mới và nạp model, nhưng chưa xác nhận bằng log worker. Lần chạy lại sau khi worker đã nghỉ chỉ chờ khoảng 2,3 giây, với FlashBoot bật. Chưa đo trường hợp nghỉ rất lâu (hàng giờ), khi cache có thể không còn.

Client nên đặt thời gian chờ tối thiểu vài phút. Endpoint đang giới hạn mỗi job chạy tối đa 600 giây.

## Giới hạn

- `text` tối đa 2000 ký tự. Văn bản dài thì tách thành nhiều job rồi nối các wav ở phía client.
- Endpoint đang cho tối đa 1 worker, các job được xử lý lần lượt.
- Định dạng đầu ra cố định: wav, 48kHz.

## Script mẫu

`scripts/synthesize.py` làm trọn quy trình trên (ký link, gọi `/run`, hỏi `/status`, tải wav về, xoá file trên R2). Xem hướng dẫn chạy trong README, mục "Client script".
