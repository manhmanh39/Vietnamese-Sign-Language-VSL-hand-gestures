# VSL Studio · Frontend của Ánh

Giải nén thư mục `frontend/` vào thư mục gốc của repository, cùng cấp với `scripts/serve/api_server.py`, `sample_clips/` và `VSL_Dataset/`. Các file trong gói dùng HTML, CSS và JavaScript modules. Frontend chạy trực tiếp bằng trình duyệt, không cần cài npm.

| File mới | Vai trò |
|---|---|
| frontend/index.html | Hai nguồn video, lựa chọn một hoặc nhiều ký hiệu, vùng kết quả và cấu hình kết nối |
| frontend/style.css | Bố cục desktop, điện thoại và trạng thái tương tác |
| frontend/js/app.js | Điều khiển upload, preview, camera, ghi hình, gửi yêu cầu và hủy kết quả cũ |
| frontend/js/api.js | Gọi API bằng HTTP và đọc lỗi từ backend |
| frontend/js/results.js | Hiển thị ký hiệu, độ tin cậy, câu gợi ý và mốc thời gian |
| frontend/README.md | Chạy dự án và kiểm tra tích hợp |

## Chạy trên máy demo

1. Từ thư mục gốc repo, mở terminal thứ nhất và kích hoạt môi trường Python chạy được checkpoint của Mai Anh. Chạy `python -m scripts.serve.api_server 8000`. Bước này cần môi trường model, gồm OpenCV, PyTorch và torchvision. File requirements ở commit 40efebd chỉ liệt kê thư viện cho crawler.
2. Từ thư mục gốc repo, mở terminal thứ hai và chạy `python -m http.server 5173 --directory frontend --bind 127.0.0.1`. Trên Windows có thể dùng `py` thay `python`.
3. Mở http://localhost:5173 bằng Chrome hoặc Edge. Dùng localhost hoặc HTTPS để xin quyền camera. Nếu chỉ dựng giao diện, có thể chạy riêng bước 2 và 3.
4. Mở **Kết nối backend** và chọn **Kiểm tra kết nối**. Khi backend ở máy khác, nhập URL truy cập được của máy đó. Frontend chạy qua HTTPS cần backend tương thích với chính sách HTTPS của trình duyệt.

## Luồng dữ liệu

| Tác vụ | API của Mai Anh tại commit 40efebd | Phần giao diện sử dụng |
|---|---|---|
| Kiểm tra backend | GET /api/v1/health và GET /api/v1/labels | Trạng thái và danh sách nhãn |
| Một ký hiệu | POST /api/v1/recognize-clip | recognized, uncertain, top3, câu gợi ý hoặc thông báo lỗi |
| Chuỗi ký hiệu | POST /api/v1/decode-stream | gloss_sequence, vietnamese_translation, segments. Bấm mốc để phát từ vị trí tương ứng |
| Webcam | Dùng một trong hai POST ở trên sau khi dừng quay | MediaRecorder ghi clip hoàn chỉnh, gửi bytes kèm kiểu MIME của clip |

## Trạng thái và bước kiểm tra trên máy nhóm

- **[ĐÃ VIẾT]** Chọn/kéo thả video, xem trước, gửi nhận diện, hiển thị lỗi mạng/tệp, quay webcam và phát lại. Khi đổi nguồn hoặc thoát trang, frontend giải phóng camera. Frontend hiển thị kết quả backend trả về.
- **[CHỜ TEST VỚI MODEL]** Chọn Một ký hiệu, tải sample_clips/sample_buoi_sang.mp4 rồi bấm nhận diện. Đối chiếu nhãn và top-3 với phản hồi curl cho chính clip đó. Lặp lại với sample_con_cop.mp4. Một kết quả uncertain vẫn là phản hồi hợp lệ.
- **[CHỜ TEST CAMERA THẬT]** Cho phép camera, quay một ký hiệu, dừng, xem lại rồi gửi. Xác nhận backend trên máy demo giải mã được định dạng trình duyệt đã ghi. Thử từ chối quyền camera và mở lại.
- **[CHỜ TEST VIDEO NHIỀU KÝ HIỆU]** Chọn Chuỗi nhiều ký hiệu, gửi clip có hai động tác, xem thứ tự và thử bấm mốc thời gian. Kiểm tra cả trường hợp backend trả chuỗi rỗng.
- **[CHỜ BACKEND]** Phụ đề trực tiếp trong lúc ký cần backend xử lý tăng dần theo phiên. Endpoint decode-stream hiện nhận cả file sau khi quay xong.
- **[ĐỂ SAU]** Text-to-video theo phạm vi hai thành viên đã thống nhất.
