# DFN–OCSVM

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Mạng cảm biến không dây · Đánh giá dữ liệu lưu trữ bằng Python

Trích dẫn phương pháp

Van Vuong Trinh, Kim Phuc Tran, Truong Thu Huong. [Data driven hyperparameter optimization of one-class support vector machines for anomaly detection in wireless sensor networks](https://ieeexplore.ieee.org/abstract/document/8167642). 2017 International Conference on Advanced Technologies for Communications (ATC), pp. 6-10. IEEE, 2017.

## Bảng kết quả

Sau khi tải hoặc sao chép kho mã, mở [bảng kết quả](docs/results-dashboard.html) trong trình duyệt. Trang hoạt động ngoại tuyến. Chọn **Tiếng Việt** trong trình đơn ở đầu trang.

![Bảng kết quả](docs/images/interface.webp)

Mã Python ước lượng độ rộng nhân Gauss bằng cách so sánh các cặp gần và xa trên dữ liệu bình thường, dùng lưới logarit xác định và tối thiểu hóa vô hướng có chặn. Việc dùng bình phương khoảng cách Euclid phù hợp với nhân RBF và khác với hàm mục tiêu MATLAB đã lưu.

Mỗi cảm biến có một khối riêng 20% để xác định ngưỡng bằng phân vị mẫu hữu hạn, không sử dụng nhãn kiểm thử. Dữ liệu có 3.000 quan sát để khớp mô hình, 16.438 để hiệu chuẩn và 13.955 để kiểm thử có nhãn.

Lần chạy mới bằng Python. Các lớp trong dữ liệu kiểm thử đã lưu dễ phân tách khác thường. Hiệu năng cảm biến trong tương lai vẫn cần được kiểm chứng. Chưa có kiểm toán độc lập về sự chồng lấn giữa mẫu huấn luyện và kiểm thử trước đây.

Chạy lại mô hình LIBSVM đã lưu với điều chỉnh ngưỡng trong script.m. Không huấn luyện lại mô hình cho phần hiển thị này.

## Tái lập kết quả

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Kết quả Python](python/results/summary.json) · [Đường cong ROC và đường cong precision–recall](python/results/benchmark.png) · [Dữ liệu MATLAB đã lưu](docs/images/saved-model-replay.png)
