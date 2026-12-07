"""Introduce cases where BatchNorm may not behave as expected."""


print(
    "BatchNorm có thể giúp giữ activation và gradient ở vùng dễ học hơn, "
    "nhưng không đảm bảo gradient luôn khác 0 hay loss luôn giảm."
)

failure_cases = [
    (
        "Batch quá nhỏ",
        "Mean/variance ước lượng từ ít mẫu nên dao động mạnh. Với "
        "BatchNorm1d và input [1, C], PyTorch không đủ mẫu để tính "
        "variance khi training.",
    ),
    (
        "Train và inference khác nhau",
        "Training dùng thống kê của batch hiện tại, còn inference dùng "
        "running mean/variance. Nếu các batch không đại diện hoặc dữ liệu "
        "inference đổi phân phối, hai kết quả có thể lệch nhau.",
    ),
    (
        "Các mẫu trong batch không cùng phân phối",
        "Đầu ra của một mẫu phụ thuộc vào những mẫu được xếp chung batch. "
        "Batch bị gom theo nhóm hoặc dữ liệu có phân phối thay đổi có thể "
        "làm thống kê chuẩn hóa không phù hợp.",
    ),
    (
        "Gamma vẫn có thể làm tanh bão hòa",
        "BatchNorm tạo gamma * normalized + beta. Nếu gamma học thành giá "
        "trị quá lớn, đầu vào tanh vẫn có thể lớn và gradient vẫn gần 0; "
        "gamma quá nhỏ cũng có thể làm gradient truyền ngược yếu.",
    ),
    (
        "Không phải lúc nào cũng cần BatchNorm",
        "Với mô hình nhỏ, batch không ổn định hoặc kiến trúc khác, BatchNorm "
        "có thể không cải thiện kết quả và còn thêm trạng thái cần theo dõi.",
    ),
]

for title, explanation in failure_cases:
    print(f"\n- {title}: {explanation}")

print(
    "\nTóm lại: BatchNorm là công cụ hỗ trợ ổn định việc học, không phải "
    "bảo đảm tuyệt đối. Nên theo dõi cả training loss lẫn validation loss."
)
