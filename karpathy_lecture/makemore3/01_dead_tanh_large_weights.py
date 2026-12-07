"""Show tanh saturation from large weights and two ways to reduce it."""

import math


def tanh_gradient(input_value, weight, target):
    output = math.tanh(input_value * weight)
    gradient = (output - target) * (1 - output**2) * input_value
    return output, gradient


def batch_normalize(values, gamma=1.0, beta=0.0, epsilon=1e-5):
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return [
        gamma * (value - mean) / math.sqrt(variance + epsilon) + beta
        for value in values
    ]


input_value = 1
target = 0

print("weight | tanh output | weight gradient")
print("------- | ----------- | ---------------")

for weight in (0.5, 10):
    output, gradient = tanh_gradient(input_value, weight, target)
    print(f"{weight:6} | {output:11.8f} | {gradient:15.10f}")

print("\nLarge weight pushes tanh close to 1, where its gradient is almost 0.")
print(
    """
Khi tanh(x) gần bằng 1.0 hoặc -1.0:
- Đạo hàm tanh'(x) = 1 - tanh(x)^2 gần bằng 0.
- Gradient qua neuron này gần như biến mất, nên weight và bias của nó
  nhận được cập nhật rất nhỏ (có thể thành 0 do làm tròn số máy tính).
- Gradient truyền về các neuron trước cũng bị nhân với đạo hàm này,
  nên nhánh đi qua neuron bão hòa gần như không còn đóng góp.

Tuy nhiên, gradient của neuron trước là tổng các đóng góp từ các nhánh
kết nối đến nó. Các nhánh khác có neuron chưa bão hòa vẫn có thể truyền
gradient, nên neuron trước vẫn có thể học từ các nhánh đó.
"""
)

print("\n=== Cách 1: scale weight trước khi tính linear ===")
large_weight = 10
weight_scale = 0.1
scaled_weight = large_weight * weight_scale
scaled_linear_output = input_value * scaled_weight
scaled_tanh_output = math.tanh(scaled_linear_output)
scaled_tanh_derivative = 1 - scaled_tanh_output**2

print(f"weight ban đầu : {large_weight}")
print(f"weight scale   : {weight_scale}")
print(f"linear output  : {scaled_linear_output:.6f}")
print(f"tanh output    : {scaled_tanh_output:.6f}")
print(f"tanh derivative: {scaled_tanh_derivative:.6f}")
print(
    "Scale weight phù hợp giúp linear output không quá lớn, "
    "nên tanh không bị bão hòa ngay từ đầu."
)

print("\n=== Cách 2: BatchNorm trước tanh ===")
batch_inputs = [-1.0, -0.5, 0.5, 1.0]
batch_weight = 10
linear_outputs = [value * batch_weight for value in batch_inputs]
gamma = 1.0
beta = 0.0
normalized_outputs = batch_normalize(linear_outputs, gamma, beta)

print("input | linear out | after BatchNorm | tanh output | tanh derivative")
print("----- | ---------- | --------------- | ----------- | ---------------")
for value, linear_output, normalized_output in zip(
    batch_inputs, linear_outputs, normalized_outputs
):
    tanh_output = math.tanh(normalized_output)
    print(
        f"{value:5.1f} | {linear_output:10.4f} | "
        f"{normalized_output:15.4f} | {tanh_output:11.6f} | "
        f"{1 - tanh_output**2:15.6f}"
    )

print(
    "\nBatchNorm chuẩn hóa linear output theo mean và variance của batch, "
    "rồi áp dụng gamma * normalized + beta. Gamma và beta là tham số "
    "học được (thường khởi tạo lần lượt là 1 và 0), giúp mạng điều chỉnh "
    "scale và vị trí trước khi qua tanh."
)
