import torch

"""toán trung bình"""

a = 1 
b = 2
c = 3

mean = (a + b + c) / 3
print("mean: ", mean)

"""toán độ lệch chuẩn so với giá trị trung bình"""

standard_deviation = torch.sqrt(torch.tensor(((a - mean) ** 2 + (b - mean) ** 2 + (c - mean) ** 2) / 3))
print("standard deviation: ", standard_deviation)