import torch


hpreact = torch.tensor([1.0, 2.0, 3.0, 4.0])
print("hpreact cũ:", hpreact)

tanh_hpreact = torch.tanh(hpreact)
print("tanh_hpreact cũ:", tanh_hpreact)

mean = hpreact.mean(0, keepdim=True)
std = hpreact.std(0, keepdim=True)

hpreact = (hpreact - hpreact.mean(0, keepdim=True)) / hpreact.std(
    0, keepdim=True
)
tanh_hpreact = torch.tanh(hpreact)


print("hpreact mới:", hpreact)
print("mean:", mean)
print("std:", std)
print("tanh_hpreact:", tanh_hpreact)