"""Compare linear-only and tanh networks on the nonlinear XOR relation."""

import torch
import torch.nn.functional as F
from torch import nn


torch.set_num_threads(1)

SEED = 7
HIDDEN_SIZE = 8
TRAINING_STEPS = 3_000
LEARNING_RATE = 0.05

# XOR: class 1 when the two input bits differ; otherwise class 0.
inputs = torch.tensor(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
)
targets = torch.tensor([0, 1, 1, 0])


def create_model(use_tanh):
    layers = [nn.Linear(2, HIDDEN_SIZE)]
    if use_tanh:
        layers.append(nn.Tanh())
    layers.append(nn.Linear(HIDDEN_SIZE, 2))
    return nn.Sequential(*layers)


def train_model(use_tanh):
    torch.manual_seed(SEED)
    model = create_model(use_tanh)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for _ in range(TRAINING_STEPS):
        logits = model(inputs)
        loss = F.cross_entropy(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return model


linear_model = train_model(use_tanh=False)
tanh_model = train_model(use_tanh=True)

with torch.no_grad():
    linear_logits = linear_model(inputs)
    tanh_logits = tanh_model(inputs)
    linear_probabilities = linear_logits.softmax(dim=1)
    tanh_probabilities = tanh_logits.softmax(dim=1)
    linear_loss = F.cross_entropy(linear_logits, targets).item()
    tanh_loss = F.cross_entropy(tanh_logits, targets).item()

print("Quan hệ XOR: class 1 nếu hai input khác nhau, ngược lại là class 0.")
print("Mỗi mạng có hai Linear layers; mạng thứ hai có thêm tanh ở giữa.\n")
print("input | target | P(correct), chỉ Linear | P(correct), có tanh")
print("----- | ------ | ---------------------- | -------------------")

for index, (input_row, target) in enumerate(zip(inputs, targets)):
    linear_correct_probability = linear_probabilities[index, target].item()
    tanh_correct_probability = tanh_probabilities[index, target].item()
    print(
        f"{input_row.tolist()} | {target.item():6} | "
        f"{linear_correct_probability:22.6f} | {tanh_correct_probability:19.6f}"
    )

linear_accuracy = (linear_logits.argmax(dim=1) == targets).float().mean().item()
tanh_accuracy = (tanh_logits.argmax(dim=1) == targets).float().mean().item()
print(f"\nLoss chỉ Linear: {linear_loss:.6f}; accuracy: {linear_accuracy:.0%}")
print(f"Loss có tanh   : {tanh_loss:.6f}; accuracy: {tanh_accuracy:.0%}")
print(
    "\nNhiều Linear layers nối tiếp mà không có activation vẫn gộp được "
    "thành một phép biến đổi tuyến tính, nên không biểu diễn được XOR. "
    "Tanh tạo tính phi tuyến, giúp mạng học quan hệ này và tăng xác suất "
    "cho nhãn đúng."
)
