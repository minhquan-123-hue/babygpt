"""Show how confident wrong predictions produce a high cross-entropy loss."""

import math


def softmax(logits):
    largest_logit = max(logits)
    exponentials = [math.exp(logit - largest_logit) for logit in logits]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def cross_entropy(logits, target):
    largest_logit = max(logits)
    log_sum_exp = largest_logit + math.log(
        sum(math.exp(logit - largest_logit) for logit in logits)
    )
    return log_sum_exp - logits[target]


def batch_normalize_logits(batch_logits, gamma, beta, epsilon=1e-5):
    batch_size = len(batch_logits)
    class_count = len(batch_logits[0])
    means = [
        sum(row[class_index] for row in batch_logits) / batch_size
        for class_index in range(class_count)
    ]
    variances = [
        sum((row[class_index] - means[class_index]) ** 2 for row in batch_logits)
        / batch_size
        for class_index in range(class_count)
    ]

    return [
        [
            gamma[class_index]
            * (row[class_index] - means[class_index])
            / math.sqrt(variances[class_index] + epsilon)
            + beta[class_index]
            for class_index in range(class_count)
        ]
        for row in batch_logits
    ]


target = 1  # The correct class is class 1.
examples = [
    ("Wrong, somewhat confident", [1, 0]),
    ("Wrong, very confident", [10, 0]),
    ("Correct, very confident", [0, 10]),
]

print("prediction                   | predicted | P(correct) | cross-entropy")
print("----------------------------- | --------- | ---------- | -------------")

for description, logits in examples:
    probabilities = softmax(logits)
    predicted_class = max(range(len(logits)), key=logits.__getitem__)
    loss = cross_entropy(logits, target)
    print(
        f"{description:29} | {predicted_class:9} | "
        f"{probabilities[target]:10.6f} | {loss:13.6f}"
    )

print(
    "\nLogits determine class probabilities through softmax. "
    "When the wrong class gets a much larger logit, P(correct) becomes "
    "tiny, so cross-entropy (-log P(correct)) becomes large."
)

print("\n=== Cách 1: scale logits của lớp cuối ===")
wrong_logits = [10, 0]
logit_scale = 0.1
scaled_logits = [logit * logit_scale for logit in wrong_logits]
scaled_probabilities = softmax(scaled_logits)
scaled_loss = cross_entropy(scaled_logits, target)

print(f"logits ban đầu : {wrong_logits}")
print(f"logits sau scale: {scaled_logits}")
print(f"P(correct)     : {scaled_probabilities[target]:.6f}")
print(f"cross-entropy  : {scaled_loss:.6f}")
print(
    "Scale nhỏ làm softmax bớt tự tin; khi học tiếp, weight lớp cuối "
    "có thể được điều chỉnh để tăng xác suất cho class đúng."
)

print("\n=== Cách 2: BatchNorm trên logits ===")
batch_logits = [
    [10, 0],  # Sample này dự đoán sai rất tự tin; class đúng là 1.
    [0, 1],
    [0, -1],
    [0, 0],
]
normalized_logits = batch_normalize_logits(
    batch_logits, gamma=[1, 1], beta=[0, 0]
)
print("mean/std của từng class sau chuẩn hóa, trước gamma/beta:")
for class_index in range(len(normalized_logits[0])):
    values = [row[class_index] for row in normalized_logits]
    mean = sum(values) / len(values)
    standard_deviation = math.sqrt(
        sum((value - mean) ** 2 for value in values) / len(values)
    )
    print(f"  class {class_index}: mean={mean:.6f}, std={standard_deviation:.6f}")

# A small initial gamma keeps the final probabilities less confident.
batch_norm_outputs = batch_normalize_logits(
    batch_logits, gamma=[0.1, 0.1], beta=[0, 0]
)
normalized_sample = normalized_logits[0]
batch_norm_sample = batch_norm_outputs[0]
batch_norm_probabilities = softmax(batch_norm_sample)
batch_norm_loss = cross_entropy(batch_norm_sample, target)

print(f"logits ban đầu             : {batch_logits[0]}")
print(
    f"sau chuẩn hóa (gamma=1)    : "
    f"{[round(value, 4) for value in normalized_sample]}"
)
print(
    f"sau gamma=0.1, beta=0      : "
    f"{[round(value, 4) for value in batch_norm_sample]}"
)
print(f"P(correct)                 : {batch_norm_probabilities[target]:.6f}")
print(f"cross-entropy              : {batch_norm_loss:.6f}")
print(
    "BatchNorm chuẩn hóa từng class theo batch rồi áp dụng gamma và beta "
    "học được. Gamma nhỏ lúc đầu làm logits mềm hơn; khi học, gamma, beta "
    "và các weight khác có thể điều chỉnh để tăng xác suất class đúng."
)
print(
    "Lưu ý: BatchNorm kiểm soát phân phối logits, không đảm bảo xác suất "
    "luôn đồng đều; mức loss phụ thuộc dữ liệu và gamma/beta."
)
