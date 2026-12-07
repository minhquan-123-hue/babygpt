"""Show how large weights and inputs can slow learning through tanh."""

import math


INPUTS = [-1.0, -0.5, 0.5, 1.0]
TARGETS = [math.tanh(0.8 * value) for value in INPUTS]
LEARNING_RATE = 0.1
LOSS_THRESHOLD = 1e-4
TRAINING_STEPS = 50_000


def loss_and_gradient(weight):
    total_loss = 0.0
    total_gradient = 0.0

    for input_value, target in zip(INPUTS, TARGETS):
        output = math.tanh(weight * input_value)
        error = output - target
        total_loss += 0.5 * error**2
        total_gradient += error * (1 - output**2) * input_value

    count = len(INPUTS)
    return total_loss / count, total_gradient / count


def train(initial_weight):
    weight = initial_weight
    initial_loss, _ = loss_and_gradient(weight)
    steps_to_threshold = None
    weight_after_1000_steps = None

    for step in range(TRAINING_STEPS + 1):
        loss, gradient = loss_and_gradient(weight)

        if steps_to_threshold is None and loss <= LOSS_THRESHOLD:
            steps_to_threshold = step
        if step == 1_000:
            weight_after_1000_steps = weight
        if step < TRAINING_STEPS:
            weight -= LEARNING_RATE * gradient

    final_loss, _ = loss_and_gradient(weight)
    return (
        initial_loss,
        weight_after_1000_steps,
        steps_to_threshold,
        weight,
        final_loss,
    )


print("=== Large initial weight slows learning ===")
print(f"Training relationship: target = tanh(0.8 * input)")
print(f"Stop threshold: loss <= {LOSS_THRESHOLD:g}")
print(
    "initial w | initial loss | w after 1,000 steps | "
    "steps to threshold | final w | final loss"
)
print(
    "--------- | ------------ | ------------------- | "
    "------------------ | ------- | ----------"
)

for initial_weight in (0.5, 8.0):
    result = train(initial_weight)
    initial_loss, weight_after_1000, steps, final_weight, final_loss = result
    steps_text = str(steps) if steps is not None else "not reached"
    print(
        f"{initial_weight:9.1f} | {initial_loss:12.6f} | "
        f"{weight_after_1000:19.6f} | {steps_text:18} | "
        f"{final_weight:7.4f} | {final_loss:10.6f}"
    )

print(
    "\nVới weight lớn, tanh(input * weight) bị bão hòa nên đạo hàm "
    "1 - tanh(x)^2 rất nhỏ. Gradient nhỏ khiến weight giảm chậm; "
    "mô hình mất nhiều vòng lặp mới học được quan hệ trong dữ liệu."
)

print("\n=== Weight nhỏ vẫn có thể tạo linear output quá lớn ===")
small_weight = 0.5
for input_value in (1.0, 10.0):
    linear_output = small_weight * input_value
    output = math.tanh(linear_output)
    derivative = 1 - output**2
    print(
        f"input={input_value:4.1f}, weight={small_weight:.1f}, "
        f"linear={linear_output:5.2f}, tanh={output: .6f}, "
        f"derivative={derivative:.6f}"
    )

normalized_input = 10.0 * 0.1
normalized_linear_output = small_weight * normalized_input
normalized_output = math.tanh(normalized_linear_output)
print(
    f"Chuẩn hóa input 10.0 -> {normalized_input:.1f}: "
    f"linear={normalized_linear_output:.2f}, "
    f"tanh={normalized_output:.6f}, "
    f"derivative={1 - normalized_output**2:.6f}"
)

print(
    "\nVì vậy cần kiểm soát cả weight khởi tạo lẫn giá trị đi vào "
    "tanh sau mỗi linear layer. Khởi tạo hợp lý, chuẩn hóa input hoặc "
    "dùng BatchNorm giúp giữ linear output trong vùng tanh còn gradient."
)
