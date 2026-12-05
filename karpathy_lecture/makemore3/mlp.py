from pathlib import Path

import torch
import torch.nn.functional as F

from movstdevi import calculate_batch_norm_statistics


NAMES_PATH = Path(__file__).parent.parent / "makemore" / "names.txt"
BLOCK_SIZE = 3
EMBEDDING_SIZE = 10
HIDDEN_SIZE = 200
BATCH_SIZE = 32
LEARNING_RATE = 0.1
TRAINING_STEPS = 50_000
SAMPLES_TO_GENERATE = 10
SEED = 2_147_483_647

# datas 
def build_dataset(
    words: list[str], stoi: dict[str, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = []
    targets = []

    for word in words:
        context = [0] * BLOCK_SIZE
        for character in word + ".":
            index = stoi[character]
            inputs.append(context)
            targets.append(index)
            context = context[1:] + [index]

    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

# datas 
def split_words(
    words: list[str], generator: torch.Generator
) -> tuple[list[str], list[str], list[str]]:
    shuffled_words = words.copy()
    shuffled_indices = torch.randperm(len(shuffled_words), generator=generator).tolist()
    shuffled_words = [shuffled_words[index] for index in shuffled_indices]

    training_end = int(len(shuffled_words) * 0.8)
    validation_end = int(len(shuffled_words) * 0.9)
    return (
        shuffled_words[:training_end],
        shuffled_words[training_end:validation_end],
        shuffled_words[validation_end:],
    )


# nói với torch là tôi không cần maintain computational
# graph , chỉ cần tính loss để so sánh xem model đã tốt hơn
# hay chưa thôi
@torch.no_grad()
def generate_name(
    parameters: list[torch.Tensor],
    bnmean_running: torch.Tensor,
    bnstd_running: torch.Tensor,
    itos: dict[int, str],
    generator: torch.Generator,
) -> str:
    embedding, w1, b1, w2, b2, bngain, bnbias = parameters
    context = [0] * BLOCK_SIZE
    characters = []

    while True:
        inputs = torch.tensor([context], dtype=torch.long)
        embedded = embedding[inputs]
        hpreact = embedded.reshape(1, BLOCK_SIZE * EMBEDDING_SIZE) @ w1 + b1
        hpreact = (
            bngain * (hpreact - bnmean_running) / (bnstd_running + 1e-5)
            + bnbias
        )
        hidden = torch.tanh(hpreact)
        logits = hidden @ w2 + b2
        probabilities = F.softmax(logits, dim=1).squeeze(0)
        index = torch.multinomial(
            probabilities, num_samples=1, generator=generator
        ).item()

        if index == 0:
            return "".join(characters)

        characters.append(itos[index])
        context = context[1:] + [index]


@torch.no_grad()
def evaluate_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    parameters: list[torch.Tensor],
    bnmean_running: torch.Tensor,
    bnstd_running: torch.Tensor,
) -> torch.Tensor:
    embedding, w1, b1, w2, b2, bngain, bnbias = parameters
    embedded = embedding[inputs]
    hpreact = embedded.reshape(inputs.shape[0], BLOCK_SIZE * EMBEDDING_SIZE) @ w1 + b1
    hpreact = bngain * (hpreact - bnmean_running) / (bnstd_running + 1e-5) + bnbias
    hidden = torch.tanh(hpreact)
    logits = hidden @ w2 + b2
    return F.cross_entropy(logits, targets)


def main() -> None:
    words = NAMES_PATH.read_text(encoding="utf-8").splitlines()
    characters = sorted(set("".join(words)))
    # build mapping int <-> char
    stoi = {character: index + 1 for index, character in enumerate(characters)}
    stoi["."] = 0
    itos = {index: character for character, index in stoi.items()}

    # split datas into 3 parts
    # build examples and labels
    generator = torch.Generator().manual_seed(SEED)
    training_words, validation_words, test_words = split_words(words, generator)
    training_inputs, training_targets = build_dataset(training_words, stoi)
    validation_inputs, validation_targets = build_dataset(validation_words, stoi)
    test_inputs, test_targets = build_dataset(test_words, stoi)

    # choosing hyperparams
    embedding = torch.randn((len(stoi), EMBEDDING_SIZE), generator=generator)
    w1 = torch.randn((BLOCK_SIZE * EMBEDDING_SIZE, HIDDEN_SIZE), generator=generator) * 0.2
    b1 = torch.randn(HIDDEN_SIZE, generator=generator) * 0.01
    w2 = torch.randn((HIDDEN_SIZE, len(stoi)), generator=generator) * 0.01
    b2 = torch.randn(len(stoi), generator=generator) * 0.0
    bngain = torch.ones((1, HIDDEN_SIZE))
    bnbias = torch.zeros((1, HIDDEN_SIZE))
    parameters = [embedding, w1, b1, w2, b2, bngain, bnbias]

    # total params 
    print(sum(parameter.numel() for parameter in parameters))
    for parameter in parameters:
        parameter.requires_grad = True

    # số lượng examples chia theo lô 
    batch_size = min(BATCH_SIZE, training_inputs.shape[0])

    # học khoảng 50000 lần
    for _ in range(TRAINING_STEPS):
        batch_indices = torch.randperm(
            training_inputs.shape[0], generator=generator
        )[:batch_size]
        # chia examples và labels ra thành 2 phần
        batch_inputs = training_inputs[batch_indices]
        batch_targets = training_targets[batch_indices]

        # biến dữ liệu của từng int
        # thành vector contain features representation
        embedded = embedding[batch_inputs]
        
        hpreact = embedded.reshape(
            batch_inputs.shape[0], BLOCK_SIZE * EMBEDDING_SIZE
        ) @ w1 + b1
        batch_mean = hpreact.mean(0, keepdim=True)
        batch_std = hpreact.std(0, keepdim=True, unbiased=False)
        hpreact = bngain * (hpreact - batch_mean) / (batch_std + 1e-5) + bnbias

        hidden = torch.tanh(hpreact)
        logits = hidden @ w2 + b2
        loss = F.cross_entropy(logits, batch_targets)

        for parameter in parameters:
            parameter.grad = None
        loss.backward()

        with torch.no_grad():
            for parameter in parameters:
                parameter -= LEARNING_RATE * parameter.grad

    # tính mean và std của toàn bộ training set
    # sau khi đã học xong
    # có thể dùng trong quá trình so sánh loss hoặc sinh ra tên mới
    bnmean_running, bnstd_running = calculate_batch_norm_statistics(
        embedding, training_inputs, w1, b1
    )
    training_loss = evaluate_loss(
        training_inputs, training_targets, parameters, bnmean_running, bnstd_running
    )
    validation_loss = evaluate_loss(
        validation_inputs,
        validation_targets,
        parameters,
        bnmean_running,
        bnstd_running,
    )
    test_loss = evaluate_loss(
        test_inputs, test_targets, parameters, bnmean_running, bnstd_running
    )

    print(
        f"Dataset split: {len(training_words)} training words, "
        f"{len(validation_words)} validation words, {len(test_words)} test words"
    )
    print(
        f"Training loss ({training_inputs.shape[0]} examples): "
        f"{training_loss.item():.4f}"
    )
    print(
        f"Validation loss ({validation_inputs.shape[0]} examples): "
        f"{validation_loss.item():.4f}"
    )
    print(f"Test loss ({test_inputs.shape[0]} examples): {test_loss.item():.4f}")
    
    
    print("Generated names:")
    sample_generator = torch.Generator().manual_seed(SEED)
    for _ in range(SAMPLES_TO_GENERATE):
        # đưa sampler : model , bảng mapping , cỗ máy ngẫu nhiên
        print(
            generate_name(
                parameters,
                bnmean_running,
                bnstd_running,
                itos,
                sample_generator,
            )
        )


if __name__ == "__main__":
    main()