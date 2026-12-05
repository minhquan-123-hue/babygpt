import torch


def calculate_batch_norm_statistics(
    embedding: torch.Tensor,
    training_inputs: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        embedded = embedding[training_inputs]
        flattened = embedded.reshape(training_inputs.shape[0], -1)
        hpreact = flattened @ w1 + b1

        mean = hpreact.mean(dim=0, keepdim=True)
        std = hpreact.std(dim=0, keepdim=True, unbiased=False)

    return mean, std
