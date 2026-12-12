from pathlib import Path
import random

import torch
import torch.nn.functional as F


def build_dataset(words, stoi, block_size):
  X, Y = [], []
  for word in words:
    context = [0] * block_size
    for char in word + '.':
      char_index = stoi[char]
      X.append(context)
      Y.append(char_index)
      context = context[1:] + [char_index]
  return torch.tensor(X), torch.tensor(Y)


def load_training_data(block_size):
  names_path = Path(__file__).resolve().parents[1] / 'linear' / 'names.txt'
  words = names_path.read_text().splitlines()
  chars = sorted(set(''.join(words)))
  stoi = {char: index + 1 for index, char in enumerate(chars)}
  stoi['.'] = 0

  random.Random(42).shuffle(words)
  train_end = int(0.8 * len(words))
  return build_dataset(words[:train_end], stoi, block_size)


def format_value(tensor, limit=3):
  values = tensor.detach().reshape(-1)[:limit].tolist()
  preview = ', '.join(f'{value:.4g}' for value in values)
  if tensor.numel() > limit:
    preview += ', ...'
  return f'{tuple(tensor.shape)} [{preview}]'


def print_operation_table(rows):
  headers = ('Node', 'Toán tử', 'Đầu vào', 'Kết quả: shape [mẫu]', 'Đạo hàm cục bộ')
  widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
  separator = '-+-'.join('-' * width for width in widths)
  print('\nĐồ thị forward (giá trị chỉ hiển thị tối đa 3 phần tử đầu)')
  print(' | '.join(header.ljust(widths[i]) for i, header in enumerate(headers)))
  print(separator)
  for row in rows:
    print(' | '.join(value.ljust(widths[i]) for i, value in enumerate(row)))


block_size = 3 # context length: how many characters do we take to predict the next one?
vocab_size = 27 # 26 characters + 1 for the dot

# utility function we will use later when comparing manual gradients to PyTorch gradients
def cmp(s, dt, t):
  ex = torch.all(dt == t.grad).item()
  app = torch.allclose(dt, t.grad)
  maxdiff = (dt - t.grad).abs().max().item()
  print(f'{s:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff}')
  
  
n_embd = 10 # the dimensionality of the character embedding vectors
n_hidden = 64 # the number of neurons in the hidden layer of the MLP

g = torch.Generator().manual_seed(2147483647) # for reproducibility
C  = torch.randn((vocab_size, n_embd),            generator=g)
# Layer 1
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5)
b1 = torch.randn(n_hidden,                        generator=g) * 0.1 # using b1 just for fun, it's useless because of BN
# Layer 2
W2 = torch.randn((n_hidden, vocab_size),          generator=g) * 0.1
b2 = torch.randn(vocab_size,                      generator=g) * 0.1
# BatchNorm parameters
bngain = torch.randn((1, n_hidden))*0.1 + 1.0
bnbias = torch.randn((1, n_hidden))*0.1

# Note: I am initializating many of these parameters in non-standard ways
# because sometimes initializating with e.g. all zeros could mask an incorrect
# implementation of the backward pass.

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
print(sum(p.nelement() for p in parameters)) # number of parameters in total
for p in parameters:
  p.requires_grad = True
  

batch_size = 32
n = batch_size # a shorter variable also, for convenience
# construct a minibatch
Xtr, Ytr = load_training_data(block_size)
ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
Xb, Yb = Xtr[ix], Ytr[ix] # batch X,Y


# forward pass, "chunkated" into smaller steps that are possible to backward one at a time
emb = C[Xb] # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1) # concatenate the vectors
# Linear layer 1
hprebn = embcat @ W1 + b1 # hidden layer pre-activation
# BatchNorm layer
bnmeani = 1/n*hprebn.sum(0, keepdim=True)
bndiff = hprebn - bnmeani
bndiff2 = bndiff**2
bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True) # note: Bessel's correction (dividing by n-1, not n)
bnvar_inv = (bnvar + 1e-5)**-0.5
bnraw = bndiff * bnvar_inv
hpreact = bngain * bnraw + bnbias
# Non-linearity
h = torch.tanh(hpreact) # hidden layer
# Linear layer 2
logits = h @ W2 + b2 # output layer
# cross entropy loss (same as F.cross_entropy(logits, Yb))
logit_maxes = logits.max(1, keepdim=True).values
norm_logits = logits - logit_maxes # subtract max for numerical stability
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdims=True)
counts_sum_inv = counts_sum**-1 # if I use (1.0 / counts_sum) instead then I can't get backprop to be bit exact...
probs = counts * counts_sum_inv
logprobs = probs.log()
# dlogprobs = ???
loss = -logprobs[range(n), Yb].mean()

operation_rows = [
  ('emb', 'index/gather', 'C[Xb]', format_value(emb), 'dC = scatter-add upstream gradients into rows Xb'),
  ('embcat', 'view/reshape', 'emb', format_value(embcat), 'demb = dembcat reshaped to emb.shape'),
  ('hprebn', 'matmul + add', 'embcat @ W1 + b1', format_value(hprebn), 'dembcat=dY@W1.T; dW1=embcat.T@dY; db1=sum_batch(dY)'),
  ('bnmeani', 'scale * sum', '(1/n) * sum(hprebn, dim=0)', format_value(bnmeani), 'each hprebn gets upstream / n'),
  ('bndiff', 'subtract', 'hprebn - bnmeani', format_value(bndiff), 'dleft=dY; dbnmeani=-sum_batch(dY)'),
  ('bndiff2', 'power (**2)', 'bndiff ** 2', format_value(bndiff2), 'dX = dY * 2 * bndiff'),
  ('bnvar', 'scale * sum', '(1/(n-1)) * sum(bndiff2, dim=0)', format_value(bnvar), 'dbndiff2 = upstream / (n-1), broadcast over batch'),
  ('bnvar_inv', 'add + power', '(bnvar + 1e-5) ** -0.5', format_value(bnvar_inv), 'dX = dY * (-0.5) * (X + 1e-5) ** -1.5'),
  ('bnraw', 'multiply', 'bndiff * bnvar_inv', format_value(bnraw), 'dbndiff=dY*bnvar_inv; dbnvar_inv=sum_batch(dY*bndiff)'),
  ('hpreact', 'multiply + add', 'bngain * bnraw + bnbias', format_value(hpreact), 'dgain=sum_batch(dY*bnraw); dbnraw=dY*bngain; dbias=sum_batch(dY)'),
  ('h', 'tanh', 'tanh(hpreact)', format_value(h), 'dX = dY * (1 - tanh(X) ** 2)'),
  ('logits', 'matmul + add', 'h @ W2 + b2', format_value(logits), 'dh=dY@W2.T; dW2=h.T@dY; db2=sum_batch(dY)'),
  ('logit_maxes', 'max(dim=1)', 'max(logits, dim=1)', format_value(logit_maxes), 'send dY to max element in each row'),
  ('norm_logits', 'subtract', 'logits - logit_maxes', format_value(norm_logits), 'dlogits=dY; dmaxes=-sum_class(dY)'),
  ('counts', 'exp', 'exp(norm_logits)', format_value(counts), 'dX = dY * exp(X)'),
  ('counts_sum', 'sum(dim=1)', 'sum(counts, dim=1)', format_value(counts_sum), 'copy row gradient to every element in that row'),
  ('counts_sum_inv', 'power (**-1)', 'counts_sum ** -1', format_value(counts_sum_inv), 'dX = dY * (-1) * X ** -2'),
  ('probs', 'multiply', 'counts * counts_sum_inv', format_value(probs), 'dleft = dY * right; dright = dY * left'),
  ('logprobs', 'log', 'log(probs)', format_value(logprobs), 'dX = dY / X'),
  ('selected_logprobs', 'index/gather', 'logprobs[range(n), Yb]', format_value(logprobs[range(n), Yb]), 'scatter upstream gradients to selected class indices Yb'),
  ('loss', 'negative mean', '-mean(selected_logprobs)', format_value(loss), 'each selected value gets -upstream / n'),
]
print_operation_table(operation_rows)

# PyTorch backward pass
for p in parameters:
  p.grad = None
for t in [logprobs, probs, counts, counts_sum, counts_sum_inv, # afaik there is no cleaner way
          norm_logits, logit_maxes, logits, h, hpreact, bnraw,
         bnvar_inv, bnvar, bndiff2, bndiff, hprebn, bnmeani,
         embcat, emb]:
  t.retain_grad()
loss.backward()
loss


# Exercise 1: backprop through the whole thing manually, 
# backpropagating through exactly all of the variables 
# as they are defined in the forward pass above, one by one
