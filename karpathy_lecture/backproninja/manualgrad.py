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


# forward pass
emb = C[Xb] # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1) # concatenate the vectors
# Linear layer 1
hprebn = embcat @ W1 + b1 # hidden layer pre-activation
# BatchNorm layer
bnmeani = 1/n*hprebn.sum(0, keepdim=True)
bndiff = hprebn - bnmeani
bndiff2 = bndiff**2
bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True)
bnvar_inv = (bnvar + 1e-5)**-0.5
bnraw = bndiff * bnvar_inv
hpreact = bngain * bnraw + bnbias
# Non-linearity
h = torch.tanh(hpreact) # hidden layer
# Linear layer 2
logits = h @ W2 + b2 # output layer
logit_maxes = logits.max(1, keepdim=True).values
norm_logits = logits - logit_maxes
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdims=True)
counts_sum_inv = counts_sum**-1
probs = counts * counts_sum_inv #here
logprobs = probs.log()
loss = -logprobs[range(n), Yb].mean()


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

# những probabilities không đóng góp vào loss(sai số)
# sẽ có gradient = 0
dlogprobs = torch.zeros_like(logprobs)
# những probabilities đóng góp vào loss(đúng số) sẽ có gradient = -1/n
dlogprobs[range(n), Yb] = -1/n

# toàn bộ phần dprobs đều có đạo hàm local
# nhưng khi nhân với dlogprobs thì nó chỉ có những phần tử đóng góp vào loss mới có gradient khác 0
dprobs = (1/probs) * dlogprobs

cmp('dlogprobs', dlogprobs, logprobs)
cmp('dprobs', dprobs, probs)