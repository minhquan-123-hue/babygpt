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
C  = torch.randn((vocab_size, n_embd),            generator=g) # C: (27, 10)
# Layer 1
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5) # W1: (30, 64)
b1 = torch.randn(n_hidden,                        generator=g) * 0.1 # b1: (64,), useless because BN
# Layer 2
W2 = torch.randn((n_hidden, vocab_size),          generator=g) * 0.1 # W2: (64, 27)
b2 = torch.randn(vocab_size,                      generator=g) * 0.1 # b2: (27,)
# BatchNorm parameters
bngain = torch.randn((1, n_hidden))*0.1 + 1.0 # bngain: (1, 64)
bnbias = torch.randn((1, n_hidden))*0.1 # bnbias: (1, 64)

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
Xb, Yb = Xtr[ix], Ytr[ix] # Xb: (32, 3), Yb: (32,)


# forward pass: shapes use batch_size n=32
emb = C[Xb] # (32, 3) -> (32, 3, 10): each character index becomes a 10-vector
embcat = emb.view(emb.shape[0], -1) # (32, 3, 10) -> (32, 30): concatenate 3 embeddings
# Linear layer 1: (32, 30) @ (30, 64) -> (32, 64)
hprebn = embcat @ W1 + b1 # (32, 64): b1 (64,) broadcasts across 32 rows
# BatchNorm layer: all operations below reduce or broadcast over the batch dimension
bnmeani = 1/n*hprebn.sum(0, keepdim=True) # (32, 64) -> (1, 64): mean of each hidden neuron
bndiff = hprebn - bnmeani # (32, 64) - (1, 64) -> (32, 64)
bndiff2 = bndiff**2 # (32, 64)
bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True) # (32, 64) -> (1, 64): sample variance
bnvar_inv = (bnvar + 1e-5)**-0.5 # (1, 64)
bnraw = bndiff * bnvar_inv # (32, 64) * (1, 64) -> (32, 64)
hpreact = bngain * bnraw + bnbias # (1, 64) * (32, 64) -> (32, 64)
# Non-linearity
hact = torch.tanh(hpreact) # (32, 64)
# Linear layer 2: (32, 64) @ (64, 27) -> (32, 27)
logits = hact @ W2 + b2 # (32, 27): b2 (27,) broadcasts across 32 rows
logit_maxes = logits.max(1, keepdim=True).values # (32, 27) -> (32, 1): max per row
norm_logits = logits - logit_maxes # (32, 27) - (32, 1) -> (32, 27)
counts = norm_logits.exp() # (32, 27)
counts_sum = counts.sum(1, keepdims=True) # (32, 27) -> (32, 1): denominator per row
counts_sum_inv = counts_sum**-1 # (32, 1)
probs = counts * counts_sum_inv # (32, 27) * (32, 1) -> (32, 27)
logprobs = probs.log() # (32, 27)
loss = -logprobs[range(n), Yb].mean() # select (32,) correct-class values, then scalar


# PyTorch backward pass
for p in parameters:
  p.grad = None
for t in [logprobs, probs, counts, counts_sum, counts_sum_inv, # afaik there is no cleaner way
          norm_logits, logit_maxes, logits, hact, hpreact, bnraw,
         bnvar_inv, bnvar, bndiff2, bndiff, hprebn, bnmeani,
         embcat, emb]:
  t.retain_grad()
loss.backward()
loss


# Exercise 1: backprop through the whole thing manually, 
# backpropagating through exactly all of the variables 
# as they are defined in the forward pass above, one by one
# Gradients have the same shape as their corresponding forward tensors.

# những probabilities không đóng góp vào loss(sai số)
# sẽ có gradient = 0
dlogprobs = torch.zeros_like(logprobs) # (32, 27)
# những probabilities đóng góp vào loss(đúng số) sẽ có gradient = -1/n
dlogprobs[range(n), Yb] = -1/n

# toàn bộ phần dprobs đều có đạo hàm local
# nhưng khi nhân với dlogprobs thì nó chỉ có những phần tử đóng góp vào loss mới có gradient khác 0
dprobs = (1/probs) * dlogprobs # (32, 27)

# hiện tại thì ở local tất cả counts và counts_sum_inv
# đều có độ ảnh hưởng tới probs, nhưng mà khi thực hiện tính phép nhân
# quy tắc chuỗi, ta thấy ở trong dcounts = csi * dprobs sẽ có count không
# có độ ảnh hưởng tới loss những count của uncorrect label, và với dcounts_sum_inv += each col of each row * dprobs có cộng dồn độ ảnh hưởng
# cho từng count_sum_inv của từng row 32x1 nhưng vì một số count nhân với 0.0
# những probs không ảnh hưởng tới loss , suy ra chỉ có duy nhất counts cho correct label thì mới có grad > 0 
# và count_sum_inv sẽ có độ ảnh hưởng tới loss cuối từ counts của correct label đó
dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True) # (32, 27) -> (32, 1)
dcounts = counts_sum_inv * dprobs # (32, 1) * (32, 27) -> (32, 27)

# kích thước bằng nhau 32x1
dcounts_sum = -(counts_sum**-2) * dcounts_sum_inv # (32, 1)

#tiếp tục đi ngược từ thằng dcounts_sum về thằng dcounts
#từng thằng count có độ ảnh hưởng lên counts_sum là 1.0
#độ ảnh hưởng của nó lên loss của cuối cùng sẽ là 1.0 của
#từng thằng count * dcounts_sum
#và vì thằng count 32x27 ảnh hưởng cả lên probs và counts_sum
#lên phải cộng dồn độ ảnh hưởng nó vì đều ảnh hưởng lên loss cuối cùng
dcounts += torch.ones_like(counts) * dcounts_sum # (32, 27) + (32, 27)

#kích thước sẽ là 32x27 và kích thước của counts 32x27
#và dcounts cũng có những thằng có grad bằng 0.0 => sai
#vậy nên dnorm_logits cũng sẽ có thằng có đạo hàm bằng 0
dnorm_logits = counts * dcounts # (32, 27)

# cộng dồn độ ảnh hưởng cho logits_max nhưng thật
# ra có những dnorm_logits là 0.0 (những node không ảnh hưởng tới loss)
# nên vẫn chỉ có 1 giá trị trong row đó có grad lớn hơn không
dlogits = 1.0 * dnorm_logits.clone() # (32, 27)
dlogit_maxes = -1.0 * dnorm_logits.sum(1, keepdim=True) # (32, 27) -> (32, 1)

# chuyển thêm độ ảnh hưởng về logits max
dlogits += F.one_hot(logits.max(1).indices, num_classes=logits.shape[1]) * dlogit_maxes # (32, 27)

# đạo hàm của ma trận bằng nhân ma trận
# không cần nhớ công thức chỉ cần biết 
# luật đạo hàm của phép nhân (hằng số biến số)
# sử dụng transpose để tạo nhân đạo hàm ma trận
# đúng kích thước
dhact = dlogits @ W2.T # (32, 27) @ (27, 64) -> (32, 64)
dW2 = hact.T @ dlogits # (64, 32) @ (32, 27) -> (64, 27)
db2 = dlogits.sum(0) # (32, 27) -> (27,)

# hàm tanh khi đạo hàm đã có công thức chỉ cần sử dụng
dhpreact = (1.0 - hact**2) * dhact # (32, 64)

# phần giá trị của bngain được lặp lại trong 32 examples
# lên nó sẽ cần thực hiện cộng lại độ ảnh hưởng
# a * b , a * c , a * d = (e,g,h) thuộc một tập hợp mới
# vậy a *(b + c + d) sẽ là độ ảnh hưởng lên local
dbngain = (bnraw * dhpreact).sum(0, keepdim=True) # (32, 64) -> (1, 64)
dbnbias = dhpreact.sum(0, keepdim=True) # (32, 64) -> (1, 64)
dbnraw = bngain * dhpreact # (1, 64) * (32, 64) -> (32, 64)

# kích thước của phương sai chỉ là 1,64 nên phải cộng độ ảnh hưởng lại
dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True) # (32, 64) -> (1, 64)
# kích thước của từng giá trị trừ cho giá trị trung bình có độ ảnh hưởng
# từng giá trị của bnvar_inv lặp lại 32 lần với số params fix nên
# từng hàng đều sử dụng lại bnvar_inv nên độ ảnh hưởng của từng giá trị của nó lên bnraw
# được lặp lại và nếu tính độ ảnh hưởng lên thằng loss cuối cùng thì nhân độ
# ảnh hưởng tới dbndiff
dbndiff = bnvar_inv * dbnraw # (1, 64) * (32, 64) -> (32, 64)

# phương sai trước khi được nghịch đảo có kích thước
# cùng với kích thước được nghịch đảo
# lên khi lan truyền ngược thì hoàn toàn đơn giản
# sử dụng exponent rules (influence lên bnvar_inv) * dbnvar
# để ra độ ảnh hưởng lên loss là xong
dbnvar = (-0.5 * (bnvar + 1e-5)**-1.5) * dbnvar_inv # (1, 64)
dbndiff2 = (1.0/(n-1)) * torch.ones_like(bndiff2) * dbnvar # (32, 64)
dbndiff += (2 * bndiff) * dbndiff2 # (32, 64)

dhprebn = dbndiff.clone() # (32, 64)
dbnmeani = (-dbndiff).sum(0, keepdim=True) # (32, 64) -> (1, 64)
dhprebn += 1.0/n * torch.ones_like(hprebn) * dbnmeani # (32, 64)

dembcat = dhprebn @ W1.T # (32, 64) @ (64, 30) -> (32, 30)
dW1 = embcat.T @ dhprebn # (30, 32) @ (32, 64) -> (30, 64)
db1 = dhprebn.sum(0) # (32, 64) -> (64,)
demb = dembcat.view(emb.shape) # (32, 30) -> (32, 3, 10)

dC = torch.zeros_like(C) # (27, 10)
for k in range(Xb.shape[0]):
  for j in range(Xb.shape[1]):
    ix = Xb[k, j]
    dC[ix] += demb[k, j]

cmp('dlogprobs', dlogprobs, logprobs)
cmp('dprobs', dprobs, probs)
cmp('dcounts_sum_inv',dcounts_sum_inv,counts_sum_inv)
cmp('dcounts_sum',dcounts_sum,counts_sum)
cmp('dcounts',dcounts,counts)
cmp('dnorm_logits',dnorm_logits,norm_logits)
cmp('dlogits', dlogits, logits)
cmp('dhact', dhact, hact)
cmp('dhpreact', dhpreact, hpreact)
cmp('dbngain', dbngain, bngain)
cmp('dbnbias', dbnbias, bnbias)
cmp('dbnraw', dbnraw, bnraw)
cmp('dbnvar_inv', dbnvar_inv, bnvar_inv)
cmp('dbndiff', dbndiff, bndiff)
cmp('dbnvar', dbnvar, bnvar)
cmp('dbndiff2', dbndiff2, bndiff2)
cmp('dhprebn', dhprebn, hprebn)
cmp('dbnmeani', dbnmeani, bnmeani)
cmp('dembcat', dembcat, embcat)
cmp('demb', demb, emb)
cmp('dC', dC, C)
cmp('dW1', dW1, W1)
cmp('db1', db1, b1)
cmp('dW2', dW2, W2)
cmp('db2', db2, b2)
