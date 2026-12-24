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
hact = torch.tanh(hpreact) # hidden layer
# Linear layer 2
logits = hact @ W2 + b2 # output layer
logit_maxes = logits.max(1, keepdim=True).values # đang ở đây rồi
norm_logits = logits - logit_maxes
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdims=True)
counts_sum_inv = counts_sum**-1
probs = counts * counts_sum_inv 
logprobs = probs.log()
loss = -logprobs[range(n), Yb].mean()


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

# những probabilities không đóng góp vào loss(sai số)
# sẽ có gradient = 0
dlogprobs = torch.zeros_like(logprobs)
# những probabilities đóng góp vào loss(đúng số) sẽ có gradient = -1/n
dlogprobs[range(n), Yb] = -1/n

# toàn bộ phần dprobs đều có đạo hàm local
# nhưng khi nhân với dlogprobs thì nó chỉ có những phần tử đóng góp vào loss mới có gradient khác 0
dprobs = (1/probs) * dlogprobs

# hiện tại thì ở local tất cả counts và counts_sum_inv
# đều có độ ảnh hưởng tới probs, nhưng mà khi thực hiện tính phép nhân
# quy tắc chuỗi, ta thấy ở trong dcounts = csi * dprobs sẽ có count không
# có độ ảnh hưởng tới loss những count của uncorrect label, và với dcounts_sum_inv += each col of each row * dprobs có cộng dồn độ ảnh hưởng
# cho từng count_sum_inv của từng row 32x1 nhưng vì một số count nhân với 0.0
# những probs không ảnh hưởng tới loss , suy ra chỉ có duy nhất counts cho correct label thì mới có grad > 0 
# và count_sum_inv sẽ có độ ảnh hưởng tới loss cuối từ counts của correct label đó
dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True)
dcounts = counts_sum_inv * dprobs

# kích thước bằng nhau 32x1
dcounts_sum = -(counts_sum**-2) * dcounts_sum_inv

#tiếp tục đi ngược từ thằng dcounts_sum về thằng dcounts
#từng thằng count có độ ảnh hưởng lên counts_sum là 1.0
#độ ảnh hưởng của nó lên loss của cuối cùng sẽ là 1.0 của
#từng thằng count * dcounts_sum
#và vì thằng count 32x27 ảnh hưởng cả lên probs và counts_sum
#lên phải cộng dồn độ ảnh hưởng nó vì đều ảnh hưởng lên loss cuối cùng
dcounts += torch.ones_like(counts) * dcounts_sum

#kích thước sẽ là 32x27 và kích thước của counts 32x27
#và dcounts cũng có những thằng có grad bằng 0.0 => sai
#vậy nên dnorm_logits cũng sẽ có thằng có đạo hàm bằng 0
dnorm_logits = counts * dcounts

# cộng dồn độ ảnh hưởng cho logits_max nhưng thật
# ra có những dnorm_logits là 0.0 (những node không ảnh hưởng tới loss)
# nên vẫn chỉ có 1 giá trị trong row đó có grad lớn hơn không
dlogits = 1.0 * dnorm_logits.clone()
dlogit_maxes = -1.0 * dnorm_logits.sum(1, keepdim=True)

# chuyển thêm độ ảnh hưởng về logits max
dlogits += F.one_hot(logits.max(1).indices, num_classes=logits.shape[1]) * dlogit_maxes

dhact = dlogits @ W2.T
dW2 = hact.T @ dlogits
db2 = dlogits.sum(0)

dhpreact = (1.0 - hact**2) * dhact
dbngain = (bnraw * dhpreact).sum(0, keepdim=True)
dbnbias = dhpreact.sum(0, keepdim=True)
dbnraw = bngain * dhpreact

dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True)
dbndiff = bnvar_inv * dbnraw
dbnvar = (-0.5 * (bnvar + 1e-5)**-1.5) * dbnvar_inv
dbndiff2 = (1.0/(n-1)) * torch.ones_like(bndiff2) * dbnvar
dbndiff += (2 * bndiff) * dbndiff2

dhprebn = dbndiff.clone()
dbnmeani = (-dbndiff).sum(0, keepdim=True)
dhprebn += 1.0/n * torch.ones_like(hprebn) * dbnmeani

dembcat = dhprebn @ W1.T
dW1 = embcat.T @ dhprebn
db1 = dhprebn.sum(0)
demb = dembcat.view(emb.shape)

dC = torch.zeros_like(C)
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
