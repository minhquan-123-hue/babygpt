"""
tính đạo hàm của probabilities ảnh hưởng
lên logprob và đến loss 
"""

# current computational graph
# probs | vals: ? | localgrad: ? * dlogprobs
# operator = log
# logprobs | vals: ? | localgrad: -1/n * lgrad
# operator: *-1/n
# loss | val: ? | localgrad: 1.0

n = 2 # number of element in logprobs that contribute to loss

a = 1
b = 2

logproba = a.log()
logprobb = b.log()

dlogproba = -1/n * 1.0
dlogprobb = -1/n * 1.0

# we have log(x) have derivative = 1/x 
dproba = dlogproba * 1/a
dprobb = dlogprobb * 1/b