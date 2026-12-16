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

proba = 1.2
probb = 2.2

logproba = proba.log()
logprobb = probb.log()

dlogproba = -1/n * 1.0 # this influences the loss
dlogprobb = 0.0 * 1.0 # this does not influence the loss, so gradient = 0

# we have log(x) have derivative = 1/x 
dproba = dlogproba * 1/proba
dprobb = dlogprobb * 1/probb
print(f'dproba: {dproba}, dprobb: {dprobb}') # dproba = -1/(n*proba), dprobb = 0.0