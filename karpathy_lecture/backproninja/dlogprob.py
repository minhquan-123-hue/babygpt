"""
để hiểu phần đạo hàm của tính cho log(probability)
karpathy có biểu diễn thành phép toán đơn giản hơn
mà vẫn giữ được đúng ý nghĩa
"""

# logprob after choose correct label = [a , b , c]
# operator = -(log(probability of correct label))/n
# gradient của cả a,b,c sẽ là: -1/n

# đây là các logprob
a = 1
b = 2
c = 3

# tổng số phần tử 
n = 3

k = -1/n

ak = a*k
bk = b*k
ck = c*k

l = ak + bk + ck
lgrad = 1.0

akgrad = 1.0 * lgrad
bkgrad = 1.0 * lgrad
ckgrad = 1.0 * lgrad

agrad = k * akgrad
bgrad = k * bkgrad
cgrad = k * ckgrad


# computational graph of logprob -> loss

# logprob | vals: ? | localgrad: -1/n * lgrad
# *-1/n
# loss | vals: ? | localgrad: 1.0
# note: local grad using mul rule var and const , if we choose one to be var , the other to be const, then the local grad is the const value