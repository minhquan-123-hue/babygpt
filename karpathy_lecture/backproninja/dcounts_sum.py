"""
Backpropagate through counts_sum_inv = counts_sum ** -1.

The derivative of x ** -1 is -x ** -2. Multiplying that local
derivative by the upstream gradient gives dcounts_sum.
"""

# current computational graph
# counts_sum | val: ? | localgrad: -counts_sum**-2 * dcounts_sum_inv
# operator = **-1
# counts_sum_inv | val: ? | localgrad: dcounts_sum_inv
# operator = chain rule
# dcounts_sum | val: ? | localgrad: ?

counts_sum = 5.0
dcounts_sum_inv = 0.2

counts_sum_inv = counts_sum ** -1
dcounts_sum = (-counts_sum ** -2) * dcounts_sum_inv

print("counts_sum:", counts_sum)
print("counts_sum_inv:", counts_sum_inv)
print("dcounts_sum_inv:", dcounts_sum_inv)
print("dcounts_sum:", dcounts_sum)
