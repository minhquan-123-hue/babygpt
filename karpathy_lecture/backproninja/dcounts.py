"""
Lan truyền ngược qua probs = counts * counts_sum_inv.

Mỗi row của counts_sum_inv nhận tổng ảnh hưởng của tất cả counts
trong row đó. Mỗi count nhận ảnh hưởng từ probs bằng chính
counts_sum_inv của row chứa count.

tức là 1 count * 1 count_sum_inv = 1 prob
ta tính local grad của 2 phần từ lên giá trị xác xuất đầu ra
"""

counts = [
    [2, 3],
    [4, 1],
]
counts_sum_inv = [
    [1 / 5],
    [1 / 5],
]

# Gradient của probs nhận từ các bước phía sau.
dprobs = [
    [-1 / 10, 0],
    [0, -1 / 10],
]

# dcounts_sum_inv[row] = sum(dprobs[row] * counts[row]).
dcounts_sum_inv = [
    [sum(dprob * count for dprob, count in zip(dprob_row, count_row))]
    for dprob_row, count_row in zip(dprobs, counts)
]

# dcounts[row][col] = dprobs[row][col] * counts_sum_inv[row].
dcounts = [
    [dprob * inv[0] for dprob in dprob_row]
    for dprob_row, inv in zip(dprobs, counts_sum_inv)
]

print("dcounts_sum_inv:", dcounts_sum_inv)
print("dcounts:", dcounts)
