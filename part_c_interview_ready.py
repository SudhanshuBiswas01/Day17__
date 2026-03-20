import numpy as np


def row_normalize(arr: np.ndarray) -> np.ndarray:
    """Normalize each row to sum to 1. Zero-sum rows stay as zeros."""
    row_sums = arr.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums == 0, 1, row_sums)
    normalized = arr / safe_sums
    normalized[row_sums.squeeze() == 0] = 0
    return normalized


test1 = np.array([[1, 2, 3], [4, 0, 0], [0, 0, 0]], dtype=float)
result1 = row_normalize(test1)
print("row_normalize test:")
print("Input:\n", test1)
print("Output:\n", result1)
print("Row sums:", result1.sum(axis=1))


data = np.array([1, 2, 3, 4, 5])
mask = (data > 2) & (data < 5)
filtered = data[mask]
result = filtered.reshape(-1, 1)

print("\nQ3 Debug fix:")
print("mask  :", mask)
print("filtered:", filtered)
print("result shape:", result.shape)
print("result:\n", result)
