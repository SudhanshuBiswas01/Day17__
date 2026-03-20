import numpy as np


def minmax_normalize(arr: np.ndarray) -> np.ndarray:
    """Scale each column of a 2D array to [0, 1] range.
    Columns where all values are the same are returned as zeros."""
    col_min = arr.min(axis=0)
    col_max = arr.max(axis=0)
    col_range = col_max - col_min
    safe_range = np.where(col_range == 0, 1, col_range)
    normalized = (arr - col_min) / safe_range
    normalized[:, col_range == 0] = 0
    return normalized


test = np.array([
    [1.0, 5.0, 3.0],
    [2.0, 5.0, 1.0],
    [3.0, 5.0, 2.0]
])

result = minmax_normalize(test)
print("Input:\n", test)
print("\nMin-Max normalized output:\n", result)
print("\nColumn mins:", result.min(axis=0))
print("Column maxs:", result.max(axis=0))
print("(Column 1 all same values -> returns zeros:", np.all(result[:, 1] == 0), ")")
