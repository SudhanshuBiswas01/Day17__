import numpy as np
import time

N = 1_000_000

start = time.perf_counter()
rng = np.random.default_rng(42)
samples_new = rng.standard_normal(N)
time_new = time.perf_counter() - start

start = time.perf_counter()
np.random.seed(42)
samples_legacy = np.random.randn(N)
time_legacy = time.perf_counter() - start

print(f"New API (default_rng) time  : {time_new:.4f}s  | mean={samples_new.mean():.5f}, std={samples_new.std():.5f}")
print(f"Legacy API (seed) time      : {time_legacy:.4f}s  | mean={samples_legacy.mean():.5f}, std={samples_legacy.std():.5f}")


def generate_linear_regression_data(n_samples=100, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 3))
    w = np.array([2.5, -1.3, 0.7])
    noise = rng.normal(0, 0.5, size=n_samples)
    y = X @ w + noise
    return X, y, w

X, y, w = generate_linear_regression_data()
print(f"\nLinear regression dataset:")
print(f"X shape : {X.shape}")
print(f"y shape : {y.shape}")
print(f"True weights: {w}")
print(f"First 5 y values: {np.round(y[:5], 4)}")

explanation = """
np.random.Generator (new API explanation):
np.random.Generator was introduced in NumPy 1.17 as a modern replacement for the legacy
module-level random functions. It uses PCG64 as its default bit generator, which produces
higher-quality randomness and better statistical properties than the older Mersenne Twister.
Each Generator instance is completely independent, making it easy to create reproducible,
isolated random streams in parallel or multi-threaded code. The old np.random.seed() approach
used a global state, which made code harder to reason about and could cause silent bugs in
parallel workflows.
"""
print(explanation)
