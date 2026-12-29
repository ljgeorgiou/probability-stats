import numpy as np

rng = np.random.default_rng(0)

# Part 1: two models that make overlapping mistakes - paired bootstrap of the accuracy gap

for n in [500, 5000]:
    difficulty = rng.random(n)
    right_a = difficulty < 0.89
    right_b = difficulty < 0.91
    observed = right_b.mean() - right_a.mean()

    gaps = []
    for _ in range(10_000):
        idx = rng.choice(n, size=n, replace=True)
        acc_a = right_a[idx].mean()
        acc_b = right_b[idx].mean()
        gaps.append(acc_b - acc_a)

    low, high = np.percentile(gaps, [2.5, 97.5])
    print(f"{n} examples: gap {observed:.3f}, 95% CI [{low:.3f}, {high:.3f}], includes 0: {low <= 0 <= high}")

# Part 2: permutation test

def permutation_test(a, b, statistic=lambda x, y: y.mean() - x.mean(), n_perm=10_000, rng=None):
    rng = rng or np.random.default_rng()
    observed = statistic(a, b)
    pooled = np.concatenate([a, b])
    n = len(a)
    gaps = []
    for _ in range(n_perm):
        shuffled = rng.permutation(pooled)
        gaps.append(statistic(shuffled[:n], shuffled[n:]))
    p = np.mean(np.abs(gaps) >= abs(observed))
    return observed, p

# Check it against the Chapter 10 button example

button_a = np.array([1] * 200 + [0] * 1800)
button_b = np.array([1] * 240 + [0] * 1760)
gap, p = permutation_test(button_a, button_b, rng=rng)
print(f"buttons: gap {gap:.3f}, p = {p:.3f}")  # gap 0.020, p about 0.05

# Part 3: do two groups of delivery times differ in their medians?
delivery_1 = rng.exponential(30, 200)
delivery_2 = rng.exponential(33, 200)
median_gap = lambda x, y: np.median(y) - np.median(x)
gap, p = permutation_test(delivery_1, delivery_2, median_gap, rng=rng)
print(f"deliveries: median gap {gap:.2f} minutes, p = {p:.3f}")

# Conclusions
# 1. Neither model interval includes 0. A is never right where B is wrong (anything below 0.89
#    is also below 0.91), so in every resample B scores at least as well as A. In 10.4, A won
#    some examples too, so the gap could flip sign and the interval included 0.
# 2. With 5,000 examples the interval is about half as wide - more data, less wobble - and the
#    gap (0.021) lands closer to the true 0.02.
# 3. Deliveries: p is far above 0.05, so no evidence the medians differ. But they really do
#    (the true medians are about 20.8 vs 22.9 minutes), so this is a Type II error - with 200
#    deliveries per group the medians wobble too much to see a gap of about 2 minutes.