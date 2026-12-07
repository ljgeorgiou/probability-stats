import math

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom

def choose(n: int, k: int) -> int:
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))

def binomial_pmf(k: int, n: int, p: float) -> float:
    n_arrangements = choose(n, k)
    p_for_one_arrangement = p**k * (1 - p)**(n - k)
    return n_arrangements * p_for_one_arrangement

# Check my binomial_pmf against scipy. Each tuple is one test: (k, n, p)
tests = [(0, 5, 0.5), (3, 10, 0.3), (5, 30, 0.7)]
for k, n, p in tests:
    print(f"k={k}, n={n}, p={p}:  scipy = {binom.pmf(k, n, p)}   mine = {binomial_pmf(k, n, p)}")

# A web page with 1,000 visitors a day, each clicking with a 2% chance, for a year
rng = np.random.default_rng(0)
visitors = 1000
click_rate = 0.02
days = 365

daily_clicks_binomial = rng.binomial(visitors, click_rate, days)
daily_clicks_poisson = rng.poisson(visitors * click_rate, days)

mean = visitors * click_rate
std = math.sqrt(visitors * click_rate * (1 - click_rate))
lower_boundary = mean - 2 * std
upper_boundary = mean + 2 * std

outside = (daily_clicks_binomial < lower_boundary) | (daily_clicks_binomial > upper_boundary)
print(f"Days outside the 2 std lines = {np.sum(outside)} ({np.mean(outside) * 100:.2f}%)")

plt.hist(daily_clicks_binomial, bins=range(0, 45), alpha=0.5, label="Binomial")
plt.hist(daily_clicks_poisson, bins=range(0, 45), alpha=0.5, label="Poisson")
plt.axvline(mean, color="red", label="Mean")
plt.axvline(upper_boundary, color="green", label="Mean + 2 std")
plt.axvline(lower_boundary, color="green", label="Mean - 2 std")
plt.xlabel("Clicks per day"); plt.ylabel("Frequency")
plt.legend()
plt.show()

# The two histograms sit almost on top of each other (the brown parts are where they overlap).
# A binomial with a big n (1,000 visitors) and a small p (2%) is nearly the same as a Poisson
# with the same average (20). The bars don't match exactly because 365 days is only a small sample.