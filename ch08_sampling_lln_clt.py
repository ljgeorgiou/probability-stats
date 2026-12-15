import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
population = rng.exponential(30, 1_000_000)

def sampling_distribution(population: np.ndarray, n: int, repeats: int, rng: np.random.Generator) -> np.ndarray:
    return np.array([rng.choice(population, n).mean() for _ in range(repeats)])

ns = [2, 5, 30, 200]
datasets = [sampling_distribution(population, n, 10_000, rng) for n in ns]
titles = [f"n = {n}" for n in ns]

fig, axes = plt.subplots(2, 2, sharex=True)

for ax, data, title in zip(axes.flat, datasets, titles):
    ax.hist(data, bins=50)
    ax.set_title(title)

plt.tight_layout()
plt.show()

print(f"({titles[0]}) Predicted SE = {population.std() / (ns[0] ** 0.5):.2f}, Observed SE = {datasets[0].std():.2f}")
print(f"({titles[1]}) Predicted SE = {population.std() / (ns[1] ** 0.5):.2f}, Observed SE = {datasets[1].std():.2f}")
print(f"({titles[2]}) Predicted SE = {population.std() / (ns[2] ** 0.5):.2f}, Observed SE = {datasets[2].std():.2f}")
print(f"({titles[3]}) Predicted SE = {population.std() / (ns[3] ** 0.5):.2f}, Observed SE = {datasets[3].std():.2f}")

# Responding to a survey
satisfaction_scores = rng.integers(1, 11, 100_000)
respond_if_happy = rng.random(100_000) < 0.8
respond_if_not_happy = rng.random(100_000) < 0.1
responses = np.where(satisfaction_scores > 6, respond_if_happy, respond_if_not_happy)
response_scores = satisfaction_scores[responses]
print(f"Population Scores Mean = {satisfaction_scores.mean():.2f}, Responders Scores Mean = {response_scores.mean():.2f}")
# This is selection bias. The average score was 5.50 but the responders average score was 7.71 which shows 
# that people who were happy are more likely to respond to the survey. 