import numpy as np

class DiscreteRV:
    def __init__(self, values: list[float], probabilities: list[float]) -> None:
        if len(values) != len(probabilities):
            raise ValueError("Values list and probabilities list must be the same size")
        probability_total: float = sum(probabilities)
        if abs(probability_total - 1) > 1e-9:
            raise ValueError(f"Probabilities must sum to 1. The probability values you gave sum to {probability_total:.4f}")
        self.values: list[float] = values
        self.probabilities: list[float] = probabilities

    def mean(self) -> float:
        total: float = 0   
        for value, probability in zip(self.values, self.probabilities):
            total += value * probability
        return total

    def variance(self) -> float:
        mean: float = self.mean()
        variance_total: float = 0
        for value, probability in zip(self.values, self.probabilities):
            variance_total += ((value - mean)**2) * probability
        return variance_total

    def std(self) -> float:
        return self.variance() ** 0.5

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.values, size=n, p=self.probabilities)

rng = np.random.default_rng(0)

# Mean, Variance, and Standard Deviation for flipping three coins. Random variable = number of heads
number_of_heads = DiscreteRV([0, 1, 2, 3], [1/8, 3/8, 3/8, 1/8])
print(number_of_heads.mean())      # 1.5
print(number_of_heads.variance())  # 0.75
print(number_of_heads.std())       # 0.87
heads_array = number_of_heads.sample(500_000, rng)
print(heads_array.mean())          # 1.50
print(heads_array.var())           # 0.75
print(heads_array.std())           # 0.87

# Mean, Variance, and Standard Deviation for a Dice
dice = DiscreteRV([1, 2, 3, 4, 5, 6], [1/6, 1/6, 1/6, 1/6, 1/6, 1/6])
print(dice.mean())        # 3.50
print(dice.variance())    # 2.92
print(dice.std())         # 1.71
dice_array = dice.sample(500_000, rng)
print(dice_array.mean())  # 3.50
print(dice_array.var())   # 2.92
print(dice_array.std())   # 1.71

# Below I model a simple insurance policy (premium £300, 1% chance of a £20,000 claim)
insurance_policy = DiscreteRV([300, -19_700], [0.99, 0.01])
print(insurance_policy.mean()) # 100.0
print(insurance_policy.std())  # 1990.0
# The average profit the company makes is £100 per customer, give or take £1,990. The give or take is about 20 times
# bigger than the profit, so with only one customer it's basically a gamble: 99% of the time they make £300, but 1% of
# the time they lose £19,700. With 100 customers, the average profit is £10,000 give or take £19,900, so the swings are
# still bigger than the profit and a loss is quite possible. With 10,000 customers, it's £1,000,000 give or take
# £199,000. The profit grows faster than the swings, so now the swings are small compared to the profit and the
# insurer is almost certain to make money.