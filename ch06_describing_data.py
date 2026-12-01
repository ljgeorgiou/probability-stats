import numpy as np
import math
import matplotlib.pyplot as plt 

def describe(data: list[int | float]) -> dict[str, float | list[int | float]]:
    def percentile(sorted_data: np.ndarray, p: int) -> float:
        position = (p/100) * (len(sorted_data) - 1)
        a = math.floor(position)
        b = math.ceil(position)
        value_1 = sorted_data[a]
        value_2 = sorted_data[b]
        difference = value_2 - value_1
        fraction = position - a
        answer = float(value_1 + (fraction * difference))
        return answer

    sorted_data = np.sort(data)
    count = len(sorted_data)
    if count < 2:
        raise ValueError("Dataset must contain at least 2 values")
    mean = float(sum(sorted_data) / count)
    median = percentile(sorted_data, 50)
    lower_quartile = percentile(sorted_data, 25)
    upper_quartile = percentile(sorted_data, 75)
    interquartile_range = upper_quartile - lower_quartile

    outliers: list[int | float] = []
    lower_fence = lower_quartile - (1.5 * interquartile_range)
    upper_fence = upper_quartile + (1.5 * interquartile_range)
    for value in sorted_data:
        if value < lower_fence:
            outliers.append(float(value))
        elif value > upper_fence:
            outliers.append(float(value))

    minimum = float(sorted_data[0])
    maximum = float(sorted_data[-1])

    total_distance = 0
    for value in sorted_data:
        total_distance += (value - mean)**2
    population_variance = float(total_distance / count)
    sample_variance = float(total_distance / (count - 1))
    population_std = population_variance ** 0.5
    sample_std = sample_variance ** 0.5

    return {"count": count, "mean": mean, "median": median, "min": minimum, "max": maximum, "population std": population_std, "sample std": sample_std, "Q1": lower_quartile, "Q3": upper_quartile, "IQR": interquartile_range, "outliers": outliers}

print(describe([1, 2, 3, 4, 5])["Q1"])  # 2.0
print(describe([1, 2, 3, 4, 5])["Q3"])  # 4.0

salaries = np.array([25, 28, 30, 32, 35, 38, 40, 45, 50, 250])
print(describe(salaries)) # 'Q1': 30.5, 'median': 36.5, 'Q3': 43.75
print(np.percentile(salaries, [25, 50, 75])) # [30.5  36.5  43.75]

rng = np.random.default_rng(0)
data = rng.exponential(30, 1000)
print(describe(data))
plt.hist(data, bins=50)
plt.xlabel("Value"); plt.ylabel("Frequency"); plt.show()
# The mean (30.66) is higher than the median (22.30). This is because this data is right-skewed.
# So the few outliers drag the mean up but the median is outlier-resistant and is therefore smaller.