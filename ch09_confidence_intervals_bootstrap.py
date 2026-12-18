import numpy as np

def proportion_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    se = np.sqrt((p * (1 - p)) / n)
    margin = z * se
    return p - margin, p + margin

def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    matching = []
    for _ in range(10_000):
        idx = rng.choice(len(y_true), size=len(y_true), replace=True)
        matching.append(np.mean(y_true[idx] == y_pred[idx]))
    return np.percentile(matching, [2.5, 97.5])

def fresh_test_sets_ci(n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    matching = []
    for _ in range(10_000):
        y_true = rng.random(n) < 0.6
        correct = rng.random(n) < 0.9
        y_pred = np.where(correct, y_true, ~y_true)
        matching.append(np.mean(y_true == y_pred))
    return np.percentile(matching, [2.5, 97.5])

rng = np.random.default_rng(0)

for n in [200, 30]:
    y_true = rng.random(n) < 0.6
    correct = rng.random(n) < 0.9
    y_pred = np.where(correct, y_true, ~y_true)

    successes = int(np.sum(y_true == y_pred))
    accuracy = successes / n
    formula = proportion_ci(successes, n)
    bootstrap = bootstrap_ci(y_true, y_pred, rng=rng)
    fresh = fresh_test_sets_ci(n, rng=rng)

    print(f"n = {n}: {accuracy * 100:.2f}% accuracy ({successes} out of {n} right)")
    print(f"  Formula:          {formula[0] * 100:.2f}% to {formula[1] * 100:.2f}%")
    print(f"  Bootstrap:        {bootstrap[0] * 100:.2f}% to {bootstrap[1] * 100:.2f}%")
    print(f"  Fresh test sets:  {fresh[0] * 100:.2f}% to {fresh[1] * 100:.2f}%")

# "93% vs 90% accuracy - the new model is better" on 30 examples does not mean that the new model is better. Look at the tests
# I did above. With 200 test examples the interval was about 9 percentage points wide, so the accuracy was roughly 90% +- 4.5%.
# With 30 test examples, the fresh test sets show the real interval is about 23 percentage points wide (76.67% to 100%)!
# My 30-example test even got lucky and scored 96.67% for a model that is really 90%. On 30 examples, 93% vs 90% is 28 vs 27
# right, a difference of a single example, which is far smaller than the interval. So we can't tell which model is better -
# we need to test both models on a lot more examples before 93% vs 90% means anything.