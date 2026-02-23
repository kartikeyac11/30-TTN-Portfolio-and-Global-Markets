import numpy as np
import matplotlib.pyplot as plt

# States
x = np.array([0, 1, 2])

def softmax(lam):
    logits = lam * x
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / exp_logits.sum()

def entropy(p):
    return -np.sum(p * np.log(p + 1e-12))

lambdas = np.linspace(-5, 5, 200)

entropies = []
expectations = []

for lam in lambdas:
    p = softmax(lam)
    entropies.append(entropy(p))
    expectations.append(np.dot(p, x))

plt.figure(figsize=(6,4))
plt.plot(expectations, entropies)
plt.xlabel("Expected value  E[X]")
plt.ylabel("Entropy  S(p)")
plt.title("Pareto frontier: Entropy vs Expectation")
plt.grid(True)
plt.show()
