import numpy as np
import matplotlib.pyplot as plt
import os

# Path to Downloads folder (Windows)
filename = os.path.expanduser(r"~\Downloads\wk_price_SP500.txt")

# Load data
data = np.loadtxt(filename)

print("Loaded:", filename)
print("Number of points:", len(data))
print("First 10 values:", data[:10])

# Time index (weekly)
t = np.arange(len(data))

# Plot prices
plt.figure()
plt.plot(t, data)
plt.xlabel("Time (weeks)")
plt.ylabel("S&P 500 value")
plt.title("S&P 500 Weekly Time Series")
plt.grid(True)
plt.show()

# Log prices
log_price = np.log(data)

plt.figure()
plt.plot(t, log_price)
plt.xlabel("Time (weeks)")
plt.ylabel("Log Price")
plt.title("Log S&P 500 Prices")
plt.grid(True)
plt.show()

# Log returns
log_returns = np.diff(log_price)

plt.figure()
plt.plot(log_returns)
plt.xlabel("Time (weeks)")
plt.ylabel("Log Return")
plt.title("Weekly Log Returns")
plt.grid(True)
plt.show()

print("Mean return:", np.mean(log_returns))
print("Volatility:", np.std(log_returns))
