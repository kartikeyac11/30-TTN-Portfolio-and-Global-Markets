import numpy as np
import pandas as pd
import yfinance as yf

tickers = ["AAPL", "MSFT", "NSRGY", "TM", "SHEL"]

start_date = "2024-01-01"
end_date = "2024-06-30"

# Download monthly data
data = yf.download(
    tickers,
    start=start_date,
    end=end_date,
    interval="1mo",
    group_by="ticker",
    auto_adjust=False
)

# Extract CLOSE prices correctly from MultiIndex
close_prices = pd.DataFrame({
    ticker: data[ticker]["Close"]
    for ticker in tickers
})

# Drop missing rows
close_prices = close_prices.dropna()

# Compute returns
returns = close_prices.pct_change().dropna()
mean_returns = returns.mean()
cov_matrix = returns.cov()

# Monte Carlo simulation
num_portfolios = 100_000
results = np.zeros((3, num_portfolios))
weights_list = []

for i in range(num_portfolios):
    weights = np.random.random(len(tickers))
    weights /= np.sum(weights)

    port_return = np.dot(weights, mean_returns)
    port_vol = np.sqrt(weights.T @ cov_matrix @ weights)
    sharpe = port_return / port_vol

    results[:, i] = [port_return, port_vol, sharpe]
    weights_list.append(weights)

# Optimal portfolio
idx = np.argmax(results[2])
optimal_weights = weights_list[idx]

print("\n===== OPTIMAL PORTFOLIO =====\n")
for t, w in zip(tickers, optimal_weights):
    print(f"{t}: {w:.3f}")

print("\nExpected Monthly Return:", results[0, idx])
print("Monthly Volatility:", results[1, idx])
print("Sharpe Ratio:", results[2, idx])
