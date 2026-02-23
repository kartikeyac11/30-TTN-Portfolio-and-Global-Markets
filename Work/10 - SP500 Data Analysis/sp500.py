import pandas as pd

path = r"C:\Users\your_username\Downloads\wk_price_SP500.txt"

prices = pd.read_csv(path, header=None, sep=r"\s+")
prices.shape
prices.head(10)
