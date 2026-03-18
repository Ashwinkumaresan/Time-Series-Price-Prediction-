import pandas as pd

# Load bandit simulation log
df = pd.read_csv("bandit_sim_log.csv")

# Check required columns
required_cols = {"offered_price", "reward"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# 1. Bandit (RL) revenue
bandit_revenue = df["reward"].sum()

# 2. Oracle revenue (best fixed offered_price)
oracle_revenue = (
    df.groupby("offered_price")["reward"].mean().max() * len(df)
)

# 3. Performance percentage
performance = (bandit_revenue / oracle_revenue) * 100

print("====================================")
print("📊 REINFORCEMENT LEARNING RESULTS")
print("====================================")
print(f"Bandit Revenue        : {bandit_revenue:.2f}")
print(f"Oracle Revenue        : {oracle_revenue:.2f}")
print(f"Performance (%)       : {performance:.2f}%")
print("====================================")
