import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================================
# LOAD BANDIT SIMULATION LOG
# ======================================================
df = pd.read_csv("bandit_sim_log.csv")

# Expecting columns:
# t, offered_price, orders, reward, cum_reward, regret

print("Loaded rows:", len(df))
print(df.head())

# ======================================================
# PLOT CUMULATIVE REWARD OVER TIME
# ======================================================
plt.figure(figsize=(10, 5))
sns.lineplot(x=df["t"], y=df["cum_reward"])
plt.title("Bandit Cumulative Reward Over Time")
plt.xlabel("Round (t)")
plt.ylabel("Cumulative Reward")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("bandit_convergence_example.png", dpi=300)
print("Saved: bandit_convergence_example.png")

# ======================================================
# OPTIONAL: PLOT REGRET OVER TIME
# ======================================================
plt.figure(figsize=(10, 5))
sns.lineplot(x=df["t"], y=df["regret"])
plt.title("Instant Regret Over Time")
plt.xlabel("Round (t)")
plt.ylabel("Regret")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("bandit_regret_plot.png", dpi=300)
print("Saved: bandit_regret_plot.png")

# ======================================================
# OPTIONAL: PLOT OFFERED PRICE TRAJECTORY
# ======================================================
plt.figure(figsize=(10, 5))
sns.lineplot(x=df["t"], y=df["offered_price"])
plt.title("Price Arms Selected Over Time")
plt.xlabel("Round (t)")
plt.ylabel("Offered Price")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("bandit_price_selection.png", dpi=300)
print("Saved: bandit_price_selection.png")

print("\nAll plots generated successfully.")
