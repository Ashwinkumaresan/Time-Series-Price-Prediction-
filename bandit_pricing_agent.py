#!/usr/bin/env python3
"""
bandit_pricing_agent.py

Implements:
 - Thompson Sampling (Gaussian reward model)
 - UCB1 (standard)
 - Safe arms generation using ML predicted price + elasticity prior
 - Simulated environment using constant-elasticity demand model:
      D(p) = D0 * (p / p0) ** elasticity
   and optionally noisy Poisson draws for observed orders.

Modes:
 - simulate : run many rounds in simulated environment for a single demo product
 - simulate_from_preds : run simulations using predictions CSV and elasticity priors
 - online_once : pick a price arm for a product (logs to bandit_logs.csv) - for real-world integration

Outputs:
 - bandit_logs.csv (append mode)
 - bandit_simulation_summary.csv (simulate_from_preds mode)
"""

import argparse, os, math, time, json
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import norm, poisson

# --------------------------
# Helpers & demand model
# --------------------------
def revenue_from_elasticity(current_price, current_demand, elasticity, price):
    """R(p) = p * D0 * (p/p0)^elasticity"""
    if current_price <= 0 or current_demand <= 0:
        return 0.0
    demand = current_demand * (price / current_price) ** elasticity
    return price * demand

def simulate_orders(current_price, current_demand, elasticity, offered_price, noise_poisson=True):
    """
    Simulate observed orders for offered_price using constant-elasticity demand.
    Returns (orders, revenue)
    """
    expected_d = current_demand * (offered_price / current_price) ** elasticity
    if expected_d < 0:
        expected_d = 0.0
    # Add noise: Poisson or Gaussian
    if noise_poisson:
        # Poisson with mean expected_d
        orders = poisson.rvs(mu=max(0.0001, expected_d))
    else:
        orders = max(0, int(np.random.normal(expected_d, max(1.0, 0.2 * expected_d))))
    revenue = orders * offered_price
    return int(orders), float(revenue)

# --------------------------
# Arm generation
# --------------------------
def generate_arms(p_hat, elasticity_prior, opt_price_prior=None, n_arms=5, band_pct=0.15):
    """
    Create a list of candidate prices (arms).
    p_hat: predicted price from ML
    elasticity_prior: estimated elasticity (float)
    opt_price_prior: optional recommended optimal price from elasticity script
    band_pct: default ± percentage around p_hat to cover exploration
    """
    arms = []
    # core arms: p_hat * multipliers
    multipliers = [0.95, 1.00, 1.05]
    # include opt_price if present and distinct
    if opt_price_prior is not None and not np.isnan(opt_price_prior):
        multipliers.append(opt_price_prior / p_hat if p_hat>0 else 1.0)
    # ensure unique and sensible
    multipliers = list(dict.fromkeys(multipliers))
    # extend if fewer than n_arms: add evenly between (1-band_pct) and (1+band_pct)
    if len(multipliers) < n_arms:
        extra = np.linspace(1 - band_pct, 1 + band_pct, n_arms)
        multipliers = list(dict.fromkeys(list(multipliers) + list(extra)))
    # format arms as absolute prices
    for m in multipliers:
        if m <= 0:
            continue
        arms.append(round(float(p_hat) * float(m), 2))
    # final dedupe and sort
    arms = sorted(list(dict.fromkeys(arms)))
    return arms[:n_arms]

# --------------------------
# Thompson Sampling (Gaussian reward)
# --------------------------
class ThompsonGaussian:
    def __init__(self, arms):
        self.arms = arms
        self.N = len(arms)
        # Gaussian rewards: track sample mean and sample precision
        self.counts = np.zeros(self.N, dtype=int)
        self.sum_rewards = np.zeros(self.N, dtype=float)
        self.sum_sq = np.zeros(self.N, dtype=float)
        # Prior: normal(0, sigma0^2). Using weakly informative prior
        self.mu0 = 0.0
        self.sigma0 = 1000.0
        # For posterior sampling we approximate using Normal with mean = sample mean,
        # variance = sample variance / n (use small floor)
        self.min_var = 1e-3

    def select_arm(self):
        # draw posterior samples for each arm
        samples = []
        for i in range(self.N):
            if self.counts[i] == 0:
                # draw from prior
                s = np.random.normal(self.mu0, self.sigma0)
            else:
                # sample from Normal(mean, var/n)
                mean = self.sum_rewards[i] / self.counts[i]
                var = max(self.min_var, (self.sum_sq[i] / self.counts[i] - mean**2))
                se = math.sqrt(var / max(1, self.counts[i]))
                s = np.random.normal(mean, se)
            samples.append(s)
        return int(np.argmax(samples))

    def update(self, arm_index, reward):
        i = int(arm_index)
        self.counts[i] += 1
        self.sum_rewards[i] += reward
        self.sum_sq[i] += reward*reward

    def get_stats(self):
        means = np.divide(self.sum_rewards, np.maximum(1, self.counts))
        return {"counts": self.counts.tolist(), "means": means.tolist(), "arms": self.arms}

# --------------------------
# UCB1
# --------------------------
class UCB1:
    def __init__(self, arms):
        self.arms = arms
        self.N = len(arms)
        self.counts = np.zeros(self.N, dtype=int)
        self.sum_rewards = np.zeros(self.N, dtype=float)
        self.total = 0

    def select_arm(self):
        # if any arm not tried, pick it first
        for i in range(self.N):
            if self.counts[i] == 0:
                return i
        # compute UCB value
        ucb_values = []
        for i in range(self.N):
            avg = self.sum_rewards[i] / self.counts[i]
            bonus = math.sqrt(2 * math.log(max(1, self.total)) / self.counts[i])
            ucb_values.append(avg + bonus)
        return int(np.argmax(ucb_values))

    def update(self, arm_index, reward):
        i = int(arm_index)
        self.counts[i] += 1
        self.sum_rewards[i] += reward
        self.total += 1

    def get_stats(self):
        means = np.divide(self.sum_rewards, np.maximum(1, self.counts))
        return {"counts": self.counts.tolist(), "means": means.tolist(), "arms": self.arms}

# --------------------------
# Simulation runner (single product)
# --------------------------
def simulate_product(p_hat, cur_price, cur_demand, elasticity, opt_price_prior=None,
                     agent_type="thompson", n_rounds=1000, noise_poisson=True):
    arms = generate_arms(p_hat, elasticity, opt_price_prior=opt_price_prior)
    if agent_type == "ucb":
        agent = UCB1(arms)
    else:
        agent = ThompsonGaussian(arms)

    log = []
    cum_reward = 0.0
    best_possible = []
    # compute best possible revenue (oracle) under elasticity as baseline
    # search multipliers from 0.5 to 1.5
    ms = np.linspace(0.5, 1.5, 201)
    oracle_vals = [revenue_from_elasticity(cur_price, cur_demand, elasticity, cur_price*m) for m in ms]
    oracle_best = max(oracle_vals) if len(oracle_vals)>0 else 0.0

    for t in range(n_rounds):
        a = agent.select_arm()
        offered_price = arms[a]
        orders, reward = simulate_orders(cur_price, cur_demand, elasticity, offered_price, noise_poisson=noise_poisson)
        agent.update(a, reward)
        cum_reward += reward
        regret = oracle_best - revenue_from_elasticity(cur_price, cur_demand, elasticity, offered_price)
        log.append({
            "t": t,
            "arm_index": a,
            "offered_price": offered_price,
            "orders": orders,
            "reward": reward,
            "cum_reward": cum_reward,
            "regret": regret
        })
    stats = agent.get_stats()
    return {"arms": arms, "log": pd.DataFrame(log), "stats": stats, "cumulative_reward": cum_reward, "oracle_best": oracle_best}

# --------------------------
# Batch simulate using predictions + priors
# --------------------------
def simulate_from_predictions(pred_csv, elastic_csv, n_rounds=500, agent_type="thompson", out_csv="bandit_simulation_summary.csv"):
    preds = pd.read_csv(pred_csv, parse_dates=["date"] if "date" in pd.read_csv(pred_csv, nrows=0).columns else None)
    el = pd.read_csv(elastic_csv)
    el_map = el.set_index("url").to_dict(orient="index")
    products = []
    summary_rows = []
    for url, g in tqdm(preds.groupby("url"), desc="Products"):
        # take latest prediction row
        row = g.sort_values("date").iloc[-1] if "date" in g.columns else g.iloc[-1]
        p_hat = float(row.get("pred_next_price", row.get("pred_price", row.get("predicted_price_tomorrow", np.nan))))
        if np.isnan(p_hat):
            continue
        cur_price = float(row.get("last_price", p_hat))
        # approximate current demand: use 1.0 baseline (relative)
        cur_demand = 1.0
        # elasticity from file or fallback
        if url in el_map:
            e = float(el_map[url].get("mean_prior_elasticity", el_map[url].get("elasticity", -0.5)))
            optp = float(el_map[url].get("opt_price_prior", np.nan)) if "opt_price_prior" in el_map[url] else np.nan
        else:
            e = -0.5
            optp = np.nan
        res = simulate_product(p_hat, cur_price, cur_demand, e, opt_price_prior=optp, agent_type=agent_type, n_rounds=n_rounds)
        # aggregate
        summary_rows.append({
            "url": url,
            "n_rounds": n_rounds,
            "arms": json.dumps(res["arms"]),
            "cum_reward": res["cumulative_reward"],
            "oracle_best": res["oracle_best"],
            "reward_ratio": res["cumulative_reward"] / (res["oracle_best"] * n_rounds) if res["oracle_best"]>0 else np.nan,
            "e_prior": e
        })
    s_df = pd.DataFrame(summary_rows)
    s_df.to_csv(out_csv, index=False)
    print("Saved simulation summary:", out_csv)
    return s_df

# --------------------------
# Online once (decision + log append)
# --------------------------
def online_once(product_url, p_hat, cur_price, cur_demand, elasticity, opt_price_prior=None, agent_type="thompson"):
    arms = generate_arms(p_hat, elasticity, opt_price_prior=opt_price_prior)
    # initialize very small agent for selection (no history) -> Thompson prior or UCB initial
    if agent_type == "ucb":
        agent = UCB1(arms)
    else:
        agent = ThompsonGaussian(arms)
    # choose and return arm (no update)
    arm_index = agent.select_arm()
    chosen_price = arms[arm_index]
    log_row = {
        "ts": datetime.utcnow().isoformat(),
        "url": product_url,
        "p_hat": p_hat,
        "cur_price": cur_price,
        "elasticity": elasticity,
        "opt_price_prior": opt_price_prior,
        "chosen_price": chosen_price,
        "arm_index": arm_index,
        "agent": agent_type
    }
    # append to bandit_logs.csv
    outpath = "bandit_logs.csv"
    df = pd.DataFrame([log_row])
    if os.path.exists(outpath):
        df.to_csv(outpath, mode="a", header=False, index=False)
    else:
        df.to_csv(outpath, index=False)
    print("Logged decision:", log_row)
    return log_row

# --------------------------
# CLI
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simulate", "simulate_from_preds", "online_once"], required=True)
    parser.add_argument("--predictions", help="predictions.csv path (for simulate_from_preds)")
    parser.add_argument("--elasticity", help="elasticity CSV (simulated_elasticity_summary.csv)")
    parser.add_argument("--product_url", help="product url (online_once)")
    parser.add_argument("--p_hat", type=float, help="predicted price (online_once)")
    parser.add_argument("--cur_price", type=float, help="current price (online_once)")
    parser.add_argument("--cur_demand", type=float, default=1.0, help="baseline demand (online_once)")
    parser.add_argument("--elastic_value", type=float, default=-0.5, help="elasticity fallback (online_once)")
    parser.add_argument("--opt_price", type=float, default=np.nan, help="opt_price prior (online_once)")
    parser.add_argument("--agent", choices=["thompson","ucb"], default="thompson")
    parser.add_argument("--n_rounds", type=int, default=1000)
    parser.add_argument("--n_products", type=int, default=200, help="limit products when simulating from preds")
    args = parser.parse_args()

    if args.mode == "simulate":
        # simple demo product
        p_hat = 499.0
        cur_price = 499.0
        cur_demand = 1.0
        elasticity = -0.5
        print(f"Simulating demo product (p_hat={p_hat}, elasticity={elasticity}) for {args.n_rounds} rounds")
        res = simulate_product(p_hat, cur_price, cur_demand, elasticity, opt_price_prior=None, agent_type=args.agent, n_rounds=args.n_rounds)
        res["log"].to_csv("bandit_sim_log.csv", index=False)
        print("Saved simulation log: bandit_sim_log.csv")
        print("Cumulative reward:", res["cumulative_reward"], "Arms:", res["arms"])
    elif args.mode == "simulate_from_preds":
        if not args.predictions or not args.elasticity:
            print("predict and elasticity CSV required.")
            return
        s = simulate_from_predictions(args.predictions, args.elasticity, n_rounds=args.n_rounds, agent_type=args.agent, out_csv="bandit_simulation_summary.csv")
        print(s.head())
    else: # online_once
        if not args.product_url or args.p_hat is None or args.cur_price is None:
            print("Provide product_url, p_hat and cur_price for online_once mode.")
            return
        log = online_once(args.product_url, args.p_hat, args.cur_price, args.cur_demand, args.elastic_value, opt_price_prior=args.opt_price, agent_type=args.agent)
        print("Decision logged to bandit_logs.csv")

if __name__ == "__main__":
    main()
