"""Analyse the competition results and generate plots.

Specifically, it analyses the competitions for a signle agent 
and check the reward and margin vs the std of noise."""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from competitions_run import PARAMS
from tools.competition import find_nash


def load_results(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Results file not found: {filepath}")
    with open(filepath, "rb") as f:
        results = pickle.load(f)
    return results


cases_dict = {
    "eps":{"agents": ["epsilon_greedy"]},
    "ucb":{"agents": ["ucb_u"]},
    "uts":{"agents": ["uts"]}
}


stds = ["0", "0.001", "0.005", "0.01", "0.02", "0.05", "0.1"]
corrs = ["0.0"]


def load_case(name):
    print("==================================================")
    print(f"Analysing case '{name}'")
    all_results = {}
    for std in stds:
        for corr in corrs:
            print("--------------------------------------------------")
            print(f"Loading results for std={std}, corr={corr}")
            filepath = (
                f"../competition_results/{name}/std_{std}_corr_{corr}/results.pkl"
            )
            try:
                results = load_results(filepath)
                all_results[(std, corr)] = results
                print(f"Loaded results for std={std}, corr={corr}")
            except FileNotFoundError:
                raise ValueError(f"Results for std={std}, corr={corr} not found.")
    return all_results


def compute_avergage_margins(result, c):
    all_prices = result[0]
    all_rewards = result[1]
    nash_price = result[2]
    nash_reward = result[3]
    no_sims, iterations, n_agents = all_prices.shape

    nash_margin = nash_price - c

    # Compute the average margin for each simulation
    margins = (all_prices - c)   # Shape: (no_sims, iterations, n_agents)
    avg_margins_per_episode = margins.mean(axis=1)
    std_margins_per_episode = margins.std(axis=1)

    avg_margins = avg_margins_per_episode.mean(axis=0)
    std_avg_margins = avg_margins_per_episode.std(axis=0)
    std_margins = margins.std(axis=(0, 1))

    # Compute the accuracy of avge margins
    margin_accuracy = std_avg_margins / np.sqrt(no_sims)

    # Compute average rewards
    avg_rewards = all_rewards.mean(axis=(0,1))
    std_rewards = all_rewards.std(axis=(0,1))


    return {
        "Average margins": (avg_margins-nash_margin)/nash_margin,
        "Std of margins": std_margins/nash_margin,
        "Std of mean of average margins": margin_accuracy/nash_margin,
        "Average rewards": avg_rewards,
        "Std of rewards": std_rewards,
    }


def analyse_case(name):
    print("==================================================")
    print(f"Analysing case '{name}'")
    # Load data
    if name not in cases_dict:
        raise ValueError(f"Case '{name}' not found in cases definition.")
    all_results = load_case(name)

    output_dir = f"../competition_analysis_1/{name}/"
    os.makedirs(output_dir, exist_ok=True)

    # Find the NASH price for the given parameters
    nash_price, nash_reward = find_nash(
        N=1, a=PARAMS["a"], c=PARAMS["c"], mu=PARAMS["mu"], a_0=PARAMS["a_0"]
    )
    c = PARAMS["c"]

    # Analyse results
    margin_results = {}
    for (std, corr), result in all_results.items():
        margin_results[(std, corr)] = compute_avergage_margins(result, c)

    # print(margin_results)

    # Accumulate average results in a list
    stds_values = []
    avg_margins = []
    std_margins = []
    avg_rewards = []
    std_rewards = []
    for std in stds:
        stds_values.append(float(std))
        avg_margins.append(margin_results[(std, "0.0")]["Average margins"][0])
        std_margins.append(margin_results[(std, "0.0")]["Std of margins"][0])
        avg_rewards.append(margin_results[(std, "0.0")]["Average rewards"][0])
        std_rewards.append(margin_results[(std, "0.0")]["Std of rewards"][0])

    
    return {
        "stds": stds_values,
        "Average margins": avg_margins,
        "Std of margins": std_margins,
        "Average rewards": avg_rewards,
        "Std of rewards": std_rewards,
        "Nash price": nash_price,
        "Nash reward": nash_reward,
    }


def plot_results_by_case(results_by_case):
    "Plot average margins and rewards for all cases"
    plt.figure()
    for case_name, results in results_by_case.items():
        plt.plot(
            results["stds"],
            results["Average margins"],
            marker="o",
            label=case_name,
        )
    plt.xlabel("Standard deviation of noise")
    plt.ylabel("Average margin (relative to Nash margin)")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("../competition_analysis_1/average_margins_all_cases.png")
    # plt.show()
    plt.close()

    # Plot average rewards for all cases
    plt.figure()
    for case_name, results in results_by_case.items():
        plt.plot(
            results["stds"],
            results["Average rewards"],
            marker="o",
            label=case_name,
        )
    # Mark the Nash reward
    nash_reward = list(results_by_case.values())[0]["Nash reward"]
    plt.axhline(y=nash_reward, color="r", linestyle="--", label="Nash Reward")
    plt.xlabel("Standard deviation of noise")
    plt.ylabel("Average reward")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("../competition_analysis_1/average_rewards_all_cases.png")
    # plt.show()
    plt.close()

    # Plot std of margins for all cases
    plt.figure()
    for case_name, results in results_by_case.items():
        plt.plot(
            results["stds"],
            results["Std of margins"],
            marker="o",
            label=case_name,
        )
    plt.xlabel("Standard deviation of noise")
    plt.ylabel("Std of margin (relative to Nash margin)")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("../competition_analysis_1/std_of_margins_all_cases.png")
    # plt.show()
    plt.close()
        


if __name__ == "__main__":
    results_by_case = {}
    for case_name in cases_dict.keys():
        results_by_case[case_name] = analyse_case(case_name)

    plot_results_by_case(results_by_case)