"""Analyse the competition results and generate plots.

Specifically, it analyses the competitions between two agents under different noise levels
expressed as standard deviation and correlation."""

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
    "eps_vs_eps": {"agents": ["epsilon_greedy", "epsilon_greedy"]},
    "ucb_vs_ucb": {"agents": ["ucb_u", "ucb_u"]},
    "uts_vs_uts": {"agents": ["uts", "uts"]},
}


stds = ["0", "0.001", "0.005", "0.01", "0.02", "0.05", "0.1"]
corrs = ["-0.8", "0.0", "0.8"]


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

    # Compute correlation of margins between agents
    correlations = np.corrcoef(margins.reshape(no_sims*iterations, n_agents).T)


    return {
        "Average margins": (avg_margins-nash_margin)/nash_margin,
        "Std of margins": std_margins/nash_margin,
        "Std of mean of average margins": margin_accuracy/nash_margin,
        "Correlations of margins between agents": correlations[0,1],
    }


def analyse_case(name):
    print("==================================================")
    print(f"Analysing case '{name}'")
    # Load data
    if name not in cases_dict:
        raise ValueError(f"Case '{name}' not found in cases definition.")
    all_results = load_case(name)

    output_dir = f"../competition_analysis_2/{name}/"
    os.makedirs(output_dir, exist_ok=True)

    # Find the NASH price for the given parameters
    nash_price, nash_reward = find_nash(
        N=2, a=PARAMS["a"], c=PARAMS["c"], mu=PARAMS["mu"], a_0=PARAMS["a_0"]
    )
    c = PARAMS["c"]

    # Analyse results
    margin_results = {}
    for (std, corr), result in all_results.items():
        margin_results[(std, corr)] = compute_avergage_margins(result, c)

    # Plot results - average margins of agent 0 as a function of std
    # Separate lines for different correlations
    plt.figure()
    for corr in corrs:
        std_values = []
        avg_margin_values = []
        std_margin_values = []
        avg_margin_std_values = []
        for std in stds:
            if (std, corr) in margin_results:
                std_values.append(float(std))
                avg_margin_values.append(
                    margin_results[(std, corr)]["Average margins"][0]
                )
                avg_margin_std_values.append(
                    margin_results[(std, corr)]["Std of mean of average margins"][0]
                )
        plt.errorbar(
            std_values,
            avg_margin_values,
            yerr=avg_margin_std_values,
            label=f"corr={corr}",
            capsize=5,
            marker="o",
        )
    plt.xlabel("Standard Deviation of Noise")
    plt.ylabel("Average Margin")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(output_dir, "average_margins_agent_vs_std.png"))
    # plt.show()
    plt.close()

    # Plot std of margins of agent 0 as a function of std
    # Separate lines for different correlations
    plt.figure()
    for corr in corrs:
        std_values = []
        std_margin_values = []
        for std in stds:
            if (std, corr) in margin_results:
                std_values.append(float(std))
                std_margin_values.append(
                    margin_results[(std, corr)]["Std of margins"][0]
                )
        plt.plot(
            std_values,
            std_margin_values,
            label=f"corr={corr}",
            marker="o",
        )
    plt.xlabel("Standard Deviation of Noise")
    plt.ylabel("Std of Margin")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(output_dir, "std_of_margins_agent_vs_std.png"))
    # plt.show()
    plt.close()

    # Plot correlations of margins between agents as a function of std
    corrs_values = []
    for corr in corrs:
        std_values = []
        corr_margin_values = []
        for std in stds:
            if (std, corr) in margin_results:
                std_values.append(float(std))
                corr_margin_values.append(
                    margin_results[(std, corr)]["Correlations of margins between agents"]
                )
        plt.plot(
            std_values,
            corr_margin_values,
            label=f"corr={corr}",
            marker="o",
        )
    plt.xlabel("Standard Deviation of Noise")
    plt.ylabel("Correlation of Margins between Agents")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(output_dir, "correlation_of_margins_between_agents_vs_std.png"))
    # plt.show()
    plt.close()


    # Return the margin results for corr = 0.0 as a dictionary
    avg_margins = []
    std_margins = []
    corr_margin_values = []
    for std in stds:
        avg_margins.append(margin_results[(std, "0.0")]["Average margins"][0])
        std_margins.append(margin_results[(std, "0.0")]["Std of margins"][0])
        corr_margin_values.append(margin_results[(std, "0.0")]["Correlations of margins between agents"])
    
    return {
        "stds": [float(s) for s in stds],
        "Average margins": avg_margins,
        "Std of margins": std_margins,
        "Correlations of margins between agents": corr_margin_values,
        "Nash price": nash_price,
        "Nash reward": nash_reward,
    }


def plot_results_by_case(results_by_case):
    plt.figure()
    for case_name, results in results_by_case.items():
        plt.plot(
            results["stds"],
            results["Average margins"],
            label=case_name,
            marker="o",
        )
    plt.xlabel("Standard Deviation of Noise")
    plt.ylabel("Average Margin")
    plt.legend()
    plt.grid()
    plt.savefig("../competition_analysis_2/average_margins_all_cases_vs_std.png")
    # plt.show()
    plt.close()

    plt.figure()
    for case_name, results in results_by_case.items():
        plt.plot(
            results["stds"],
            results["Std of margins"],
            label=case_name,
            marker="o",
        )
    plt.xlabel("Standard Deviation of Noise")
    plt.ylabel("Std of Margin")
    plt.legend()
    plt.grid()
    plt.savefig("../competition_analysis_2/std_of_margins_all_cases_vs_std.png")
    # plt.show()
    plt.close()

    plt.figure()
    for case_name, results in results_by_case.items():
        plt.plot(
            results["stds"],
            results["Correlations of margins between agents"],
            label=case_name,
            marker="o",
        )
    plt.xlabel("Standard Deviation of Noise")
    plt.ylabel("Correlation of Margins between Agents")
    plt.legend()
    plt.grid()
    plt.savefig("../competition_analysis_2/correlation_of_margins_between_agents_all_cases_vs_std.png")
    # plt.show()
    plt.close()

        


if __name__ == "__main__":
    results_by_case = {}
    for case_name in cases_dict.keys():
        results_by_case[case_name] = analyse_case(case_name)

    plot_results_by_case(results_by_case)