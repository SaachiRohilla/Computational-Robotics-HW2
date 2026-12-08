import numpy as np
import matplotlib.pyplot as plt
import json
import csv

from starter import load, wrap


def motion_model(q, odometry):
    x, y, theta = q
    r1, d, r2 = odometry

    alpha = theta + r1

    return np.array([
        x + d * np.cos(alpha),
        y + d * np.sin(alpha),
        wrap(theta + r1 + r2)
    ])


def dead_reckoning(data):
    mu = np.array(
        data["initial_mean"], dtype=float
    )

    mu[2] = wrap(mu[2])

    results = []

    results.append({
        "step": 0,
        "timestamp_s": data["initial_timestamp_s"],
        "mean": mu.tolist()
    })

    for record in data["records"]:

        odometry = np.array(
            record["odometry"], dtype=float
        )

        mu = motion_model(mu, odometry)

        results.append({
            "step": record["step"],
            "timestamp_s": record["timestamp_s"],
            "mean": mu.tolist()
        })

    return results


def load_results(filename):
    with open(filename, "r") as file:
        return json.load(file)


def load_ground_truth():
    data = load("localization_truth")

    return np.array(data["states"], dtype=float)


def get_estimates(results):
    return np.array([
        result["mean"] for result in results
    ])


def get_timestamps(results):
    return np.array([
        result["timestamp_s"] for result in results
    ])


def position_error(estimates, ground_truth):

    dx = estimates[:, 0] - ground_truth[:, 0]
    dy = estimates[:, 1] - ground_truth[:, 1]

    return np.sqrt(dx**2 + dy**2)


def heading_error(estimates, ground_truth):

    errors = []

    for i in range(len(estimates)):

        error = wrap(
            estimates[i, 2] - ground_truth[i, 2]
        )

        errors.append(abs(error))

    return np.array(errors)


def calculate_rmse(estimates, ground_truth):

    # Exclude initialization from both metrics.
    estimates = estimates[1:]
    ground_truth = ground_truth[1:]

    pos_errors = position_error(
        estimates, ground_truth
    )

    theta_errors = heading_error(
        estimates, ground_truth
    )

    position_rmse = np.sqrt(
        np.mean(pos_errors**2)
    )

    heading_rmse = np.sqrt(
        np.mean(theta_errors**2)
    )

    return position_rmse, heading_rmse


def compare_filters(all_results, ground_truth):

    metrics = []

    print("\nFilter Comparison")

    for name, results in all_results.items():

        estimates = get_estimates(results)

        if estimates.shape != ground_truth.shape:
            raise ValueError(
                f"Shape mismatch for {name}"
            )

        position_rmse, heading_rmse = calculate_rmse(
            estimates, ground_truth
        )

        metrics.append({
            "method": name,
            "position_rmse": float(position_rmse),
            "heading_rmse": float(heading_rmse)
        })

        print("\nMethod:", name)
        print("Position RMSE:", position_rmse)
        print("Heading RMSE:", heading_rmse)

    return metrics


def save_metrics(metrics):

    with open("q5_comparison_metrics.json", "w") as file:
        json.dump(metrics, file, indent=2)

    with open(
        "q5_comparison_metrics.csv", "w", newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Method",
            "Position RMSE (m)",
            "Heading RMSE (rad)"
        ])

        for metric in metrics:

            writer.writerow([
                metric["method"],
                metric["position_rmse"],
                metric["heading_rmse"]
            ])

    print("\nComparison metrics saved.")


def plot_trajectories(
    all_results,
    ground_truth,
    landmarks,
    landmark_ids
):

    plt.figure(figsize=(10, 8))

    plt.plot(
        ground_truth[:, 0],
        ground_truth[:, 1],
        "k--",
        linewidth=3,
        label="Ground Truth"
    )

    colors = [
        "orange",
        "blue",
        "green",
        "purple",
        "brown"
    ]

    for i, (name, results) in enumerate(
        all_results.items()
    ):

        estimates = get_estimates(results)

        plt.plot(
            estimates[:, 0],
            estimates[:, 1],
            "o-",
            color=colors[i],
            markersize=3,
            label=name
        )

    plt.scatter(
        landmarks[:, 0],
        landmarks[:, 1],
        color="red",
        marker="*",
        s=200,
        label="Landmarks"
    )

    for i in range(len(landmarks)):

        plt.annotate(
            f"Landmark {landmark_ids[i]}",
            (
                landmarks[i, 0] + 0.1,
                landmarks[i, 1] + 0.1
            )
        )

    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Localization Trajectory Comparison")

    plt.legend()
    plt.grid()
    plt.gca().set_aspect("equal")

    plt.tight_layout()

    plt.savefig(
        "q5_trajectory_comparison.png", dpi=300
    )


def plot_errors(all_results, ground_truth):

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 9)
    )

    colors = [
        "orange",
        "blue",
        "green",
        "purple",
        "brown"
    ]

    for i, (name, results) in enumerate(
        all_results.items()
    ):

        estimates = get_estimates(results)

        timestamps = get_timestamps(results)

        pos_errors = position_error(
            estimates, ground_truth
        )

        theta_errors = heading_error(
            estimates, ground_truth
        )

        axes[0].plot(
            timestamps[1:],
            pos_errors[1:],
            "o-",
            color=colors[i],
            markersize=4,
            label=name
        )

        axes[1].plot(
            timestamps[1:],
            theta_errors[1:],
            "o-",
            color=colors[i],
            markersize=4,
            label=name
        )

    axes[0].set_title("Position Error Over Time")
    axes[0].set_ylabel("Position Error (m)")
    axes[0].set_xlabel("Time (s)")
    axes[0].legend()
    axes[0].grid()

    axes[1].set_title("Heading Error Over Time")
    axes[1].set_ylabel("Heading Error (rad)")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()

    plt.savefig(
        "q5_error_comparison.png", dpi=300
    )


def plot_ess(results):

    timestamps = get_timestamps(results)

    ess = np.array([
        result["ess"] for result in results
    ])

    plt.figure(figsize=(10, 6))

    plt.plot(
        timestamps,
        ess,
        "bo-",
        label="Particle Filter Seed 0"
    )

    plt.axhline(
        300,
        color="gray",
        linestyle="--",
        label="Maximum ESS"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Effective Sample Size")
    plt.title("Particle Filter ESS Before Resampling")

    plt.ylim(0, 315)

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig("q5_ess_seed_0.png", dpi=300)


def print_comparison(metrics):

    filters = [
        metric for metric in metrics
        if metric["method"] != "Dead Reckoning"
    ]

    best_position = min(
        filters,
        key=lambda x: x["position_rmse"]
    )

    best_heading = min(
        filters,
        key=lambda x: x["heading_rmse"]
    )

    print("\nComparison Summary")

    print("\nLowest Position RMSE:")
    print(best_position["method"])
    print(best_position["position_rmse"])

    print("\nLowest Heading RMSE:")
    print(best_heading["method"])
    print(best_heading["heading_rmse"])

    ekf = next(
        metric for metric in metrics
        if metric["method"] == "EKF"
    )

    for metric in metrics:

        if not metric["method"].startswith("PF"):
            continue

        print("\nEKF vs.", metric["method"])

        if ekf["position_rmse"] < metric["position_rmse"]:
            print("Lower position RMSE: EKF")

        elif ekf["position_rmse"] > metric["position_rmse"]:
            print("Lower position RMSE:", metric["method"])

        else:
            print("Position RMSE: Equal")

        if ekf["heading_rmse"] < metric["heading_rmse"]:
            print("Lower heading RMSE: EKF")

        elif ekf["heading_rmse"] > metric["heading_rmse"]:
            print("Lower heading RMSE:", metric["method"])

        else:
            print("Heading RMSE: Equal")


def main():

    data = load("localization_log")

    landmarks = np.array(
        data["landmarks"], dtype=float
    )

    landmark_ids = data["landmark_ids"]

    # Ground truth is used only for evaluation.
    ground_truth = load_ground_truth()

    # Run dead reckoning.
    dead_results = dead_reckoning(data)

    # Load Problem 3 results.
    ekf_results = load_results(
        "q3_ekf_results.json"
    )

    # Load Problem 4 results.
    pf_results = {}

    for seed in [0, 1, 2]:

        pf_results[seed] = load_results(
            f"q4_pf_seed_{seed}.json"
        )

    all_results = {
        "Dead Reckoning": dead_results,
        "EKF": ekf_results,
        "PF Seed 0": pf_results[0],
        "PF Seed 1": pf_results[1],
        "PF Seed 2": pf_results[2]
    }

    expected_steps = [
        0, *[record["step"] for record in data["records"]]
    ]

    expected_times = [
        data["initial_timestamp_s"],
        *[record["timestamp_s"] for record in data["records"]]
    ]

    for name, results in all_results.items():

        if [r["step"] for r in results] != expected_steps:
            raise ValueError(f"Step mismatch for {name}")

        if [r["timestamp_s"] for r in results] != expected_times:
            raise ValueError(f"Timestamp mismatch for {name}")

    # Calculate RMSE metrics.
    metrics = compare_filters(
        all_results, ground_truth
    )

    save_metrics(metrics)

    print_comparison(metrics)

    # Save dead reckoning results.
    with open("q5_dead_reckoning.json", "w") as file:
        json.dump(dead_results, file, indent=2)

    # Generate all required plots.
    plot_trajectories(
        all_results,
        ground_truth,
        landmarks,
        landmark_ids
    )

    plot_errors(
        all_results,
        ground_truth
    )

    plot_ess(pf_results[0])

    plt.show()


if __name__ == "__main__":
    main()