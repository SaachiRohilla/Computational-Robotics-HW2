import numpy as np
import matplotlib.pyplot as plt
import json
import csv

from starter import load, wrap


NUM_PARTICLES = 300


def motion_model(q, odometry):
    x, y, theta = q
    r1, d, r2 = odometry

    alpha = theta + r1

    return np.array([
        x + d * np.cos(alpha),
        y + d * np.sin(alpha),
        wrap(theta + r1 + r2)
    ])


def bearing_model(q, landmark):
    x, y, theta = q
    lx, ly = landmark

    dx = lx - x
    dy = ly - y

    rho_squared = dx**2 + dy**2

    if rho_squared == 0:
        raise ValueError(
            "Bearing undefined at zero landmark distance"
        )

    return wrap(np.arctan2(dy, dx) - theta)


def initialize_particles(mu, P, rng):
    particles = rng.multivariate_normal(
        mu, P, NUM_PARTICLES
    )

    for i in range(NUM_PARTICLES):
        particles[i, 2] = wrap(particles[i, 2])

    weights = np.ones(NUM_PARTICLES) / NUM_PARTICLES

    return particles, weights


def propagate_particles(particles, odometry, M, rng):
    new_particles = np.zeros_like(particles)

    for i in range(len(particles)):

        noisy_odometry = rng.multivariate_normal(
            odometry, M
        )

        new_particles[i] = motion_model(
            particles[i], noisy_odometry
        )

    return new_particles


def calculate_weights(particles, measurements):
    log_weights = np.zeros(len(particles))

    for i in range(len(particles)):

        for landmark, bearing, variance in measurements:

            if variance <= 0 or not np.isfinite(variance):
                raise ValueError("Invalid bearing variance")

            expected_bearing = bearing_model(
                particles[i], landmark
            )

            residual = wrap(bearing - expected_bearing)

            log_likelihood = (
                -0.5 * np.log(2 * np.pi * variance)
                - residual**2 / (2 * variance)
            )

            log_weights[i] += log_likelihood

    # Stable normalization
    max_log_weight = np.max(log_weights)

    if not np.isfinite(max_log_weight):
        raise ValueError("Invalid log weights")

    weights = np.exp(log_weights - max_log_weight)

    total = np.sum(weights)

    if total <= 0 or not np.isfinite(total):
        raise ValueError("Weight normalization failed")

    weights = weights / total

    return weights


def calculate_ess(weights):
    return 1 / np.sum(weights**2)


def estimate_pose(particles, weights):
    x = np.sum(weights * particles[:, 0])

    y = np.sum(weights * particles[:, 1])

    sin_mean = np.sum(
        weights * np.sin(particles[:, 2])
    )

    cos_mean = np.sum(
        weights * np.cos(particles[:, 2])
    )

    # Check whether the circular mean is defined.
    if np.hypot(sin_mean, cos_mean) < 1e-12:

        print("Warning: Undefined circular mean")

        # Use the heading of the highest-weight particle.
        theta = particles[np.argmax(weights), 2]

    else:
        theta = np.arctan2(sin_mean, cos_mean)

    return np.array([
        x,
        y,
        wrap(theta)
    ])


def systematic_resampling(particles, weights, rng):
    N = len(particles)

    u0 = rng.uniform(0, 1 / N)

    positions = u0 + np.arange(N) / N

    cumulative_weights = np.cumsum(weights)

    # Prevent floating-point rounding errors.
    cumulative_weights[-1] = 1.0

    indices = np.searchsorted(
        cumulative_weights,
        positions,
        side="left"
    )

    new_particles = particles[indices].copy()

    new_weights = np.ones(N) / N

    return new_particles, new_weights


def validate_weights(weights):
    finite = np.all(np.isfinite(weights))

    nonnegative = np.all(weights >= 0)

    normalized = np.isclose(np.sum(weights), 1.0)

    return finite and nonnegative and normalized


def particle_filter(data, seed):
    rng = np.random.default_rng(seed)

    landmark_ids = data["landmark_ids"]

    landmarks = np.array(
        data["landmarks"], dtype=float
    )

    bearing_variances = np.array(
        data["bearing_variances"], dtype=float
    )

    mu = np.array(
        data["initial_mean"], dtype=float
    )

    P = np.array(
        data["initial_covariance"], dtype=float
    )

    M = np.array(
        data["odometry_covariance"], dtype=float
    )

    records = data["records"]

    particles, weights = initialize_particles(
        mu, P, rng
    )

    results = []

    initial_estimate = estimate_pose(
        particles, weights
    )

    initial_ess = calculate_ess(weights)

    # Save initialization.
    results.append({
        "step": 0,
        "timestamp_s": data["initial_timestamp_s"],
        "mean": initial_estimate.tolist(),
        "ess": float(initial_ess)
    })

    print("\nSeed:", seed)
    print("Initial estimate:", initial_estimate)
    print("Initial ESS:", initial_ess)

    for record in records:

        step = record["step"]

        odometry = np.array(
            record["odometry"], dtype=float
        )

        bearings = record.get("bearings")

        if bearings is None:
            bearings = []

        # Prediction step
        particles = propagate_particles(
            particles, odometry, M, rng
        )

        measurements = []

        if len(bearings) not in (0, len(landmark_ids)):
            raise ValueError(
                f"Unexpected bearing count at step {step}"
            )

        for i, bearing in enumerate(bearings):

            if bearing is None:
                continue

            if not np.isfinite(bearing):
                continue

            measurements.append((
                landmarks[i],
                bearing,
                bearing_variances[i]
            ))

        # Measurement update
        weights = calculate_weights(
            particles, measurements
        )

        valid = validate_weights(weights)

        if not valid:
            raise ValueError(
                f"Invalid weights at step {step}"
            )

        # Calculate ESS before resampling.
        ess = calculate_ess(weights)

        # Estimate pose before resampling.
        estimate = estimate_pose(
            particles, weights
        )

        if not np.all(np.isfinite(estimate)):
            raise ValueError(
                f"Invalid pose at step {step}"
            )

        # Save results.
        results.append({
            "step": step,
            "timestamp_s": record["timestamp_s"],
            "mean": estimate.tolist(),
            "ess": float(ess)
        })

        print("\nSeed:", seed)
        print("Step:", step)
        print("Timestamp:", record["timestamp_s"])
        print("Estimated mean:", estimate)
        print("Measurements used:", len(measurements))
        print("Weight sum:", np.sum(weights))
        print("Weights valid:", valid)
        print("ESS:", ess)

        # Systematic resampling
        particles, weights = systematic_resampling(
            particles, weights, rng
        )

    print("\nParticle Filter Summary")
    print("Seed:", seed)
    print("Records processed:", len(records))
    print("Estimates saved:", len(results))
    print("Final estimate:", results[-1]["mean"])

    return results


def save_results(results, seed):

    json_filename = f"q4_pf_seed_{seed}.json"

    csv_filename = f"q4_pf_seed_{seed}.csv"

    with open(json_filename, "w") as file:
        json.dump(results, file, indent=2)

    with open(csv_filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "step",
            "timestamp_s",
            "x",
            "y",
            "theta",
            "ess"
        ])

        for result in results:

            mu = result["mean"]

            writer.writerow([
                result["step"],
                result["timestamp_s"],
                mu[0],
                mu[1],
                mu[2],
                result["ess"]
            ])

    print("\nResults saved:")
    print(json_filename)
    print(csv_filename)


def plot_trajectories(all_results, landmarks, landmark_ids):

    landmarks = np.array(landmarks)

    plt.figure(figsize=(9, 8))

    colors = ["blue", "green", "purple"]

    for seed in [0, 1, 2]:

        results = all_results[seed]

        means = np.array([
            result["mean"] for result in results
        ])

        plt.plot(
            means[:, 0],
            means[:, 1],
            "o-",
            color=colors[seed],
            markersize=4,
            label=f"Particle Filter Seed {seed}"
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
    plt.title("Particle Filter Estimated Trajectories")

    plt.legend()
    plt.grid()
    plt.gca().set_aspect("equal")

    plt.tight_layout()

    plt.savefig(
        "q4_pf_trajectories.png", dpi=300
    )


def plot_ess(all_results):

    plt.figure(figsize=(10, 6))

    colors = ["blue", "green", "purple"]

    for seed in [0, 1, 2]:

        results = all_results[seed]

        timestamps = np.array([
            result["timestamp_s"]
            for result in results
        ])

        ess_values = np.array([
            result["ess"]
            for result in results
        ])

        plt.plot(
            timestamps,
            ess_values,
            "o-",
            color=colors[seed],
            markersize=4,
            label=f"Seed {seed}"
        )

    plt.axhline(
        NUM_PARTICLES,
        color="gray",
        linestyle="--",
        label="Maximum ESS"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Effective Sample Size")
    plt.title("Particle Filter ESS Before Resampling")

    plt.ylim(0, NUM_PARTICLES + 15)

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        "q4_pf_ess.png", dpi=300
    )


def main():

    data = load("localization_log")

    landmarks = np.array(
        data["landmarks"], dtype=float
    )

    landmark_ids = data["landmark_ids"]

    all_results = {}

    for seed in [0, 1, 2]:

        results = particle_filter(data, seed)

        all_results[seed] = results

        save_results(results, seed)

    plot_trajectories(
        all_results,
        landmarks,
        landmark_ids
    )

    plot_ess(all_results)

    plt.show()


if __name__ == "__main__":
    main()