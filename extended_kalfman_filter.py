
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


def motion_jacobians(mu, odometry):
    x, y, theta = mu
    r1, d, r2 = odometry

    alpha = theta + r1

    G = np.array([
        [1, 0, -d * np.sin(alpha)],
        [0, 1, d * np.cos(alpha)],
        [0, 0, 1]
    ])

    V = np.array([
        [-d * np.sin(alpha), np.cos(alpha), 0],
        [d * np.cos(alpha), np.sin(alpha), 0],
        [1, 0, 1]
    ])

    return G, V


def predict(mu, P, odometry, M):
    G, V = motion_jacobians(mu, odometry)

    predicted_mu = motion_model(mu, odometry)

    predicted_P = G @ P @ G.T + V @ M @ V.T

    return predicted_mu, predicted_P


def bearing_model(mu, landmark):
    x, y, theta = mu
    lx, ly = landmark

    dx = lx - x
    dy = ly - y

    rho_squared = dx**2 + dy**2

    if rho_squared == 0:
        raise ValueError(
            "Bearing undefined at zero landmark distance"
        )

    return wrap(np.arctan2(dy, dx) - theta)


def bearing_jacobian(mu, landmark):
    x, y, theta = mu
    lx, ly = landmark

    dx = lx - x
    dy = ly - y

    rho_squared = dx**2 + dy**2

    if rho_squared == 0:
        raise ValueError(
            "Bearing undefined at zero landmark distance"
        )

    H = np.array([
        dy / rho_squared,
        -dx / rho_squared,
        -1
    ])

    return H


def correct(mu, P, measurements):
    H_rows = []
    residuals = []
    variances = []

    for landmark, bearing, variance in measurements:

        expected_bearing = bearing_model(mu, landmark)

        H_rows.append(
            bearing_jacobian(mu, landmark)
        )

        residual = wrap(bearing - expected_bearing)

        residuals.append(residual)
        variances.append(variance)

    # Keep the prediction if there are no measurements.
    if len(H_rows) == 0:
        return mu, P

    H = np.array(H_rows)
    e = np.array(residuals)
    R = np.diag(variances)

    # Innovation covariance
    S = H @ P @ H.T + R

    # Kalman gain without explicitly calculating the inverse
    K = np.linalg.solve(S.T, (P @ H.T).T).T

    # Corrected mean
    corrected_mu = mu + K @ e

    corrected_mu[2] = wrap(corrected_mu[2])

    # Joseph covariance update
    I = np.eye(3)

    A = I - K @ H

    corrected_P = A @ P @ A.T + K @ R @ K.T

    return corrected_mu, corrected_P


def validate_covariance(P):
    tolerance = 1e-8

    symmetric = np.allclose(
        P, P.T,
        atol=tolerance,
        rtol=0
    )

    eigenvalues = np.linalg.eigvalsh(P)

    positive_semidefinite = np.all(
        eigenvalues >= -tolerance
    )

    return symmetric and positive_semidefinite


def save_results(results):
    # Save means and full covariance matrices.
    with open("q3_ekf_results.json", "w") as file:
        json.dump(results, file, indent=2)

    # Also save estimates in CSV format.
    with open("q3_ekf_results.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "step", "timestamp_s",
            "x", "y", "theta",
            "P11", "P12", "P13",
            "P21", "P22", "P23",
            "P31", "P32", "P33"
        ])

        for result in results:
            mu = result["mean"]
            P = np.array(result["covariance"])

            writer.writerow([
                result["step"],
                result["timestamp_s"],
                mu[0],
                mu[1],
                mu[2],
                *P.flatten()
            ])

    print("\nResults saved:")
    print("q3_ekf_results.json")
    print("q3_ekf_results.csv")


def plot_trajectory(results, landmarks, landmark_ids):
    means = np.array([
        result["mean"] for result in results
    ])

    landmarks = np.array(landmarks)

    plt.figure(figsize=(9, 8))

    plt.plot(
        means[:, 0],
        means[:, 1],
        "bo-",
        markersize=4,
        label="EKF Estimated Path"
    )

    plt.scatter(
        means[0, 0],
        means[0, 1],
        color="green",
        s=100,
        label="Initial Estimate",
        zorder=5
    )

    plt.scatter(
        means[-1, 0],
        means[-1, 1],
        color="purple",
        s=100,
        label="Final Estimate",
        zorder=5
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
    plt.title("Extended Kalman Filter Estimated Trajectory")

    plt.legend()
    plt.grid()
    plt.gca().set_aspect("equal")

    plt.tight_layout()
    plt.savefig("q3_ekf_trajectory.png", dpi=300)


def plot_uncertainty(results):
    timestamps = np.array([
        result["timestamp_s"] for result in results
    ])

    covariances = np.array([
        result["covariance"] for result in results
    ])

    x_std = np.sqrt(np.maximum(covariances[:, 0, 0], 0))
    y_std = np.sqrt(np.maximum(covariances[:, 1, 1], 0))
    theta_std = np.sqrt(np.maximum(covariances[:, 2, 2], 0))

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))

    axes[0].plot(timestamps, x_std, "bo-")
    axes[0].set_ylabel("x std (m)")
    axes[0].set_title("Position X Uncertainty")
    axes[0].grid()

    axes[1].plot(timestamps, y_std, "ro-")
    axes[1].set_ylabel("y std (m)")
    axes[1].set_title("Position Y Uncertainty")
    axes[1].grid()

    axes[2].plot(timestamps, theta_std, "go-")
    axes[2].set_ylabel("Heading std (rad)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Heading Uncertainty")
    axes[2].grid()

    plt.tight_layout()
    plt.savefig("q3_ekf_uncertainty.png", dpi=300)


def main():
    data = load("localization_log")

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

    mu[2] = wrap(mu[2])

    results = []

    print("Initial mean:", mu)
    print("Initial covariance:\n", P)

    initial_valid = validate_covariance(P)

    print("Initial covariance valid:", initial_valid)

    if not initial_valid:
        raise ValueError("Invalid initial covariance")

    # Save initialization.
    results.append({
        "step": 0,
        "timestamp_s": data["initial_timestamp_s"],
        "mean": mu.tolist(),
        "covariance": P.tolist()
    })

    for record in records:
        step = record["step"]

        odometry = np.array(
            record["odometry"], dtype=float
        )

        bearings = record.get("bearings")

        if bearings is None:
            bearings = []

        # Prediction step
        predicted_mu, predicted_P = predict(
            mu, P, odometry, M
        )

        if not validate_covariance(predicted_P):
            raise ValueError(
                f"Invalid predicted covariance at step {step}"
            )

        # Collect all available landmark measurements.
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

        # Perform one joint correction per record.
        mu, P = correct(
            predicted_mu,
            predicted_P,
            measurements
        )

        valid = validate_covariance(P)

        if not valid:
            raise ValueError(
                f"Invalid corrected covariance at step {step}"
            )

        # Save estimate after correction.
        results.append({
            "step": step,
            "timestamp_s": record["timestamp_s"],
            "mean": mu.tolist(),
            "covariance": P.tolist()
        })

        print("\nStep:", step)
        print("Timestamp:", record["timestamp_s"])
        print("Predicted mean:", predicted_mu)
        print("Corrected mean:", mu)
        print("Measurements used:", len(measurements))
        print("Covariance valid:", valid)
        print("Covariance eigenvalues:", np.linalg.eigvalsh(P))

    all_valid = all(
        validate_covariance(
            np.array(result["covariance"])
        )
        for result in results
    )

    print("\nEKF Summary")
    print("Records processed:", len(records))
    print("Estimates saved:", len(results))
    print("All covariances valid:", all_valid)
    print("Final mean:", mu)
    print("Final covariance:\n", P)

    save_results(results)

    plot_trajectory(results, landmarks, landmark_ids)

    plot_uncertainty(results)

    plt.show()


if __name__ == "__main__":
    main()
