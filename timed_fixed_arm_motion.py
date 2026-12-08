
from arm_scene import ArmScene
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import json
import csv

DS = 0.05

NORMAL_SPEED = 0.70
SLOW_SPEED = 0.25

SLOW_START = 1.15
SLOW_END = 1.45

ACCELERATION = 0.50
BRAKING_VALUES = [0.75, 0.40]

DATA = Path(__file__).resolve().parent / "data"


def find_pairs(data):
    pairs = []

    if isinstance(data, dict):
        for value in data.values():
            pairs.extend(find_pairs(value))

    elif isinstance(data, list):
        if len(data) == 2 and all(
            isinstance(x, (int, float)) for x in data
        ):
            pairs.append(np.array(data, dtype=float))
        else:
            for value in data:
                pairs.extend(find_pairs(value))

    return pairs


def load_path():
    with open(DATA / "speed_limits.json", "r") as file:
        data = json.load(file)

    pairs = find_pairs(data)

    qA = None
    qB = None

    # Identify the supplied endpoint configurations.
    for point in pairs:
        if np.allclose(point, [-1.1, 0.0]):
            qA = point

        if np.allclose(point, [-1.8, 2.4]):
            qB = point

    if qA is None or qB is None:
        raise ValueError(
            "Could not find the supplied path endpoints "
            "in speed_limits.json"
        )

    return qA, qB


def create_knots(qA, qB):
    length = np.linalg.norm(qB - qA)

    n = int(round(length / DS))

    s = np.linspace(0, length, n + 1)

    return s, length


def create_speed_caps(s):
    interval_caps = np.full(len(s) - 1, NORMAL_SPEED)

    for i in range(len(interval_caps)):
        midpoint = (s[i] + s[i + 1]) / 2

        if SLOW_START <= midpoint <= SLOW_END:
            interval_caps[i] = SLOW_SPEED

    knot_caps = np.zeros(len(s))

    # Each interior knot receives the lower cap
    # of its two adjacent intervals.
    for i in range(1, len(s) - 1):
        knot_caps[i] = min(
            interval_caps[i - 1],
            interval_caps[i]
        )

    knot_caps[0] = 0
    knot_caps[-1] = 0

    return knot_caps, interval_caps


def forward_pass(s, caps):
    w = np.zeros(len(s))

    for i in range(len(s) - 1):
        delta_s = s[i + 1] - s[i]

        w[i + 1] = min(
            caps[i + 1] ** 2,
            w[i] + 2 * ACCELERATION * delta_s
        )

    return w


def backward_pass(s, forward_w, braking):
    w = forward_w.copy()

    for i in range(len(s) - 2, -1, -1):
        delta_s = s[i + 1] - s[i]

        w[i] = min(
            w[i],
            w[i + 1] + 2 * braking * delta_s
        )

    return w


def calculate_motion(s, w, qA, qB, length):
    v = np.sqrt(w)

    t = np.zeros(len(s))
    a = np.zeros(len(s) - 1)

    for i in range(len(s) - 1):
        delta_s = s[i + 1] - s[i]

        a[i] = (w[i + 1] - w[i]) / (2 * delta_s)

        speed_sum = v[i] + v[i + 1]

        if delta_s > 0 and speed_sum == 0:
            raise ValueError(
                "Cannot traverse interval with "
                "both endpoint speeds equal to zero."
            )

        delta_t = 2 * delta_s / speed_sum

        t[i + 1] = t[i] + delta_t

    q = qA + (s[:, None] / length) * (qB - qA)

    return t, v, q, a


def validate_motion(
    s, t, v, q, a, caps, interval_caps, braking, qA, qB
):
    tolerance = 1e-8

    checks = {
        "Start pose correct":
            np.allclose(q[0], qA),

        "End pose correct":
            np.allclose(q[-1], qB),

        "Start at rest":
            np.isclose(v[0], 0),

        "End at rest":
            np.isclose(v[-1], 0),

        "Positive interval times":
            np.all(np.diff(t) > 0),

        "Knot speed caps respected":
            np.all(v <= caps + tolerance),

        "Interval speed caps respected":
            np.all(
                np.maximum(v[:-1], v[1:])
                <= interval_caps + tolerance
            ),

        "Acceleration upper bound respected":
            np.all(a <= ACCELERATION + tolerance),

        "Braking lower bound respected":
            np.all(a >= -braking - tolerance),

        "Distance knots increasing":
            np.all(np.diff(s) > 0)
    }

    print("\nValidation")

    for name, result in checks.items():
        print(name + ":", bool(result))

    return all(checks.values())


def first_braking_interval(s, a):
    for i in range(len(a)):
        if a[i] < -1e-8 and s[i] < SLOW_START - 1e-8:
            return s[i]

    return None


def save_csv(s, t, v, q, a, braking):
    filename = f"q2_braking_{braking:.2f}.csv"

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["s", "t", "v", "q1", "q2", "a"])

        for i in range(len(s)):
            acceleration = a[i] if i < len(a) else ""

            writer.writerow([
                s[i],
                t[i],
                v[i],
                q[i, 0],
                q[i, 1],
                acceleration
            ])

    print("CSV saved:", filename)


def plot_speed(s, caps, forward_w, results):
    plt.figure(figsize=(10, 6))

    plt.axvspan(
        SLOW_START, SLOW_END,
        color="gray", alpha=0.2,
        label="Slow Zone"
    )

    plt.plot(
        s, caps,
        "k--", linewidth=2,
        label="Knot Speed Caps"
    )

    plt.plot(
        s, np.sqrt(forward_w),
        color="orange", linestyle=":",
        linewidth=3, label="Forward Only"
    )

    colors = ["blue", "red"]

    for i, braking in enumerate(BRAKING_VALUES):
        plt.plot(
            s, results[braking]["v"],
            color=colors[i], linewidth=2,
            label=f"Forward + Backward (b={braking})"
        )

    plt.xlabel("Distance s (rad)")
    plt.ylabel("Speed v (rad/s)")
    plt.title("Joint-Space Speed vs Distance")

    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig("q2_speed_profiles.png", dpi=300)


def interpolated_motion(result, qA, qB, length):
    # Constant acceleration interpolation between knots.

    times = []
    positions = []

    for i in range(len(result["a"])):
        duration = result["t"][i + 1] - result["t"][i]

        local_t = np.linspace(0, duration, 20)

        local_s = (
            result["s"][i]
            + result["v"][i] * local_t
            + 0.5 * result["a"][i] * local_t ** 2
        )

        local_q = (
            qA
            + (local_s[:, None] / length) * (qB - qA)
        )

        times.extend(result["t"][i] + local_t)
        positions.extend(local_q)

    return np.array(times), np.array(positions)


def plot_joint_angles(results, qA, qB, length):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    colors = ["blue", "red"]

    for i, braking in enumerate(BRAKING_VALUES):
        result = results[braking]

        t, q = interpolated_motion(result, qA, qB, length)

        axes[0].plot(
            t, q[:, 0],
            color=colors[i],
            label=f"b = {braking}"
        )

        axes[1].plot(
            t, q[:, 1],
            color=colors[i],
            label=f"b = {braking}"
        )

    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("q1 (rad)")
    axes[0].set_title("Joint 1 vs Time")
    axes[0].legend()
    axes[0].grid()

    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("q2 (rad)")
    axes[1].set_title("Joint 2 vs Time")
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()
    plt.savefig("q2_joint_angles.png", dpi=300)


def main():
    scene = ArmScene("A")

    qA, qB = load_path()

    print("Starting configuration:", qA)
    print("Ending configuration:", qB)

    segment_free = scene.edge_free(qA, qB)

    print("Supplied segment collision-free:", segment_free)

    if not segment_free:
        print("Cannot time a colliding path.")
        return

    s, length = create_knots(qA, qB)

    print("Path length:", length)
    print("Number of knots:", len(s))

    caps, interval_caps = create_speed_caps(s)

    forward_w = forward_pass(s, caps)

    forward_acceleration = (
        np.diff(forward_w) / (2 * np.diff(s))
    )

    print(
        "Forward-only minimum acceleration:",
        np.min(forward_acceleration)
    )

    print("\nPrediction:")
    print("Weaker braking will require braking to start earlier.")
    print("It will also increase the total travel time.")

    results = {}

    for braking in BRAKING_VALUES:
        print("\nBraking magnitude:", braking)

        w = backward_pass(s, forward_w, braking)

        t, v, q, a = calculate_motion(
            s, w, qA, qB, length
        )

        brake_start = first_braking_interval(s, a)

        print("First braking distance:", brake_start)
        print("Total travel time:", t[-1])

        print("Minimum acceleration:", np.min(a))
        print("Maximum acceleration:", np.max(a))

        valid = validate_motion(
            s, t, v, q, a, caps,
            interval_caps, braking, qA, qB
        )

        print("All checks passed:", valid)

        save_csv(s, t, v, q, a, braking)

        results[braking] = {
            "s": s,
            "t": t,
            "v": v,
            "q": q,
            "a": a
        }

    plot_speed(s, caps, forward_w, results)

    plot_joint_angles(results, qA, qB, length)

    plt.show()


if __name__ == "__main__":
    main()
