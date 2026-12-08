
from arm_scene import ArmScene, START, GOAL, EDGE_RESOLUTION

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

STEP_SIZE = 0.20
MAX_SAMPLES = 500


def sample(scene, randomGenerator):
    x = randomGenerator.uniform(scene.bounds[0][0], scene.bounds[0][1])
    y = randomGenerator.uniform(scene.bounds[1][0], scene.bounds[1][1])

    return np.array([x, y])


def distance(point1, point2):
    return np.linalg.norm(point1 - point2)


def closest_node(tree, point):
    distances = []

    for node in tree["nodes"]:
        distances.append(distance(node, point))

    return np.argmin(distances)


def steer(node, rand):
    direction = rand - node
    dist = np.linalg.norm(direction)

    if dist <= STEP_SIZE:
        return rand

    new = node + (direction / dist) * STEP_SIZE

    return new


def extend(tree, q_target, scene):
    nearest_idx = closest_node(tree, q_target)
    q_near = tree["nodes"][nearest_idx]

    q_new = steer(q_near, q_target)

    if np.array_equal(q_near, q_target):
        return "reached", nearest_idx

    if not scene.edge_free(q_near, q_new):
        return "trapped", None

    tree["nodes"].append(q_new)
    tree["parents"].append(nearest_idx)

    new_idx = len(tree["nodes"]) - 1

    if np.array_equal(q_new, q_target):
        return "reached", new_idx

    return "advanced", new_idx


def connect(tree, q_target, scene):
    while True:
        status, new_idx = extend(tree, q_target, scene)

        if status != "advanced":
            return status, new_idx


def recover_path(tree, idx):
    path = []

    while idx != -1:
        path.append(tree["nodes"][idx])
        idx = tree["parents"][idx]

    path.reverse()

    return path


def rrt_connect(scene, rng):
    startTree = {
        "nodes": [np.array(START)],
        "parents": [-1]
    }

    goalTree = {
        "nodes": [np.array(GOAL)],
        "parents": [-1]
    }

    active_tree = startTree
    other_tree = goalTree

    for i in range(MAX_SAMPLES):
        q_rand = sample(scene, rng)

        status, new_idx = extend(active_tree, q_rand, scene)

        if status != "trapped":
            q_new = active_tree["nodes"][new_idx]

            connect_status, connect_idx = connect(
                other_tree, q_new, scene
            )

            if connect_status == "reached":
                path1 = recover_path(active_tree, new_idx)
                path2 = recover_path(other_tree, connect_idx)

                if active_tree is startTree:
                    path = path1 + path2[::-1][1:]
                else:
                    path = path2 + path1[::-1][1:]

                return path, i + 1

        active_tree, other_tree = other_tree, active_tree

    return None, MAX_SAMPLES


def path_length(path):
    length = 0

    for i in range(len(path) - 1):
        length += distance(path[i], path[i + 1])

    return length


def shortcut_path(path, scene):
    shortened = path.copy()

    i = 0

    while i < len(shortened) - 2:
        j = len(shortened) - 1

        while j > i + 1:
            if scene.edge_free(shortened[i], shortened[j]):
                shortened = shortened[:i + 1] + shortened[j:]
                break

            j -= 1

        i += 1

    return shortened


def validate_path(path, scene):
    if path is None or len(path) == 0:
        return False

    if not np.array_equal(path[0], START):
        return False

    if not np.array_equal(path[-1], GOAL):
        return False

    if not all(scene.config_free(q) for q in path):
        return False

    for i in range(len(path) - 1):
        if not scene.edge_free(path[i], path[i + 1]):
            return False

    return True


def plot_paths(path, shortened, scene):
    original = np.array(path)
    short = np.array(shortened)

    plt.figure(figsize=(8, 8))

    plt.plot(
        original[:, 0], original[:, 1],
        "bo-", label="Original Path", markersize=4
    )

    plt.plot(
        short[:, 0], short[:, 1],
        "ro-", label="Shortened Path", markersize=6
    )

    plt.scatter(
        START[0], START[1],
        color="green", s=100,
        label="Start", zorder=5
    )

    plt.scatter(
        GOAL[0], GOAL[1],
        color="purple", s=100,
        label="Goal", zorder=5
    )

    plt.xlim(scene.bounds[0])
    plt.ylim(scene.bounds[1])

    plt.xlabel("q1 (radians)")
    plt.ylabel("q2 (radians)")
    plt.title("Scene A: Original vs Shortened Path")

    plt.legend()
    plt.grid()
    plt.gca().set_aspect("equal")

    plt.tight_layout()
    plt.savefig("q1_shortcut_comparison.png", dpi=300)


def find_collision(scene, q_start, q_goal):
    q_start = np.array(q_start)
    q_goal = np.array(q_goal)

    length = distance(q_start, q_goal)

    n = max(1, int(np.ceil(length / EDGE_RESOLUTION)))

    configurations = np.linspace(q_start, q_goal, n + 1)

    for q in configurations[1:-1]:
        if not scene.config_free(q):
            return q

    return None


def plot_obstacles(ax, scene):
    # Draw the projection of each obstacle box.

    faces = [
        [0, 1, 3, 2],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 3, 7, 5]
    ]

    for box_id in scene.boxes:
        position = scene.data.geom_xpos[box_id]
        size = scene.model.geom_size[box_id]
        rotation = scene.data.geom_xmat[box_id].reshape(3, 3)

        corners = np.array([
            [x, y, z]
            for x in [-size[0], size[0]]
            for y in [-size[1], size[1]]
            for z in [-size[2], size[2]]
        ])

        corners = corners @ rotation.T + position

        for face in faces:
            polygon = Polygon(
                corners[face, :2],
                closed=True,
                facecolor="gray",
                edgecolor="black"
            )

            ax.add_patch(polygon)


def plot_collision(scene):
    start = np.array(START)
    goal = np.array(GOAL)

    print("\nRejected Edge Results")
    print("Start free:", scene.config_free(start))
    print("Goal free:", scene.config_free(goal))
    print("Direct edge free:", scene.edge_free(start, goal))

    collision = find_collision(scene, start, goal)

    if collision is None:
        print("No intermediate collision found.")
        return

    print("Colliding configuration:", collision)
    print("Configuration free:", scene.config_free(collision))

    start_points = scene.arm_points(start)
    goal_points = scene.arm_points(goal)
    collision_points = scene.arm_points(collision)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Rejected edge in configuration space
    axes[0].plot(
        [start[0], goal[0]],
        [start[1], goal[1]],
        "r--", label="Rejected Edge"
    )

    axes[0].scatter(
        start[0], start[1],
        color="green", label="Start"
    )

    axes[0].scatter(
        goal[0], goal[1],
        color="blue", label="Goal"
    )

    axes[0].scatter(
        collision[0], collision[1],
        color="red", marker="x", s=100,
        label="Collision"
    )

    axes[0].set_xlim(scene.bounds[0])
    axes[0].set_ylim(scene.bounds[1])
    axes[0].set_xlabel("q1 (radians)")
    axes[0].set_ylabel("q2 (radians)")
    axes[0].set_title("Rejected Edge in Configuration Space")
    axes[0].set_aspect("equal")
    axes[0].legend()
    axes[0].grid()

    # Arm configurations in physical workspace
    plot_obstacles(axes[1], scene)

    axes[1].plot(
        start_points[:, 0], start_points[:, 1],
        "go-", label="Start Pose", linewidth=3
    )

    axes[1].plot(
        goal_points[:, 0], goal_points[:, 1],
        "bo-", label="Goal Pose", linewidth=3
    )

    axes[1].plot(
        collision_points[:, 0], collision_points[:, 1],
        "ro-", label="Colliding Pose", linewidth=3
    )

    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("y (m)")
    axes[1].set_title("Intermediate Arm Collision")
    axes[1].set_aspect("equal")
    axes[1].autoscale()
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()
    plt.savefig("q1_rejected_edge.png", dpi=300)


def main():
    selected_path = None

    # Run all six experiments.
    for scene_name in ["A", "B"]:
        for seed in [0, 1, 2]:

            scene = ArmScene(scene_name)
            randomGenerator = np.random.default_rng(seed)

            path, samples = rrt_connect(scene, randomGenerator)

            search_checks = scene.edge_checks

            print("\nScene:", scene_name)
            print("Seed:", seed)
            print("Success:", path is not None)
            print("Outer samples:", samples)
            print("Edge checks:", search_checks)

            if path is not None:
                print("Number of nodes:", len(path))
                print("Raw path length:", path_length(path))
            else:
                print("Raw path length: N/A")

            if scene_name == "A" and seed == 0:
                selected_path = path

    # Shortcut the successful Scene A, seed 0 path.
    scene = ArmScene("A")

    if selected_path is not None:
        shortened = shortcut_path(selected_path, scene)

        print("\nShortcut Results")
        print("Original nodes:", len(selected_path))
        print("Shortened nodes:", len(shortened))

        print("Original length:", path_length(selected_path))
        print("Shortened length:", path_length(shortened))

        print("Original valid:", validate_path(selected_path, scene))
        print("Shortened valid:", validate_path(shortened, scene))

        plot_paths(selected_path, shortened, scene)

    # Demonstrate a rejected edge.
    plot_collision(scene)

    plt.show()


if __name__ == "__main__":
    main()
