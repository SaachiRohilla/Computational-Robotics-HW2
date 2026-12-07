from arm_scene import ArmScene, START, GOAL, EDGE_RESOLUTION
from matplotlib.patches import Rectangle
import numpy as np
import matplotlib.pyplot as plt


STEP_SIZE = 0.20
MAX_SAMPLES = 500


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

    if np.array_equal(q_near, q_target):
        return "reached", nearest_idx

    q_new = steer(q_near, q_target)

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
        status, idx = extend(tree, q_target, scene)

        if status != "advanced":
            return status, idx


def recover_path(tree, idx):
    path = []

    while idx != -1:
        path.append(tree["nodes"][idx])
        idx = tree["parents"][idx]

    path.reverse()

    return path


def path_length(path):
    length = 0

    for i in range(len(path) - 1):
        length += distance(path[i], path[i + 1])

    return length


def rrt_connect(scene, randomGenerator):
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

        x = randomGenerator.uniform(
            scene.bounds[0][0], scene.bounds[0][1]
        )

        y = randomGenerator.uniform(
            scene.bounds[1][0], scene.bounds[1][1]
        )

        q_rand = np.array([x, y])

        status, new_idx = extend(
            active_tree, q_rand, scene
        )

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
        color="green", s=100, label="Start", zorder=5
    )

    plt.scatter(
        GOAL[0], GOAL[1],
        color="purple", s=100, label="Goal", zorder=5
    )

    plt.xlim(scene.bounds[0])
    plt.ylim(scene.bounds[1])

    plt.xlabel("q1 (radians)")
    plt.ylabel("q2 (radians)")
    plt.title("Scene A: Original vs. Shortened Path")

    plt.legend()
    plt.grid()
    plt.gca().set_aspect("equal")

    plt.savefig("q1_shortcut_comparison.png", dpi=300)
    plt.show()

def plot_rejected_edge(scene):
    start = np.array(START)
    goal = np.array(GOAL)

    print("\nRejected Edge Experiment")
    print("Start free:", scene.config_free(start))
    print("Goal free:", scene.config_free(goal))
    print("Direct edge valid:", scene.edge_free(start, goal))

    n = int(np.ceil(distance(start, goal) / EDGE_RESOLUTION))

    collision = None

    for q in np.linspace(start, goal, n + 1):
        if not scene.config_free(q):
            collision = q
            break

    if collision is None:
        print("No intermediate collision found.")
        return

    print("Colliding configuration:", collision)

    points = scene.arm_points(collision)

    plt.figure(figsize=(8, 8))

    ax = plt.gca()

    # Plot obstacles
    for box_id in scene.boxes:
        center = scene.data.geom_xpos[box_id]
        size = scene.model.geom_size[box_id]

        box = Rectangle(
            (center[0] - size[0], center[1] - size[1]),
            2 * size[0],
            2 * size[1],
            color="red",
            alpha=0.4
        )

        ax.add_patch(box)

    # Plot robot arm
    plt.plot(
        points[:, 0],
        points[:, 1],
        "bo-",
        linewidth=4,
        markersize=8,
        label="Robot Arm"
    )

    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.title("Intermediate Collision Along Direct Edge")

    plt.legend()
    plt.grid()
    plt.axis("equal")

    plt.savefig("q1_rejected_edge.png", dpi=300)
    plt.show()


def main():

    # Compare Scene A and Scene B
    for scene_name in ["A", "B"]:

        for seed in [0, 1, 2]:

            scene = ArmScene(scene_name)
            randomGenerator = np.random.default_rng(seed)

            path, samples = rrt_connect(scene, randomGenerator)

            print("\nScene:", scene_name)
            print("Seed:", seed)
            print("Success:", path is not None)
            print("Outer samples:", samples)
            print("Edge checks:", scene.edge_checks)

            if path is not None:
                print("Number of nodes:", len(path))
                print("Raw path length:", path_length(path))
            else:
                print("Raw path length: N/A")

    # Shortcut experiment
    scene = ArmScene("A")
    randomGenerator = np.random.default_rng(0)

    path, samples = rrt_connect(scene, randomGenerator)

    if path is not None:

        shortened = shortcut_path(path, scene)

        print("\nShortcut Results")
        print("Original nodes:", len(path))
        print("Shortened nodes:", len(shortened))
        print("Original length:", path_length(path))
        print("Shortened length:", path_length(shortened))
        print("Original valid:", validate_path(path, scene))
        print("Shortened valid:", validate_path(shortened, scene))

        plot_paths(path, shortened, scene)

    else:
        print("No path found for shortcut experiment.")

    scene = ArmScene("A")

    print("\nRejected Edge Experiment")
    print("Start free:", scene.edge_free(START, START))
    print("Goal free:", scene.edge_free(GOAL, GOAL))
    print("Direct edge valid:", scene.edge_free(START, GOAL))
    scene = ArmScene("A")
    plot_rejected_edge(scene)


if __name__ == "__main__":
    main()