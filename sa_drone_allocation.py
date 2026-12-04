"""
Optimal Resource Allocation Using Simulated Annealing
------------------------------------------------------
Assigns M zones/tasks to N drones to minimize total travel (Euclidean) distance.

Pipeline:
  1. Random problem instance (drones + zones)
  2. Cost function (+ optional battery-cap penalty)
  3. Simulated Annealing solver
  4. Greedy nearest-assignment baseline
  5. Plots: SA convergence, SA vs Greedy bar, final route scatter
"""

import random
import math
import copy
import matplotlib.pyplot as plt

random.seed(42)  # reproducible run for the demo

# ----------------------------------------------------------------------
# 1. PROBLEM SETUP
# ----------------------------------------------------------------------
N_DRONES = 4      # 3-4
M_ZONES = 8        # 6-8
GRID_SIZE = 100

# Optional battery cap. Set to None to disable the penalty term.
BATTERY_CAP = 80.0
PENALTY_WEIGHT = 50.0  # heavy penalty per unit of overshoot

drones = [(random.uniform(0, GRID_SIZE), random.uniform(0, GRID_SIZE)) for _ in range(N_DRONES)]
zones = [(random.uniform(0, GRID_SIZE), random.uniform(0, GRID_SIZE)) for _ in range(M_ZONES)]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ----------------------------------------------------------------------
# 2. COST FUNCTION
# ----------------------------------------------------------------------
def assignment_cost(assignment, return_breakdown=False):
    """
    assignment: list of length M_ZONES, assignment[z] = drone index serving zone z
    Cost = sum of distances from each drone to each of its assigned zones,
           plus a penalty if any drone's total assigned distance exceeds BATTERY_CAP.
    """
    per_drone_dist = [0.0] * N_DRONES
    for z_idx, d_idx in enumerate(assignment):
        per_drone_dist[d_idx] += dist(drones[d_idx], zones[z_idx])

    total = sum(per_drone_dist)
    penalty = 0.0
    if BATTERY_CAP is not None:
        for d in per_drone_dist:
            if d > BATTERY_CAP:
                penalty += PENALTY_WEIGHT * (d - BATTERY_CAP)

    if return_breakdown:
        return total + penalty, per_drone_dist, penalty
    return total + penalty


def random_assignment():
    return [random.randint(0, N_DRONES - 1) for _ in range(M_ZONES)]


# ----------------------------------------------------------------------
# 3. SIMULATED ANNEALING SOLVER
# ----------------------------------------------------------------------
def neighbor(assignment):
    """Return a new assignment: either swap two zones' drones, or reassign one zone."""
    new_assign = assignment.copy()
    if random.random() < 0.5 and M_ZONES >= 2:
        # swap the drone-assignments of two random zones
        i, j = random.sample(range(M_ZONES), 2)
        new_assign[i], new_assign[j] = new_assign[j], new_assign[i]
    else:
        # reassign one random zone to a different random drone
        z = random.randrange(M_ZONES)
        new_drone = random.randrange(N_DRONES)
        new_assign[z] = new_drone
    return new_assign


def simulated_annealing(T0=100.0, cooling_rate=0.95, iterations=1500):
    current = random_assignment()
    current_cost = assignment_cost(current)

    best = current.copy()
    best_cost = current_cost

    T = T0
    cost_history = [current_cost]

    for _ in range(iterations):
        candidate = neighbor(current)
        candidate_cost = assignment_cost(candidate)
        delta = candidate_cost - current_cost

        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-9)):
            current, current_cost = candidate, candidate_cost
            if current_cost < best_cost:
                best, best_cost = current.copy(), current_cost

        cost_history.append(current_cost)
        T *= cooling_rate
        if T < 1e-3:
            break

    return best, best_cost, cost_history


# ----------------------------------------------------------------------
# 4. BASELINE: GREEDY NEAREST-ASSIGNMENT
# ----------------------------------------------------------------------
def greedy_assignment():
    """Each zone independently picks its nearest drone (no load balancing)."""
    assignment = []
    for z in zones:
        nearest_drone = min(range(N_DRONES), key=lambda d: dist(drones[d], z))
        assignment.append(nearest_drone)
    return assignment


# ----------------------------------------------------------------------
# RUN EVERYTHING
# ----------------------------------------------------------------------
def main():
    sa_assignment, sa_cost, cost_history = simulated_annealing(
        T0=100.0, cooling_rate=0.995, iterations=1500
    )
    greedy_assign = greedy_assignment()
    greedy_cost = assignment_cost(greedy_assign)

    print("=" * 60)
    print(f"Problem: {N_DRONES} drones, {M_ZONES} zones, battery cap = {BATTERY_CAP}")
    print("=" * 60)

    print("\n--- Simulated Annealing Result ---")
    for d in range(N_DRONES):
        assigned_zones = [z for z, dr in enumerate(sa_assignment) if dr == d]
        print(f"  Drone {d} -> zones {assigned_zones}")
    print(f"  Final SA cost: {sa_cost:.2f}")

    print("\n--- Greedy Baseline Result ---")
    for d in range(N_DRONES):
        assigned_zones = [z for z, dr in enumerate(greedy_assign) if dr == d]
        print(f"  Drone {d} -> zones {assigned_zones}")
    print(f"  Final Greedy cost: {greedy_cost:.2f}")

    improvement = (greedy_cost - sa_cost) / greedy_cost * 100
    print(f"\nSA improves over Greedy by {improvement:.1f}%")

    # ---------------- PLOT 1: SA convergence ----------------
    plt.figure(figsize=(8, 5))
    plt.plot(cost_history, linewidth=1)
    plt.title("Simulated Annealing: Cost vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Total Cost")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot1_sa_convergence.png", dpi=150)
    plt.close()

    # ---------------- PLOT 2: SA vs Greedy bar ----------------
    plt.figure(figsize=(5, 5))
    bars = plt.bar(["Simulated Annealing", "Greedy"], [sa_cost, greedy_cost],
                    color=["#2E86AB", "#A23B72"])
    plt.title("Final Cost: SA vs Greedy")
    plt.ylabel("Total Cost")
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f}",
                  ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig("plot2_sa_vs_greedy.png", dpi=150)
    plt.close()

    # ---------------- PLOT 3: Route scatter (SA solution) ----------------
    plt.figure(figsize=(7, 7))
    colors = plt.cm.tab10.colors
    drone_x = [p[0] for p in drones]
    drone_y = [p[1] for p in drones]
    plt.scatter(drone_x, drone_y, c="black", marker="^", s=180, label="Drones", zorder=3)
    for i, p in enumerate(drones):
        plt.annotate(f"D{i}", p, textcoords="offset points", xytext=(6, 6), fontweight="bold")

    zone_x = [p[0] for p in zones]
    zone_y = [p[1] for p in zones]
    plt.scatter(zone_x, zone_y, c="gray", marker="o", s=90, label="Zones", zorder=3)
    for i, p in enumerate(zones):
        plt.annotate(f"Z{i}", p, textcoords="offset points", xytext=(6, -10))

    for z_idx, d_idx in enumerate(sa_assignment):
        p1, p2 = drones[d_idx], zones[z_idx]
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]],
                  color=colors[d_idx % len(colors)], linewidth=1.5, alpha=0.8)

    plt.title("Final SA Assignment: Drones -> Zones")
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot3_final_routes.png", dpi=150)
    plt.close()

    print("\nSaved: plot1_sa_convergence.png, plot2_sa_vs_greedy.png, plot3_final_routes.png")


if __name__ == "__main__":
    main()
