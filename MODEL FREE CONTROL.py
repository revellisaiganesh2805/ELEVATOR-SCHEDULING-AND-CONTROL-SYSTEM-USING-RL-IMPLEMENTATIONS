"""
Elevator MDP + GLIE Monte-Carlo Control and SARSA Control
Dynamic Stochastic Version with Perfect Pickup–Drop Coordination
Accurate Visualization: Real-time Pickup/Drop Updates (Orange+Green on Same Floor)
"""

import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import random

# -----------------------
# Environment
# -----------------------
class ElevatorEnv:
    def __init__(self, N=6, p_arrival=0.07, beta=15.0, w=1.0, m=0.1,
                 gamma=0.9, max_steps=100, seed=None):
        self.N = N
        self.p_arrival = p_arrival  # higher -> elevator stays busy
        self.beta = beta
        self.w = w
        self.m = m
        self.gamma = gamma
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, random_start=True):
        self.floor = int(self.rng.integers(0, self.N) if random_start else 0)
        self.direction = 0
        self.requests = 0
        self.t = 0
        return (self.floor, self.direction, self.requests)

    def _bit(self, i):
        return 1 << i

    def step(self, action):
        served_reward, moved = 0, 0
        pickup_floors, drop_floors = [], []
        prev_floor = self.floor
        action_name = "STAY"

        if action == 0 and self.floor > 0:
            self.floor -= 1
            self.direction = -1
            moved = 1
            action_name = "DOWN"
        elif action == 2 and self.floor < self.N - 1:
            self.floor += 1
            self.direction = 1
            moved = 1
            action_name = "UP"
        else:
            self.direction = 0
            if action == 1 and (self.requests & self._bit(self.floor)):
                served_reward += self.beta
                self.requests &= ~self._bit(self.floor)
                drop_floors.append(self.floor)
            action_name = "OPEN"

        n_waiting = self.requests.bit_count()
        reward = served_reward - self.w * n_waiting - self.m * moved

        # Random new arrivals (busier traffic)
        for f in range(self.N):
            if not (self.requests & self._bit(f)) and self.rng.random() < self.p_arrival:
                self.requests |= self._bit(f)
                pickup_floors.append(f)

        self.t += 1
        done = self.t >= self.max_steps

        info = {
            "n_waiting": n_waiting,
            "move": (prev_floor, self.floor) if moved else None,
            "action_name": action_name,
            "pickup_floors": pickup_floors,
            "drop_floors": drop_floors,
        }
        return (self.floor, self.direction, self.requests), reward, done, info


# -----------------------
# Epsilon-greedy
# -----------------------
def epsilon_greedy_action(Q, state, n_actions, epsilon, rng):
    if rng.random() < epsilon or state not in Q:
        return int(rng.integers(0, n_actions))
    qvals = Q[state]
    maxv = max(qvals)
    best = [i for i, v in enumerate(qvals) if v == maxv]
    return int(rng.choice(best))


# -----------------------
# GLIE Monte-Carlo Control
# -----------------------
def glie_mc_control(env, num_episodes=500, seed=None):
    rng = np.random.default_rng(seed)
    n_actions = 3
    Q = defaultdict(lambda: [0.0] * n_actions)
    Nsa = defaultdict(int)
    rewards, waits, epsilons = [], [], []

    print("\n=== GLIE Monte-Carlo Training ===")
    sample_indices = {1, num_episodes} | set(random.sample(range(2, num_episodes), min(13, num_episodes - 2)))

    for k in range(1, num_episodes + 1):
        epsilon = 1.0 / k
        epsilons.append(epsilon)
        episode, total_reward, total_wait = [], 0, 0
        state = env.reset()
        done = False

        while not done:
            action = epsilon_greedy_action(Q, state, n_actions, epsilon, rng)
            next_state, reward, done, info = env.step(action)
            episode.append((state, action, reward))
            total_reward += reward
            total_wait += info["n_waiting"]
            state = next_state

        G, visited = 0, set()
        for (s, a, r) in reversed(episode):
            G = r + env.gamma * G
            if (s, a) not in visited:
                visited.add((s, a))
                Nsa[(s, a)] += 1
                Q[s][a] += (G - Q[s][a]) / Nsa[(s, a)]

        avg_wait = total_wait / len(episode) if episode else 0.0
        rewards.append(total_reward)
        waits.append(avg_wait)

        if k in sample_indices:
            print(f"GLIE Episode {k:3d} | ε={epsilon:.4f} | Reward={total_reward:7.3f} | Avg Wait={avg_wait:.3f}")

    return Q, epsilons, rewards, waits


# -----------------------
# SARSA Control
# -----------------------
def sarsa_control(env, num_episodes=500, alpha=0.1, epsilon0=0.2, decay="linear", seed=None):
    rng = np.random.default_rng(seed)
    n_actions = 3
    Q = defaultdict(lambda: [0.0] * n_actions)
    rewards, waits, epsilons = [], [], []

    print("\n=== SARSA On-Policy TD Training ===")
    sample_indices = {1, num_episodes} | set(random.sample(range(2, num_episodes), min(13, num_episodes - 2)))

    for ep in range(1, num_episodes + 1):
        epsilon = max(0.01, epsilon0 * (1 - ep / num_episodes)) if decay == "linear" else 1.0 / ep
        epsilons.append(epsilon)
        state = env.reset()
        action = epsilon_greedy_action(Q, state, n_actions, epsilon, rng)
        total_reward, total_wait = 0, 0
        done = False

        while not done:
            next_state, reward, done, info = env.step(action)
            next_action = epsilon_greedy_action(Q, next_state, n_actions, epsilon, rng)
            target = reward + env.gamma * Q[next_state][next_action] * (0 if done else 1)
            Q[state][action] += alpha * (target - Q[state][action])
            state, action = next_state, next_action
            total_reward += reward
            total_wait += info["n_waiting"]

        avg_wait = total_wait / env.max_steps
        rewards.append(total_reward)
        waits.append(avg_wait)

        if ep in sample_indices:
            print(f"SARSA Episode {ep:3d} | ε={epsilon:.4f} | Reward={total_reward:7.3f} | Avg Wait={avg_wait:.3f}")

    return Q, epsilons, rewards, waits


# -----------------------
# Visualization (Perfect Sync + Combined Pickup/Drop)
# -----------------------
def animate_elevator(env, Q, epsilon=0.05):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(-1, 3)
    ax.set_ylim(-1, env.N)
    ax.set_xticks([])
    ax.set_yticks(range(env.N))
    ax.set_ylabel("Floor")
    ax.set_title("Elevator Simulation — Perfect Pickup & Drop Synchronization", fontsize=13, weight='bold')

    elevator_rect = plt.Rectangle((-0.3, 0), 0.6, 0.5, color='royalblue', alpha=0.9)
    ax.add_patch(elevator_rect)
    for f in range(env.N):
        ax.text(-0.6, f, f"Floor {f}", fontsize=10, va='center')

    move_text = ax.text(1.15, env.N - 0.5, "", fontsize=12, color='blue', weight='bold')
    action_reward_text = ax.text(1.15, env.N - 1.1, "", fontsize=11, color='darkgreen', weight='bold')
    reward_text = ax.text(1.15, env.N - 1.7, "", fontsize=12, color='purple', weight='bold')

    pickups_scatter = ax.scatter([], [], s=180, color='orange', alpha=0.9, label="Pickup (Waiting)")
    drops_scatter = ax.scatter([], [], s=180, color='green', alpha=0.9, label="Drop (Inside/Target)")
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)

    frames_data, cumulative_reward = [], 0.0
    state = env.reset()
    done = False
    active_passengers = {}
    waiting_requests = set()

    while not done:
        curr_requests = state[2]
        new_requests = [f for f in range(env.N) if (curr_requests & (1 << f))]
        for f in new_requests:
            if f not in waiting_requests and f not in active_passengers:
                waiting_requests.add(f)

        targets = list(waiting_requests) + list(active_passengers.values())
        if not targets:
            action = 1  # sometimes idle
        else:
            nearest = min(targets, key=lambda x: abs(x - state[0]))
            if nearest > state[0]:
                action = 2
            elif nearest < state[0]:
                action = 0
            else:
                action = 1

        next_state, reward, done, info = env.step(action)
        cumulative_reward += reward

        if action == 1:
            floor = state[0]
            # Drop passengers first
            to_remove = [p for p, d in active_passengers.items() if d == floor]
            for p in to_remove:
                del active_passengers[p]
            # Pickup passengers
            if floor in waiting_requests:
                waiting_requests.remove(floor)
                drop_floor = random.choice([f for f in range(env.N) if f != floor])
                active_passengers[floor] = drop_floor

        # Mark floors for visualization
        pick_floors = sorted(waiting_requests)
        drop_floors = sorted(active_passengers.values())

        move_info = f"Floor {state[0]} → {next_state[0]}"
        action_info = f"Action: {info['action_name']} | Step Reward: {reward:.2f}"
        reward_info = f"Cumulative Reward: {cumulative_reward:.2f}"

        frames_data.append((next_state, move_info, action_info, reward_info, pick_floors, drop_floors))
        state = next_state

    def update(frame):
        state, move_info, action_info, reward_info, pick_floors, drop_floors = frames_data[frame]
        elevator_rect.set_y(state[0])
        move_text.set_text(move_info)
        action_reward_text.set_text(action_info)
        reward_text.set_text(reward_info)

        # Show both orange and green if same floor has both events
        overlap = set(pick_floors) & set(drop_floors)
        if overlap:
            for f in overlap:
                if f not in pick_floors:
                    pick_floors.append(f)
                if f not in drop_floors:
                    drop_floors.append(f)

        pickups_scatter.set_offsets(np.column_stack(([0.9]*len(pick_floors), pick_floors)) if pick_floors else np.empty((0, 2)))
        drops_scatter.set_offsets(np.column_stack(([1.05]*len(drop_floors), drop_floors)) if drop_floors else np.empty((0, 2)))

        return [elevator_rect, move_text, action_reward_text, reward_text, pickups_scatter, drops_scatter]

    ani = FuncAnimation(fig, update, frames=len(frames_data), interval=400, blit=False, repeat=False)
    plt.show()


# -----------------------
# Print Optimal Q-values
# -----------------------
def print_optimal_values(Q, name="GLIE MC"):
    print(f"\n--- Optimal Q-values ({name}) ---")
    for s in list(Q)[:10]:
        qvals = ["{:.2f}".format(v) for v in Q[s]]
        print(f"State {s} → Q-values: {qvals}")
    print(f"... total states in Q: {len(Q)}")


# -----------------------
# Summary
# -----------------------
def print_summary(rew_glie, wait_glie, rew_sarsa, wait_sarsa, episodes=500):
    print("\n===== PERFORMANCE SUMMARY =====")
    print(f"Total Episodes: {episodes}")
    print("\nGLIE Monte-Carlo Control:")
    print(f"Average Reward (All): {np.mean(rew_glie):.3f}")
    print(f"Average Waiting (All): {np.mean(wait_glie):.3f}")
    print(f"Last 50 Episodes → Reward: {np.mean(rew_glie[-50:]):.3f}, Waiting: {np.mean(wait_glie[-50:]):.3f}")
    print("\nSARSA On-Policy TD Control:")
    print(f"Average Reward (All): {np.mean(rew_sarsa):.3f}")
    print(f"Average Waiting (All): {np.mean(wait_sarsa):.3f}")
    print(f"Last 50 Episodes → Reward: {np.mean(rew_sarsa[-50:]):.3f}, Waiting: {np.mean(wait_sarsa[-50:]):.3f}")
    print("=====================================")


# -----------------------
# MAIN
# -----------------------
if __name__ == "__main__":
    env = ElevatorEnv(N=6, p_arrival=0.07, beta=15.0, w=1.0, m=0.1,
                      gamma=0.9, max_steps=100, seed=None)

    Q_glie, eps_glie, rew_glie, wait_glie = glie_mc_control(env, num_episodes=500)
    Q_sarsa, eps_sarsa, rew_sarsa, wait_sarsa = sarsa_control(env, num_episodes=500, alpha=0.1, epsilon0=0.2)

    print_summary(rew_glie, wait_glie, rew_sarsa, wait_sarsa, episodes=500)
    print_optimal_values(Q_glie, name="GLIE Monte-Carlo")
    print_optimal_values(Q_sarsa, name="SARSA On-Policy TD")

    animate_elevator(env, Q_glie, epsilon=0.05)
