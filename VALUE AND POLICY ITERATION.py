import numpy as np
from itertools import product
import random
import matplotlib.pyplot as plt

# -----------------------------
# Elevator MDP Formulation
# -----------------------------
N_FLOORS = 3
ACTIONS = ['UP', 'DOWN', 'STAY']
DIRECTIONS = ['UP', 'DOWN', 'IDLE']

GAMMA = 0.9  # Discount Factor
BETA = 10.0  # reward for serving a request
WAIT_PENALTY = 1.0  # penalty for not serving a request
MOVE_PENALTY = 0.1  # penalty for unnecessary movements

# -----------------------------
# State Space
# -----------------------------
request_vectors = list(product([0, 1], repeat=N_FLOORS))
states = [(f, d, rv) for f in range(N_FLOORS) for d in DIRECTIONS for rv in request_vectors]

state_to_index = {s: i for i, s in enumerate(states)}
index_to_state = {i: s for s, i in state_to_index.items()}

n_states = len(states)
n_actions = len(ACTIONS)

# -----------------------------
# Reward and Transition Functions
# -----------------------------
def reward_function(state, action):
    f, d, r = state
    r = list(r)
    reward = 0
    if r[f] == 1 and action == 'STAY':
        reward += BETA
        r[f] = 0
    reward -= WAIT_PENALTY * sum(r)
    if action in ['UP', 'DOWN']:
        reward -= MOVE_PENALTY
    return reward, tuple(r)

def transition_function(state, action):
    f, d, r = state
    r = list(r)
    next_dir = d
    next_floor = f
    if action == 'UP' and f < N_FLOORS - 1:
        next_floor = f + 1
        next_dir = 'UP'
    elif action == 'DOWN' and f > 0:
        next_floor = f - 1
        next_dir = 'DOWN'
    elif action == 'STAY':
        next_dir = 'IDLE'
        if r[f] == 1:
            r[f] = 0
    return (next_floor, next_dir, tuple(r))

# -----------------------------
# Value Iteration
# -----------------------------
def value_iteration(threshold=1e-4, max_steps=20):
    V = np.zeros(n_states)
    policy = np.zeros(n_states, dtype=int)

    for iteration in range(1, max_steps + 1):
        delta = 0
        for s_idx, state in enumerate(states):
            action_values = np.zeros(len(ACTIONS))
            for a_idx, action in enumerate(ACTIONS):
                reward, new_r = reward_function(state, action)
                next_state = transition_function((state[0], state[1], new_r), action)
                next_idx = state_to_index.get(next_state, s_idx)
                action_values[a_idx] = reward + GAMMA * V[next_idx]
            best_action_value = np.max(action_values)
            delta = max(delta, abs(V[s_idx] - best_action_value))
            V[s_idx] = best_action_value
            policy[s_idx] = np.argmax(action_values)

        sample_states = [s for s in states if sum(s[2]) > 0][:3]
        print(f"\n--- Value Iteration Step {iteration} ---")
        for s in sample_states:
            s_idx = state_to_index[s]
            action = ACTIONS[policy[s_idx]]
            print(f"State {s} → Value: {V[s_idx]:.2f}, Action: {action}")

        if delta < threshold:
            break

    print("\nValue Iteration fully converged!")
    return V, policy

# -----------------------------
# Policy Iteration
# -----------------------------
def policy_iteration(threshold=1e-4, max_steps=20):
    policy = np.random.choice(range(n_actions), size=n_states)
    V = np.zeros(n_states)

    for iteration in range(1, max_steps + 1):
        # Policy Evaluation
        while True:
            delta = 0
            for s_idx, state in enumerate(states):
                action = ACTIONS[policy[s_idx]]
                reward, new_r = reward_function(state, action)
                next_state = transition_function((state[0], state[1], new_r), action)
                next_idx = state_to_index.get(next_state, s_idx)
                v_new = reward + GAMMA * V[next_idx]
                delta = max(delta, abs(V[s_idx] - v_new))
                V[s_idx] = v_new
            if delta < threshold:
                break

        # Policy Improvement
        stable = True
        for s_idx, state in enumerate(states):
            old_action = policy[s_idx]
            action_values = np.zeros(n_actions)
            for a_idx, action in enumerate(ACTIONS):
                reward, new_r = reward_function(state, action)
                next_state = transition_function((state[0], state[1], new_r), action)
                next_idx = state_to_index.get(next_state, s_idx)
                action_values[a_idx] = reward + GAMMA * V[next_idx]
            policy[s_idx] = np.argmax(action_values)
            if old_action != policy[s_idx]:
                stable = False

        sample_states = [s for s in states if sum(s[2]) > 0][:3]
        print(f"\n--- Policy Iteration Step {iteration} ---")
        for s in sample_states:
            action = ACTIONS[policy[state_to_index[s]]]
            print(f"State {s} → Value: {V[state_to_index[s]]:.2f}, Action: {action}")

        if stable:
            break

    print("\nPolicy Iteration fully converged!")
    return V, policy

# -----------------------------------
# Display floor-wise policy table
# -----------------------------------
def display_floorwise_policy(policy, title="Policy"):
    print(f"\n{title} — Floor-wise Actions, Rewards, Next States")
    print("="*80)
    for f in range(N_FLOORS):
        print(f"\n=== Floor {f} ===")
        for rv in request_vectors:
            state = (f, 'IDLE', rv)
            s_idx = state_to_index[state]
            action_idx = policy[s_idx]
            action = ACTIONS[action_idx]
            reward, _ = reward_function(state, action)
            next_state = transition_function(state, action)
            print(f"Floor {f}, Requests {rv} → Action: {action}, Reward: {reward:.2f}, Next State: {next_state}")
    print("="*80)

# -------------------------------------------------
# Elevator Simulation + Random Requests
# -------------------------------------------------
def simulate_elevator_random(policy, start_floor=0, start_requests=(1,0,1), max_steps=30):
    state = (start_floor, 'IDLE', start_requests)
    cumulative_reward = 0
    print("\nSimulation of Elevator Movement (With Random Requests)")
    print("="*80)
    for t in range(max_steps):
        s_idx = state_to_index[state]
        action_idx = policy[s_idx]
        action = ACTIONS[action_idx]
        reward, new_r = reward_function(state, action)
        next_state = transition_function((state[0], state[1], new_r), action)
        
        # Add randomness: new request can appear on any floor with small probability
        random_r = list(next_state[2])
        for f in range(N_FLOORS):
            if random.random() < 0.3: 
                random_r[f] = 1
        next_state = (next_state[0], next_state[1], tuple(random_r))
        
        cumulative_reward += reward
        print(f"Time {t}: Floor {state[0]}, Requests {state[2]} → Action: {action}, Reward: {reward:.2f}, Next State: {next_state}")
        state = next_state
    print("="*80)
    print(f"Cumulative Reward after {max_steps} steps: {cumulative_reward:.2f}")

# -------------------------------------------------
# Visualization of Elevator Movement
# -------------------------------------------------
def visualize_elevator_movement_random(policy, start_floor=0, start_requests=(1,0,1), max_steps=30):
    state = (start_floor, 'IDLE', start_requests)
    floors = []
    actions = []

    for t in range(max_steps):
        s_idx = state_to_index[state]
        action_idx = policy[s_idx]
        action = ACTIONS[action_idx]
        reward, new_r = reward_function(state, action)
        next_state = transition_function((state[0], state[1], new_r), action)

        # Random new requests
        random_r = list(next_state[2])
        for f in range(N_FLOORS):
            if random.random() < 0.3:
                random_r[f] = 1
        next_state = (next_state[0], next_state[1], tuple(random_r))

        floors.append(state[0])
        actions.append(action)
        state = next_state

    # Visualization
    plt.ion()
    fig, ax = plt.subplots(figsize=(4, 6))
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, N_FLOORS - 0.5)
    ax.set_xticks([])
    ax.set_yticks(range(N_FLOORS))
    ax.set_yticklabels([f"Floor {i}" for i in range(N_FLOORS)])
    ax.set_title("Elevator Movement Simulation with Random Requests")

    for t in range(max_steps):
        ax.cla()
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-0.5, N_FLOORS - 0.5)
        ax.set_xticks([])
        ax.set_yticks(range(N_FLOORS))
        ax.set_yticklabels([f"Floor {i}" for i in range(N_FLOORS)])
        ax.set_title(f"Time {t}, Action: {actions[t]}")
        ax.scatter(0, floors[t], color='red', s=200)
        ax.text(-0.25, floors[t] + 0.1, f"{actions[t]}", color='blue', fontsize=10)
        plt.pause(0.8)
    
    plt.ioff()
    plt.show()

# ------------------------------------------------
# Compute Value Iteration and Policy Iteration
# ------------------------------------------------
V_vi, policy_vi = value_iteration()
V_pi, policy_pi = policy_iteration()

# ----------------------------------
# Displaying floor-wise policies
#-----------------------------------
display_floorwise_policy(policy_vi, "Value Iteration")
display_floorwise_policy(policy_pi, "Policy Iteration")

#--------------------------------
# Simulate elevator movements
#--------------------------------
simulate_elevator_random(policy_vi, start_floor=0, start_requests=(1,0,1), max_steps=30)

#--------------------------------
# Visualize elevator movements
#--------------------------------
visualize_elevator_movement_random(policy_vi, start_floor=0, start_requests=(1,0,1), max_steps=30)
