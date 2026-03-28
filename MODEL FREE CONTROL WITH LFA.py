import numpy as np
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from plotly.subplots import make_subplots
import plotly.graph_objects as go

# -----------------------
# 1. Environment (Single Elevator)
# -----------------------
class ElevatorEnv:
    def __init__(self, N=8, arrival_rate=0.1, dt=1.0,
                 # REWARDS TUNED FOR POSITIVE CUMULATIVE SCORE
                 pickup_reward=20.0, drop_reward=20.0, wait_penalty=0.05,
                 move_penalty=0.05, gamma=0.99, max_steps=200, seed=None):
        self.N = N
        self.arrival_rate = arrival_rate
        self.dt = dt
        self.pickup_reward = pickup_reward
        self.drop_reward = drop_reward
        self.wait_penalty = wait_penalty
        self.move_penalty = move_penalty
        self.gamma = gamma
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, random_start=True):
        self.floor = int(self.rng.integers(0, self.N)) if random_start else 0
        self.direction = 0
        self.waiting = defaultdict(int) 
        self.inside = [] # List of destination floors
        self.t = 0
        return self._get_state()

    def _get_state(self):
        # Tuple for Tabular: (floor, tuple(waiting_floors), n_inside)
        wait_tuple = tuple(sorted((f, c) for f, c in self.waiting.items() if c > 0))
        return (self.floor, wait_tuple, tuple(sorted(self.inside)))

    def step(self, action):
        # Actions: 0=Down, 1=Open, 2=Up
        served_reward = 0.0
        moved_cost = 0.0
        prev_floor = self.floor

        # Execute Action
        if action == 1: # OPEN
            # Drop off
            drops = [f for f in self.inside if f == self.floor]
            if drops:
                served_reward += self.drop_reward * len(drops)
                self.inside = [f for f in self.inside if f != self.floor]
            
            # Pickup
            if self.waiting[self.floor] > 0:
                n_pick = self.waiting[self.floor]
                served_reward += self.pickup_reward * n_pick
                self.waiting[self.floor] = 0
                # Generate random destinations
                for _ in range(n_pick):
                    dest = int(self.rng.integers(0, self.N))
                    while dest == self.floor:
                        dest = int(self.rng.integers(0, self.N))
                    self.inside.append(dest)
        
        elif action == 0: # DOWN
            if self.floor > 0:
                self.floor -= 1
                moved_cost += self.move_penalty
        
        elif action == 2: # UP
            if self.floor < self.N - 1:
                self.floor += 1
                moved_cost += self.move_penalty

        # New Arrivals
        if self.rng.random() < (1.0 - np.exp(-self.arrival_rate * self.dt)):
             self.waiting[self.rng.integers(0, self.N)] += 1

        # Reward = Gain - Costs
        n_waiting_total = sum(self.waiting.values())
        n_inside_total = len(self.inside)
        
        reward = served_reward - ((n_waiting_total + n_inside_total) * self.wait_penalty) - moved_cost

        self.t += 1
        done = self.t >= self.max_steps

        info = {
            "n_waiting": n_waiting_total,
            "floor": self.floor,
            "prev_floor": prev_floor,
            "action": ["DOWN", "OPEN", "UP"][action],
            "waiting_locs": dict(self.waiting),
            "inside_locs": list(self.inside)
        }
        return self._get_state(), reward, done, info

# -----------------------
# 2. Feature Extraction (Improved for LFA)
# -----------------------
def get_features(state, env):
    """
    Improved Feature Vector to prevent 'stuck' elevator.
    """
    floor, wait_tuple, inside_tuple = state
    
    # 1. Normalized Floor (0-1)
    norm_floor = floor / max(1, env.N - 1)
    
    # 2. Load (0-1 approx)
    norm_load = len(inside_tuple) / 5.0
    
    # 3. Request Logic (Crucial for movement)
    req_above = 0.0
    req_below = 0.0
    
    for f, c in wait_tuple:
        if f > floor: req_above = 1.0
        if f < floor: req_below = 1.0
        
    for dest in inside_tuple:
        if dest > floor: req_above = 1.0
        if dest < floor: req_below = 1.0
        
    # 4. At Target?
    at_target = 0.0
    for f, c in wait_tuple:
        if f == floor: at_target = 1.0
    if floor in inside_tuple: at_target = 1.0

    return np.array([norm_floor, norm_load, req_above, req_below, at_target, 1.0])

# -----------------------
# 3. Agent: Sarsa 
# -----------------------
class SarsaTabular:
    def __init__(self, n_actions=3, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.Q = defaultdict(lambda: np.zeros(n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_actions = n_actions

    def select_action(self, state, rng, eps=None):
        e = eps if eps is not None else self.epsilon
        if rng.random() < e:
            return rng.integers(0, self.n_actions)
        return np.argmax(self.Q[state])

    def update(self, s, a, r, s_next, a_next, done):
        q_next = 0.0 if done else self.Q[s_next][a_next]
        td_error = r + self.gamma * q_next - self.Q[s][a]
        self.Q[s][a] += self.alpha * td_error

# -----------------------
# 4. Agent: Sarsa_LFA
# -----------------------
class SarsaLFA:
    def __init__(self, n_features, n_actions=3, alpha=0.01, gamma=0.99, epsilon=0.1):
        self.w = np.zeros((n_actions, n_features))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_actions = n_actions

    def get_q(self, features):
        return np.dot(self.w, features)

    def select_action(self, features, rng, eps=None):
        e = eps if eps is not None else self.epsilon
        if rng.random() < e:
            return rng.integers(0, self.n_actions)
        q_values = self.get_q(features)
        return np.argmax(q_values)

    def update(self, feat, a, r, feat_next, a_next, done):
        q_cur = np.dot(self.w[a], feat)
        q_next_val = 0.0
        if not done:
            q_next_val = np.dot(self.w[a_next], feat_next)
        
        delta = r + self.gamma * q_next_val - q_cur
        self.w[a] += self.alpha * delta * feat

# -----------------------
# 5. Training Routine
# -----------------------
def train_agent(env, agent, agent_name, episodes=15000):
    rewards_history = []
    waits_history = []
    epsilons = []
    
    log_interval = 3000
    print(f"\nTraining {agent_name} ...")
    
    for ep in range(1, episodes + 1):
        epsilon = max(0.01, 0.5 * (1 - ep/episodes))
        epsilons.append(epsilon)
        
        state = env.reset()
        feat = get_features(state, env)
        
        if agent_name == "Sarsa":
            action = agent.select_action(state, env.rng, epsilon)
        else: # Sarsa_LFA
            action = agent.select_action(feat, env.rng, epsilon)
            
        done = False
        cum_reward = 0
        total_wait = 0
        
        while not done:
            state_next, r, done, info = env.step(action)
            feat_next = get_features(state_next, env)
            cum_reward += r
            total_wait += info['n_waiting']
            
            if agent_name == "Sarsa":
                action_next = agent.select_action(state_next, env.rng, epsilon)
                agent.update(state, action, r, state_next, action_next, done)
                state = state_next
                action = action_next
            elif agent_name == "Sarsa_LFA":
                action_next = agent.select_action(feat_next, env.rng, epsilon)
                agent.update(feat, action, r, feat_next, action_next, done)
                feat = feat_next
                action = action_next
        
        rewards_history.append(cum_reward)
        waits_history.append(total_wait / env.max_steps)
        
        if ep % log_interval == 0 or ep == episodes:
            avg_rew = np.mean(rewards_history[-50:])
            eps_str = f"{epsilon:.4f}"
            print(f"{agent_name:<15} Episode {ep:6d}/{episodes} | eps={eps_str} | Avg reward (last 50): {avg_rew:.3f}")

    return rewards_history, waits_history, epsilons

# -----------------------
# 6. Animation (Classic Single Elevator)
# -----------------------
def animate_classic(env, agent, agent_name, steps=300):
    print(f"\nGenerating 'Classic' Animation for {agent_name}...")
    
    fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
    ax.set_facecolor('white')
    ax.set_xlim(-2, 4) 
    ax.set_ylim(-0.5, env.N)
    ax.set_yticks(range(env.N))
    ax.set_yticklabels([f"Floor {i}" for i in range(env.N)])
    ax.set_xticks([]) 
    ax.set_title(f"Single Elevator Simulation ({agent_name})", fontsize=14, weight='bold')

    ax.axvspan(0, 1, color='#f0f0f0', alpha=1.0, zorder=0)
    for f in range(env.N):
        ax.axhline(f, xmin=0.33, xmax=0.5, color='grey', linestyle='--', linewidth=0.8)

    # Black Elevator Box
    elevator = patches.Rectangle((0.1, -0.4), 0.8, 0.8, color='#000000', alpha=0.9, zorder=5)
    ax.add_patch(elevator)
    
    txt_move = ax.text(1.5, env.N - 0.5, "", color='blue', fontsize=12, weight='bold')
    txt_action = ax.text(1.5, env.N - 1.2, "", color='green', fontsize=12, weight='bold')
    txt_reward = ax.text(1.5, env.N - 1.9, "", color='purple', fontsize=12, weight='bold')
    txt_wait = ax.text(1.5, env.N - 2.6, "", color='black', fontsize=12)
    txt_inside = ax.text(1.5, env.N - 3.3, "", color='black', fontsize=12)
    
    scat_waiting = ax.scatter([], [], c='orange', s=100, label='Waiting (Left)', zorder=10)
    scat_target = ax.scatter([], [], c='green', s=100, label='Drop Off (Right)', zorder=10)
    
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=2)

    frames = []
    state = env.reset(random_start=True)
    cum_reward = 0
    
    for _ in range(steps):
        if agent_name == "Sarsa":
            act = agent.select_action(state, env.rng, eps=0.01)
        elif agent_name == "Sarsa_LFA":
            feat = get_features(state, env)
            act = agent.select_action(feat, env.rng, eps=0.01)
            
        next_state, r, done, info = env.step(act)
        cum_reward += r
        frames.append((info, r, cum_reward))
        state = next_state
        if done: state = env.reset()

    def update(i):
        info, r, total_r = frames[i]
        elevator.set_y(info['floor'] - 0.4)
        
        move_str = f"Floor {info['prev_floor']} -> {info['floor']}"
        txt_move.set_text(move_str)
        txt_action.set_text(f"Action: {info['action']} | Step Reward: {r:.2f}")
        txt_reward.set_text(f"Cumulative Reward: {total_r:.2f}")
        txt_wait.set_text(f"Waiting: {info['n_waiting']}")
        txt_inside.set_text(f"Inside: {len(info['inside_locs'])}")
        
        wait_coords = []
        for f, c in info['waiting_locs'].items():
            if c > 0: wait_coords.append([-0.5, f])
            
        target_coords = []
        for dest in info['inside_locs']:
            target_coords.append([1.5, dest])

        scat_waiting.set_offsets(wait_coords if wait_coords else np.empty((0,2)))
        scat_target.set_offsets(target_coords if target_coords else np.empty((0,2)))
            
        return elevator, txt_move, txt_action, txt_reward, txt_wait, txt_inside, scat_waiting, scat_target

    ani = FuncAnimation(fig, update, frames=len(frames), interval=200, blit=True)
    plt.tight_layout()
    plt.show()

# -----------------------
# 7. Interactive Plotting
# -----------------------
def plot_comparison(results_dict, window=100):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=(
                            f"Rolling Average Reward (Window: {window})",
                            "Average Wait Time per Episode", 
                            "Epsilon Decay"
                        ),
                        vertical_spacing=0.1)
    
    colors = {'Sarsa': 'blue', 'Sarsa_LFA': 'orange'}
    
    for name, data in results_dict.items():
        rewards, waits, epsilons = data
        df = pd.DataFrame({'r': rewards, 'w': waits})
        
        r_roll = df['r'].rolling(window=window).mean()
        w_roll = df['w'].rolling(window=window).mean()
        
        fig.add_trace(go.Scatter(y=r_roll, name=f"{name} (Avg Reward)", 
                                 line=dict(color=colors[name], width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(y=w_roll, name=f"{name} (Avg Wait)", 
                                 line=dict(color=colors[name], width=2), showlegend=True), row=2, col=1)
        
        if epsilons:
            dash_style = 'solid' if 'Sarsa' == name else 'dot'
            fig.add_trace(go.Scatter(y=epsilons, name=f"{name} Eps", 
                                     line=dict(color=colors[name], dash=dash_style)), row=3, col=1)

    fig.update_layout(height=1000, title_text="Elevator RL Performance Analysis", template="plotly_white")
    fig.update_xaxes(title_text="Episode", row=3, col=1)
    fig.update_yaxes(title_text="Avg Reward", row=1, col=1)
    fig.update_yaxes(title_text="Avg Wait Steps", row=2, col=1)
    fig.update_yaxes(title_text="Epsilon", row=3, col=1)
    fig.show()

# -----------------------
# 8. Comparison Summary
# -----------------------
def print_comparison_summary(results):
    print("\n" + "="*50)
    print("       FINAL PERFORMANCE SUMMARY")
    print("="*50)
    
    # Extract data
    rew_tab = results['Sarsa'][0]
    wait_tab = results['Sarsa'][1]
    
    rew_lfa = results['Sarsa_LFA'][0]
    wait_lfa = results['Sarsa_LFA'][1]
    
    # Calculate Metrics
    tab_avg_rew_all = np.mean(rew_tab)
    tab_avg_wait_all = np.mean(wait_tab)
    tab_final_100 = np.mean(rew_tab[-100:])
    
    lfa_avg_rew_all = np.mean(rew_lfa)
    lfa_avg_wait_all = np.mean(wait_lfa)
    lfa_final_100 = np.mean(rew_lfa[-100:])
    
    print("\n--- Sarsa Summary ---")
    print(f"    Overall Average Reward (All Eps):   {tab_avg_rew_all:.3f}")
    print(f"    Overall Average Wait (All Eps):     {tab_avg_wait_all:.3f}")
    print(f"    Final 100-Ep Avg Reward:            {tab_final_100:.3f}")
    
    print("\n--- Sarsa_LFA (Linear Function Approximation) Summary ---")
    print(f"    Overall Average Reward (All Eps):   {lfa_avg_rew_all:.3f}")
    print(f"    Overall Average Wait (All Eps):     {lfa_avg_wait_all:.3f}")
    print(f"    Final 100-Ep Avg Reward:            {lfa_final_100:.3f}")
    
    print("\n" + "-"*50)
    print("           CONCLUSION")
    print("-" * 50)
    
    #Conclusion based on the results
    if lfa_final_100 > tab_final_100:
        diff_pct = ((lfa_final_100 - tab_final_100) / abs(tab_final_100)) * 100
        print(f"🏆 Sarsa_LFA performed significantly better, achieving a final average reward {diff_pct:.1f}% higher than Sarsa.")
        print("Reason: LFA generalizes knowledge across similar states (e.g., 'go up if request is above'), allowing it to find a better policy faster than Sarsa, which must visit every specific state combination individually.")
    else:
        diff_pct = ((tab_final_100 - lfa_final_100) / abs(lfa_final_100)) * 100
        print(f"🏆 Sarsa performed better, achieving a final average reward {diff_pct:.1f}% higher than Sarsa_LFA.")
        print("Reason: Tabular learning found the exact optimal value for every specific state, outperforming the approximation.")
        
    print("="*50)

# -----------------------
# Main Execution
# -----------------------
if __name__ == "__main__":
    N_FLOORS = 8
    EPISODES = 15000
    
    results = {}
    
    # 1. Sarsa
    env = ElevatorEnv(N=N_FLOORS, seed=42)
    agent_tab = SarsaTabular(n_actions=3)
    results['Sarsa'] = train_agent(env, agent_tab, 'Sarsa', EPISODES)
    
    # 2. Sarsa_LFA (Linear Function Approximation)
    env = ElevatorEnv(N=N_FLOORS, seed=42)
    # Features: [Floor, Load, ReqAbove, ReqBelow, AtTarget, Bias] -> Dim=6
    agent_lfa = SarsaLFA(n_features=6, n_actions=3)
    results['Sarsa_LFA'] = train_agent(env, agent_lfa, 'Sarsa_LFA', EPISODES)
    
    # --- Summary ---
    print_comparison_summary(results)

    # --- Plotting ---
    plot_comparison(results)

    # --- Animations ---
    # 1. Sarsa Animation
    env_vis = ElevatorEnv(N=N_FLOORS, seed=101)
    animate_classic(env_vis, agent_tab, "Sarsa", steps=300)
    
    # 2. Sarsa_LFA Animation
    env_vis = ElevatorEnv(N=N_FLOORS, seed=101)
    animate_classic(env_vis, agent_lfa, "Sarsa_LFA", steps=300)