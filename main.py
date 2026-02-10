from collections import defaultdict
import random
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from environments import Grid687Env, CatVsMonsterEnv, MountainCarEnv

class Agent:
    def __init__(self,env, alpha=0.025, gamma=0.925, epsilon=0.05):
        self.alpha = alpha
        self.gamma = gamma
        self.mse_values = []
        self.epsilon = epsilon
        self.env = env

    def q(self, state, action):
        return float(np.dot(self.w, self.env.get_feature_representation(state, action)))

    def policy(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.env.actions)
        q_vals = [self.q(state, a) for a in self.env.actions]
        max_q = np.max(q_vals)
        optimal_action_set = [self.env.actions[index] for index, qv in enumerate(q_vals) if qv == max_q]
        return np.random.choice(optimal_action_set)

    def update_mse(self):
        mse = 0
        for i in range(self.env.rows):
            for j in range(self.env.columns):
                q_vals = [self.q([i,j], a1) for a1 in self.env.actions]
                max_q = np.max(q_vals)
                optimal_action_set = [self.env.actions[index] for index, qv in enumerate(q_vals) if qv == max_q]
                value = 0
                for a in self.env.actions:
                    weight = self.epsilon / len(self.env.actions)
                    if a in optimal_action_set:
                        weight += (1 - self.epsilon) / len(optimal_action_set)
                    value += weight * self.q([i,j], a)
                mse += (value-self.env.optimal_value_function[i][j])**2
        mse = mse/(self.env.rows*self.env.columns)
        self.mse_values.append(mse)

class EpisodicNStepSarsaAgent(Agent):
    def __init__(self,env, alpha=0.025, gamma=0.925, epsilon=0.05,n=4):
        super().__init__(env, alpha, gamma, epsilon)
        self.n = n
        self.w = np.zeros(env.parameter_size, dtype=float)
        self.episode_lengths= []

    def run_episode(self):
        states_list = []
        actions_list = []
        rewards = [None]
        t = 0
        T = float('inf')
        
        s0 = self.env.get_start_states()
        states_list.append(s0)
        a0 = self.policy(s0)
        actions_list.append(a0)
        cumulative_reward = 0
        while True:
            if t < T:
                reward,next_state = self.env.run_episode_step(states_list[t],actions_list[t])
                rewards.append(reward)
                cumulative_reward += reward
                if self.env.should_end_episode(next_state):
                    T = t + 1
                    actions_list.append(None)
                    states_list.append(next_state)
                else:
                    next_action = self.policy(next_state)
                    actions_list.append(next_action)
                    states_list.append(next_state)

            time_index = t - self.n + 1
            if time_index >= 0:
                if T == float('inf'):
                    upper = time_index + self.n
                else:
                    upper = min(time_index + self.n, T)

                G = 0.0
                for i in range(time_index + 1, int(upper) + 1):
                    G += (self.gamma ** (i - (time_index + 1))) * rewards[i]

                if (time_index + self.n) < T:
                    G += (self.gamma ** self.n) * self.q(states_list[time_index + self.n], actions_list[time_index + self.n])
                
          
                grad = self.env.get_feature_representation(states_list[time_index], actions_list[time_index])
                self.w += self.alpha * (G-self.q(states_list[time_index], actions_list[time_index])) * grad

            if time_index == T - 1: break
            t += 1
        self.episode_lengths.append(t)
        return cumulative_reward
        
class TrueOnlineSarsaAgent(Agent):
    def __init__(self,env,alpha=0.025, gamma=0.925, epsilon=0.05):
        super().__init__(env,alpha, gamma, epsilon)
        self.lambda_ = 0.8
        self.w = np.zeros(env.parameter_size, dtype=float)

    def run_episode(self):
        s0 = self.env.get_start_states()
        action = self.policy(s0)
        x = self.env.get_feature_representation(s0,action)
        Q_old = 0
        z = np.zeros(self.env.parameter_size)
        state = s0
        cumulative_reward = 0
        while True:
            reward,next_state = self.env.run_episode_step(state,action)
            next_action = self.policy(next_state)
            cumulative_reward += reward
            end_episode = self.env.should_end_episode(next_state)
            if end_episode:
                x_new = np.zeros(self.env.parameter_size)
            else:
                x_new = self.env.get_feature_representation(next_state,next_action)

            Q = np.dot(self.w,x)
            Q_new = np.dot(self.w,x_new)

            delta = reward + self.gamma * Q_new  - Q
            z = self.gamma * self.lambda_ * z + (1 - self.alpha * self.gamma * self.lambda_ * np.dot(z, x)) * x
            self.w += self.alpha * (delta + Q - Q_old) * z - self.alpha * (Q - Q_old) * x
            
            Q_old = Q_new
            x = x_new
            action = next_action

            if end_episode:
                break

            state = next_state
        
        return cumulative_reward

class OneStepActorCriticAgent(Agent):
    def __init__(self, env, alpha_theta=1e-2, alpha_w=1e-2, gamma=0.925):
        super().__init__(env, None, gamma, None)
        self.env = env
        self.theta = np.zeros(self.env.parameter_size, dtype=float)
        self.w = np.zeros(self.env.state_parameter_size, dtype=float)
        self.alpha_theta = alpha_theta
        self.alpha_w = alpha_w
        self.gamma = gamma

    def preference(self, state):
        prefs = np.array([np.dot(self.theta, self.env.get_feature_representation(state, a)) for a in self.env.actions])
        return prefs

    def policy_probs(self, state):
        prefs = self.preference(state)
        maxp = np.max(prefs)
        exp_p = np.exp(prefs - maxp)   
        probs = exp_p / np.sum(exp_p)
        return probs

    def sample_action(self, state):
        probs = self.policy_probs(state)
        return random.choices(self.env.actions, weights=probs)[0], probs

    def state_value(self, state):
        if self.env.should_end_episode(state):
            return 0.0
        return float(np.dot(self.w, self.env.get_state_feature(state)))

    def update_mse(self):
        mse = 0.0
        count = 0
        for i in range(self.env.rows):
            for j in range(self.env.columns):
                if (i,j) in self.env.forbidden_states:
                    continue
                v_hat = self.state_value((i,j))
                opt = self.env.optimal_value_function[i][j]
                mse += (v_hat - opt)**2
                count += 1
        mse = mse / max(1, count)
        self.mse_values.append(mse)

    def run_episode(self):
        s = self.env.get_start_states()
        I = 1
        cumulative_reward = 0
        while not self.env.should_end_episode(s):
            a, probs = self.sample_action(s)
            r, s_next = self.env.run_episode_step(s, a)
            cumulative_reward += r
            v_s = self.state_value(s)
            v_s_next = 0.0 if self.env.should_end_episode(s_next) else self.state_value(s_next)

            delta = r + self.gamma * v_s_next - v_s

            phi_s = self.env.get_state_feature(s)
            self.w += self.alpha_w * delta * phi_s


            phi_sa = self.env.get_feature_representation(s, a)
            expected_phi = np.zeros_like(self.theta)
            for idx, b in enumerate(self.env.actions):
                pb = probs[idx]
                expected_phi += pb * self.env.get_feature_representation(s, b)

            grad_ln = phi_sa - expected_phi
            self.theta += self.alpha_theta * I * delta * grad_ln
            I = I * self.gamma
            s = s_next
        return cumulative_reward

def run_grid(env_class=None,agent_class=None, alpha=0.025, gamma=0.925, epsilon=0.05,episode_count=10000, average_run_count=20):
    average_mse_values = [0]*episode_count
    average_q_function = None
    env=env_class()
    for _ in tqdm(range(average_run_count)):
        agent = agent_class(env=env, alpha=alpha, gamma=gamma, epsilon=epsilon)
        for _ in tqdm(range(episode_count)):
            agent.run_episode()
            agent.update_mse()
        average_mse_values = [x + y for x, y in zip(average_mse_values, agent.mse_values)]
        if average_q_function is None:
            average_q_function = [[{a:agent.q([i,j], a) for a in env.actions}for j in range(env.columns)]for i in range(env.rows)] 
        else:
            average_q_function = [[{a:average_q_function[i][j][a]+agent.q([i,j], a) for a in env.actions}for j in range(env.columns)]for i in range(env.rows)] 
    average_mse_values = [x / average_run_count for x in average_mse_values]   
    average_q_function = [
        [
            {k:v / average_run_count for k,v in inner.items()}
            for inner in middle
        ]
        for middle in average_q_function
    ]
    
    learned_policy = env.get_greedy_policy(average_q_function)
    env.print_policy(learned_policy)

    plt.figure()
    plt.plot([i for i in range(1,len(average_mse_values)+1)],average_mse_values)
    plt.ylabel('MSE')
    plt.xlabel('Episodes')
    plt.savefig(f'figs/{agent_class.__name__}_{env_class.__name__}_MSE_Learning_Curve.png')  
    plt.close()

def run_mountain_car(agent_class, episode_count=1000, average_run_count=20,alpha=0.025, gamma=1, epsilon=0.05,alpha_theta=1e-2, alpha_w=1e-2):
    average_rewards = defaultdict(list)
    for _ in tqdm(range(average_run_count)):
        if agent_class == OneStepActorCriticAgent:
            agent = OneStepActorCriticAgent(env=MountainCarEnv(), alpha_theta=alpha_theta, alpha_w=alpha_w, gamma=gamma)
        else:
            agent = agent_class(env=MountainCarEnv(), alpha=alpha, gamma=gamma, epsilon=epsilon)
        for index in tqdm(range(episode_count)):
            reward = agent.run_episode()
            average_rewards[index].append(reward)
    average_rewards = {index: sum(rewards) / len(rewards) for index, rewards in average_rewards.items()}
    plt.figure()
    plt.plot([i for i in range(1,len(average_rewards)+1)],list(average_rewards.values()))
    plt.ylabel('Reward')
    plt.xlabel('Episodes')
    plt.savefig(f'figs/MountainCar_{agent_class.__name__}_Reward_Learning_Curve.png')
    plt.close()

    print('Final Reward: ', f'{average_rewards[episode_count-1]:.4f}')

def run_one_step_actor_critic(env_class=None, alpha_theta=1e-2, alpha_w=1e-2, gamma=0.925,episode_count=10000, average_run_count=20):
    average_mse_values = [0]*episode_count
    env=env_class()
    avg_value = None
    for _ in tqdm(range(average_run_count)):
        agent = OneStepActorCriticAgent(env, alpha_theta=alpha_theta, alpha_w=alpha_w, gamma=gamma)
        for _ in tqdm(range(episode_count)):
            agent.run_episode()
            agent.update_mse()
        average_mse_values = [x + y for x, y in zip(average_mse_values, agent.mse_values)]
        value_estimate = [[agent.state_value((i,j)) for j in range(env.columns)] for i in range(env.rows)]
        if avg_value is None:
            avg_value = np.array(value_estimate, dtype=float)
        else:
            avg_value += np.array(value_estimate, dtype=float)
    average_mse_values = [x / average_run_count for x in average_mse_values]   
    avg_value = avg_value / average_run_count

    plt.figure()
    plt.plot([i for i in range(1,len(average_mse_values)+1)],average_mse_values)
    plt.ylabel('MSE')
    plt.xlabel('Episodes')
    plt.savefig(f'figs/{env_class.__name__}_OneStepActorCritic_MSE_Learning_Curve.png')  
    plt.close()

    learned_policy = [['' for _ in range(env.columns)] for _ in range(env.rows)]
    for i in range(env.rows):
        for j in range(env.columns):
            best_a = None
            best_val = -1e9
            for a in env.actions:
                trans = env.get_transition_distribution((i,j), a)
                expected_return = 0.0
                for p, s_next in trans:
                    r = env.get_reward(s_next)
                    expected_return += p * (r + gamma * avg_value[s_next[0]][s_next[1]])
                if expected_return > best_val:
                    best_val = expected_return
                    best_a = a
            learned_policy[i][j] = best_a
    env.print_policy(learned_policy)

    print('Final MSE: ', f'{average_mse_values[-1]:.4f}')
    env.print_value_function(avg_value)


def run_episodic_n_step_sarsa_variation(env_class,
                            alpha=0.01,
                            gamma=0.925,
                            epsilon=0.05,
                            episode_count=5000,
                            average_run_count=10):
    env = env_class()
    episodes = np.arange(1, episode_count + 1)

    plt.figure()

    for n_val in [1,2,4,8]:
        all_mse = np.zeros((average_run_count, episode_count))

        for run_idx in tqdm(range(average_run_count),
                            desc=f"{env_class.__name__} n={n_val}"):
            agent = EpisodicNStepSarsaAgent(env=env,
                                            alpha=alpha,
                                            gamma=gamma,
                                            epsilon=epsilon,n=n_val)

            for ep in range(episode_count):
                agent.run_episode()
                agent.update_mse()
                all_mse[run_idx, ep] = agent.mse_values[-1]

        mean_mse = all_mse.mean(axis=0)
        std_mse = all_mse.std(axis=0)

        plt.plot(episodes, mean_mse, label=f"n={n_val}")
        plt.fill_between(episodes,
                         mean_mse - std_mse,
                         mean_mse + std_mse,
                         alpha=0.15)

    plt.xlabel("Episodes")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figs/{env_class.__name__}_EpisodicNStepSarsaAgent_n_Variation_MSE.png")
    plt.close()
    

if __name__ == "__main__":
    
    ## EpisodicNStepSarsaAgent (n=4)

    # run_grid(env_class=Grid687Env,agent_class=EpisodicNStepSarsaAgent, alpha=0.01, gamma=0.925, epsilon=0.05,episode_count=10000, average_run_count=20)
    # run_grid(env_class=CatVsMonsterEnv,agent_class=EpisodicNStepSarsaAgent, alpha=0.05, gamma=0.925, epsilon=0.05,episode_count=10000, average_run_count=20)
    # run_mountain_car(agent_class=EpisodicNStepSarsaAgent, episode_count=500, average_run_count=50,alpha=0.025, gamma=1, epsilon=0.05)
    
    ## TrueOnlineSarsaAgent (lambda = 0.8)

    # run_grid(env_class=Grid687Env,agent_class=TrueOnlineSarsaAgent, alpha=0.01, gamma=0.925, epsilon=0.05,episode_count=10000, average_run_count=20)
    # run_grid(env_class=CatVsMonsterEnv,agent_class=TrueOnlineSarsaAgent, alpha=0.05, gamma=0.925, epsilon=0.05,episode_count=10000, average_run_count=20)
    # run_mountain_car(agent_class=TrueOnlineSarsaAgent, episode_count=500, average_run_count=50,alpha=0.025, gamma=1, epsilon=0.05)
   
    ## One-step Actor-Critic

    # run_one_step_actor_critic(env_class=CatVsMonsterEnv, alpha_theta=0.005, alpha_w=0.005, gamma=0.925,episode_count=20000, average_run_count=20)
    # run_one_step_actor_critic(env_class=Grid687Env, alpha_theta=0.005, alpha_w=0.005, gamma=0.925,episode_count=20000, average_run_count=20)
    # run_mountain_car(agent_class=OneStepActorCriticAgent, episode_count=500, average_run_count=50,alpha=None, gamma=1, epsilon=None,alpha_theta=0.025, alpha_w=0.025)

    ## Episodic N-step variation
    # run_episodic_n_step_sarsa_variation(env_class=Grid687Env)
    pass
