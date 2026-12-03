import math, time
from datetime import timedelta
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GaussianActor(nn.Module):
    def __init__(self, state_size, action_size, actor_param):
        super(GaussianActor, self).__init__()

        assert actor_param['num_layer'] > 1

        layers = []
        layers.append(nn.Linear(state_size, actor_param['num_width']))
        layers.append(nn.ReLU())
        for _ in range(1,actor_param['num_layer']-1):
            layers.append(nn.Linear(actor_param['num_width'], actor_param['num_width']))
            layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)
        self.mu = nn.Linear(actor_param['num_width'], action_size)
        self.log_std = nn.Linear(actor_param['num_width'], action_size)
        return

    def forward(self, state):
        x = self.network(state)
        mu = self.mu(x)
        # Clip log_std to keep training stable
        log_std = torch.clamp(self.log_std(x), -20, 2)
        std = torch.exp(log_std)
        return mu, std

    def sample(self, state):
        mu, std = self.forward(state)
        dist = Normal(mu, std)
        raw_action = dist.sample()
        action = torch.tanh(raw_action)

        # Enforcing action bounds
        log_prob = dist.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        return action, raw_action, log_prob.sum(1, keepdim=True)

    def evaluate(self, state, raw_action):
        mu, std = self.forward(state)
        dist = Normal(mu, std)
        action = torch.tanh(raw_action)

        # Enforcing action bounds
        log_prob = dist.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(1, keepdim=True)


class Critic(nn.Module):
    def __init__(self, state_size, critic_param):
        super(Critic, self).__init__()

        assert critic_param['num_layer'] > 1

        layers = []
        layers.append(nn.Linear(state_size, critic_param['num_width']))
        layers.append(nn.ReLU())
        for _ in range(1,critic_param['num_layer']-1):
            layers.append(nn.Linear(critic_param['num_width'], critic_param['num_width']))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(critic_param['num_width'], 1))
        self.network = nn.Sequential(*layers)

        torch.rand(1)
        return

    def forward(self, state):
        return self.network(state)


class PPO:
    """
    Proximal Policy Optimization (PPO) based on Schulman et al. (arXiv'17).
    """
    param_dtype = {
        'max_iter': 'int',
        'num_parallel': 'int',
        'episode_step': 'int',
        'gamma': 'float',
        'epsilon': 'float',
        'lambda_coef': 'float',
        'max_grad_norm': 'float',
        'norm_adv': 'bool',
        'grad_step': 'int',
        'actor_param': {
            'num_layer': 'int',
            'num_width': 'int',
            'grad_freq': 'int',
            'learning_rate': 'float',
        },
        'critic_param': {
            'load_file': 'str',
            'num_layer': 'int',
            'num_width': 'int',
            'grad_freq': 'int',
            'learning_rate': 'float',
        },
    }

    def _correct_param_dtype(self, param, param_dtype):
        assert all(key in param.keys() for key in param_dtype.keys())

        out_param = dict()
        for key, value in param.items():
            if key not in param_dtype.keys():
                continue
            dtype = param_dtype[key]
            if dtype == 'bool':
                out_param.update({key: bool(value)})
            elif dtype == 'int':
                out_param.update({key: int(float(value))})
            elif dtype == 'float':
                out_param.update({key: float(value)})
            elif dtype == 'str':
                out_param.update({key: str(value)})
            elif isinstance(value, dict) and isinstance(dtype, dict):
                out_param.update({key: self._correct_param_dtype(value, dtype)})
            else:
                out_param.update({key: value})

        return out_param

    def __init__(self, env, **kwargs):
        self.env = env
        config_fixed = self._correct_param_dtype(kwargs, self.param_dtype)

        for key, value in config_fixed.items():
            self.__setattr__(key, value)

        assert self.num_parallel > 0
        assert self.episode_step > 0

        try:
            norm_search_arr = self.env.get_norm_search()
            self.min_search = norm_search_arr[0, :]
            self.max_search = norm_search_arr[1, :]
        except:
            self.min_search = -1 * np.ones(self.env.act_size)
            self.max_search =  1 * np.ones(self.env.act_size)

        self.actor = GaussianActor(self.env.obs_size, self.env.act_size, self.actor_param).to(device)
        self.critic = Critic(self.env.obs_size, self.critic_param).to(device)

        load_file = self.critic_param['load_file']
        if not load_file in (None, 'None', 'null', ''):
            print(f"PPO: Loading critic network from '{load_file}'")
            self.critic.load_state_dict(torch.load(load_file, map_location=device))

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_param['learning_rate'])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_param['learning_rate'])


        self.actor_losses = list()
        self.critic_losses = list()
        return

    def _clip_grad(self, parameters):
        if self.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
        return

    def policy_update(self, rollout):
        critic_loss = 0
        actor_loss  = 0

        print("PPO: Executing policy update ...")

        min_search = torch.FloatTensor(self.min_search).detach()
        max_search = torch.FloatTensor(self.max_search).detach()

        state       = rollout['state']
        raw_action  = rollout['raw_action']
        old_log_pi  = rollout['log_prob']
        value       = rollout['value']
        next_state  = rollout['next_state']
        reward      = rollout['reward']
        terminated  = rollout['terminated']

        # We collect parallel trajectories for single rollout, so advantage is basically
        # Q value - value of current state
        with torch.no_grad():
            next_value = self.critic(next_state)
            target = reward + (1 - terminated) * self.gamma * next_value # Q value
            advantage = target - value
            if self.norm_adv and advantage.numel() > 1:
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        assert self.grad_step > 0
        print(f"PPO: {self.grad_step} gradient steps used")
        g_step = self.grad_step

        print(f"PPO: Update actor and then critic")
        for g in range(g_step):
            print(f"PPO: Gradient step for actor/critic: ({g+1}/{g_step})     ", end="\r")

            if g % self.actor_param['grad_freq'] == 0:
                # new_log_pi is the actor NN to be updated
                new_action, new_log_pi = self.actor.evaluate(state, raw_action)
                ratio = torch.exp(new_log_pi - old_log_pi)
                unclipped = ratio * advantage
                clipped = torch.clamp(ratio, 1-self.epsilon, 1+self.epsilon) * advantage
                # Apply viol to prevent actor from going somewhere bad
                viol = torch.clamp( (new_action)-max_search, min=0.0) + \
                    torch.clamp(-(new_action)+min_search, min=0.0)
                viol_loss = self.lambda_coef * torch.linalg.norm(viol,ord=2,dim=1,keepdim=True)
                actor_loss = -(torch.min(unclipped, clipped) - viol_loss).mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self._clip_grad(self.actor.parameters())
                self.actor_optimizer.step()

            if g % self.critic_param['grad_freq'] == 0:
                current_V = self.critic(state)
                critic_loss = F.mse_loss(current_V, target)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self._clip_grad(self.critic.parameters())
                self.critic_optimizer.step()
        print( "\n")
        print(f"PPO: Critic loss: {critic_loss}")
        print(f"PPO: Actor loss: {actor_loss}")
        self.actor_losses.append(float(actor_loss))
        self.critic_losses.append(float(critic_loss))
        return

    def select_actions(self, states):
        with torch.no_grad():
            max_search = torch.FloatTensor(self.max_search).detach()
            min_search = torch.FloatTensor(self.min_search).detach()

            state = torch.FloatTensor(states)
            action, raw_action, log_prob = self.actor.sample(state)
            value = self.critic(state)

            env_action = torch.clamp(action, min=min_search, max=max_search)
            return env_action.cpu().numpy(), raw_action, log_prob, value

    def reset_time(self, mode):
        self.__setattr__(f'{mode}_start_time', time.perf_counter())
        return 0

    def get_time(self, mode):
        elapsed = int(time.perf_counter() - self.__getattribute__(f'{mode}_start_time'))
        return elapsed

    def train(self, history_buffer):
        self.reset_time('total')
        pass_time = 0
        sim_time = 0
        iter_time_dict = dict()

        sim        = 0
        iter       = 0
        pass_count = 0

        print( "PPO: Run initialization")
        print(
            f"\nPPO: *** " +
            f"Iter: 0 | " +
            f"Episode: 0 | " +
            f"Step: 0 | " +
            f"Sim: 0 ***"
        )
        self.reset_time('sim')
        info = self.env.reset()
        sim_time += self.get_time('sim')
        history_buffer.add(
            epi  = 0,
            iter = 0,
            sim  = 0,
            des  = info['des'][0],
            meas = info['meas'][0],
            rew  = info['rew'][0],
        )
        if info['rew'][0] >= 0:
            print(f"PPO: Congratulations! Spec met at iter 0 (sim 0)!")
            if pass_count == 0:
                pass_time = self.get_time('total')
            pass_count += 1

        # Every trajectory starts from the same init state
        # Go back to init state if there is reset
        init_obs = np.array(info['obs'][0], dtype=float)
        states   = np.tile(init_obs.reshape(1,-1), (self.num_parallel, 1))
        steps    = np.ones(self.num_parallel, dtype=int)
        episodes = np.zeros(self.num_parallel, dtype=int)

        max_iter = self.max_iter
        iter += 1
        while iter <= max_iter:
            sim_start = sim + 1
            sim_end   = sim + self.num_parallel

            if self.num_parallel == 1:
                sim_str = f"Sim: {sim_start}"
            else:
                sim_str = f"Sim: {sim_start}~{sim_end}"
            print(
                f"\nPPO: *** " +
                f"Iter: {iter} | " +
                f"Episode: {int(np.sum(episodes))} | " +
                f"Step: {int(np.min(steps))}~{int(np.max(steps))} | " +
                f"{sim_str} | " +
                f"Pass: {pass_count} | " +
                f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
            )

            # PPO is on-policy: no need for uniform samples
            print(f"PPO: Select action using stochastic policy")
            actions, raw_actions, log_probs, values = self.select_actions(states)
            rollout = dict(
                state      = torch.FloatTensor(states),
                raw_action = raw_actions,
                log_prob   = log_probs,
                value      = values,
            )

            self.reset_time('sim')
            info = self.env.step(actions)
            sim_time += self.get_time('sim')
            print("PPO: Store current result into history buffer")
            for i in range(self.num_parallel):
                history_buffer.add(
                    epi  = int(episodes[i]),
                    iter = iter            ,
                    sim  = sim+i+1         ,
                    des  = info['des'][i]  ,
                    meas = info['meas'][i] ,
                    rew  = info['rew'][i]  ,
                )

            rewards     = np.asarray(info['rew'], dtype=float).reshape(-1)
            next_states = np.asarray(info['obs'], dtype=float)
            terminated  = np.zeros(self.num_parallel)
            truncated   = np.zeros(self.num_parallel)
            for i in range(self.num_parallel):
                if rewards[i] >= 0:
                    print(f"PPO: Congratulations! Spec met at iter {iter} (sim {sim+i+1})!")
                    if pass_count == 0:
                        pass_time = self.get_time('total')
                    pass_count += 1
                    terminated[i] = 1
                elif steps[i] >= self.episode_step:
                    print(f"PPO: Warning! Trajectory {i} reaches terminal state. Run reset")
                    truncated[i] = 1

            rollout.update(
                next_state = torch.FloatTensor(next_states),
                reward     = torch.FloatTensor(rewards).unsqueeze(1),
                terminated = torch.FloatTensor(terminated).unsqueeze(1),
            )
            self.policy_update(rollout)

            for i in range(self.num_parallel):
                if terminated[i] or truncated[i]:
                    states[i]    = init_obs
                    steps[i]     = 1
                    episodes[i] += 1
                else:
                    states[i] = next_states[i]
                    steps[i] += 1

            iter_time = self.get_time('total')
            print(f"PPO: Iter {iter:d} finished at {str(timedelta(seconds=iter_time))}")
            iter_time_dict.update({iter: iter_time})

            sim  += self.num_parallel
            iter += 1

        total_time = self.get_time('total')
        return sim_time, pass_time, total_time, iter_time_dict

    def save_critic(self, file_str=None): # .pth
        if not file_str is None:
            print(f"PPO: Saving critic network to '{file_str}'")
            torch.save(self.critic.state_dict(), file_str)
        else: pass
        return
