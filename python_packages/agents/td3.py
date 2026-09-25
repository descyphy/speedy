import math, time
from datetime import timedelta
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from buffers.replay_buffer import ReplayBuffer


# CUDA setup
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')
torch.set_num_threads(4)


class Actor(nn.Module):
    def __init__(self, state_size, action_size, actor_param):
        super(Actor, self).__init__()

        assert actor_param['num_layer'] > 1

        layers = []
        layers.append(nn.Linear(state_size, actor_param['num_width']))
        for i in range(1,actor_param['num_layer']):
            if i == actor_param['num_layer']-1:
                layers.append(nn.Linear(actor_param['num_width'], action_size))
            else:
                layers.append(nn.Linear(actor_param['num_width'], actor_param['num_width']))
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)
        torch.rand(1)
        return

    def forward(self, state):
        action = torch.tanh(self.network(state))
        return action


class Critic(nn.Module):
    def __init__(self, state_size, action_size, critic_param):
        super(Critic, self).__init__()

        assert critic_param['num_layer'] > 1

        layers = []
        layers.append(nn.Linear(state_size + action_size, critic_param['num_width']))
        for i in range(1,critic_param['num_layer']):
            if i == critic_param['num_layer']-1:
                layers.append(nn.Linear(critic_param['num_width'], 1))
            else:
                layers.append(nn.Linear(critic_param['num_width'], critic_param['num_width']))
                # layers.append(nn.LeakyReLU(negative_slope=0.01))
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)
        torch.rand(1)
        return

    def forward(self, state, action):
        q = self.network(torch.cat([state, action], dim=1))
        return q


class TD3(object):
    # Keyword parameters
    param_dtype = {
        'max_iter': 'int',
        'start_iter': 'int',
        'episode_step': 'int',
        'expl_noise': 'float',
        'expl_noise_decay': 'float',
        'expl_noise_min': 'float',
        'gamma': 'float',
        'tau': 'float',
        'policy_noise': 'float',
        'policy_noise_clip': 'float',
        'lambda_coef': 'float',
        'replay_buffer_size': 'int',
        'batch_size': 'int',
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
        # Ensure all expected keys in the schema exist in the input parameters
        assert all(key in param.keys() for key in param_dtype.keys())

        # Set all hyperparameters
        out_param = dict()
        for key, value in param.items():
            if key not in param_dtype.keys():
                continue
            dtype = param_dtype[key]
            if dtype == 'bool':
                out_param.update({key: bool(value)})
            elif dtype == 'int':
                # Handle cases where scientific notation might be in the YAML (e.g., 1e6)
                out_param.update({key: int(float(value))})
            elif dtype == 'float':
                out_param.update({key: float(value)})
            elif dtype == 'str':
                out_param.update({key: str(value)})
            elif isinstance(value, dict) and isinstance(dtype, dict):
                # Recursive call for nested dictionaries (actor_param, critic_param)
                out_param.update({key: self._correct_param_dtype(value, dtype)})
            else:
                out_param.update({key: value})

        return out_param

    def __init__(self, env, **kwargs):
        self.env = env
        # Convert to correct dtype using refactored method and dictionary
        config_fixed = self._correct_param_dtype(kwargs, self.param_dtype)

        # Set all hyperparameters as attributes
        for key, value in config_fixed.items():
            self.__setattr__(key, value)

        # Get search range for actors
        try:
            norm_search_arr = self.env.get_norm_search()
            self.min_search = norm_search_arr[0, :]
            self.max_search = norm_search_arr[1, :]
        except:
            # Fallback using updated self.env.act_size property
            self.min_search = -1 * np.ones(self.env.act_size)
            self.max_search =  1 * np.ones(self.env.act_size)

        # Setup actor networks
        self.actor = Actor(self.env.obs_size, self.env.act_size, self.actor_param).to(device)
        self.actor_target = Actor(self.env.obs_size, self.env.act_size, self.actor_param).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_param['learning_rate'])

        self.critic1 = Critic(self.env.obs_size, self.env.act_size, self.critic_param).to(device)
        self.critic1_target = Critic(self.env.obs_size, self.env.act_size, self.critic_param).to(device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=self.critic_param['learning_rate'])

        # Second critic (TD3 twin critic) to reduce Q-value overestimation
        self.critic2 = Critic(self.env.obs_size, self.env.act_size, self.critic_param).to(device)
        self.critic2_target = Critic(self.env.obs_size, self.env.act_size, self.critic_param).to(device)
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=self.critic_param['learning_rate'])

        # Alias so 'optimize.py' can probe 'agent.critic' and save the critic, as it
        # does for DDPG/SAC. TD3 trains twins; 'critic1' is the one saved.
        self.critic = self.critic1

        # Buffers
        self.replay_buffer = ReplayBuffer(self.env.obs_size, self.env.act_size, self.replay_buffer_size)

        # Losses
        self.actor_losses = list()
        self.critic_losses = list()
        return

    # Update actor/critic network parameters
    def policy_update(self):
        critic_loss = 0
        actor_loss  = 0

        print("TD3: Executing policy update ...")

        min_search = torch.FloatTensor(self.min_search).detach()
        max_search = torch.FloatTensor(self.max_search).detach()

        # Set up gradient steps
        assert self.grad_step > 0
        print(f"TD3: {self.grad_step} gradient steps used")
        g_step = self.grad_step

        print(f"TD3: Update critic and then actor")
        for g in range(g_step):
            print(f"TD3: Gradient step for critic/actor: ({g+1}/{g_step})     ", end="\r")
            state, action, next_state, reward, done = self.replay_buffer.sample(self.batch_size)

            # 1. Update Critic
            if g % self.critic_param['grad_freq'] == 0:
                with torch.no_grad():
                    # Target policy smoothing: add clipped Gaussian noise to the
                    # target action, then keep it within the search range.
                    noise = (torch.randn_like(action) * self.policy_noise).clamp(
                        min=-self.policy_noise_clip, max=self.policy_noise_clip)
                    next_action = self.actor_target(next_state) + noise
                    next_action = torch.clamp(next_action, min=min_search, max=max_search)
                    # Clipped double-Q: use the min of the two target critics
                    target_Q1 = self.critic1_target(next_state, next_action)
                    target_Q2 = self.critic2_target(next_state, next_action)
                    target_Q = torch.min(target_Q1, target_Q2)
                    target_Q = reward + ((1-done) * self.gamma * target_Q)

                current_Q1 = self.critic1(state, action)
                current_Q2 = self.critic2(state, action)
                critic1_loss = F.mse_loss(current_Q1, target_Q)
                critic2_loss = F.mse_loss(current_Q2, target_Q)
                critic_loss = critic1_loss + critic2_loss

                self.critic1_optimizer.zero_grad()
                critic1_loss.backward()
                self.critic1_optimizer.step()

                self.critic2_optimizer.zero_grad()
                critic2_loss.backward()
                self.critic2_optimizer.step()

            # 2. Update Actor (Maximize the Critic's output)
            if g % self.actor_param['grad_freq'] == 0:
                new_action = self.actor(state)
                viol = torch.clamp( (new_action)-max_search, min=0.0) + \
                    torch.clamp(-(new_action)+min_search, min=0.0)
                viol_loss = self.lambda_coef * torch.linalg.norm(viol,ord=2,dim=1)
                actor_loss = -(self.critic1(state, new_action) - viol_loss).mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # 3. Soft Update Target Networks
                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

                for param, target_param in zip(self.critic1.parameters(), self.critic1_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

                for param, target_param in zip(self.critic2.parameters(), self.critic2_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        print( "\n")
        print(f"TD3: Critic loss: {critic_loss}")
        print(f"TD3: Actor loss: {actor_loss}")
        self.actor_losses.append(actor_loss)
        self.critic_losses.append(critic_loss)
        return

    def select_action(self, state):
        with torch.no_grad():
            max_search = torch.FloatTensor(self.max_search).detach()
            min_search = torch.FloatTensor(self.min_search).detach()

            # Shaping, adding noise, and clamping
            action = self.actor(torch.FloatTensor(state))
            expl_noise = torch.randn_like(action) * self.expl_noise
            action = action + expl_noise
            action = torch.clamp(action, min=min_search, max=max_search)
            return action.cpu().numpy()

    # Training (Run the whole RL algorithm)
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

        # Training over sims
        sim        = 0
        episode    = 0
        step       = 0
        iter       = 0
        pass_count = 0

        # Collect init design into history buffer and replay buffer
        print( "TD3: Run initialization")
        print(
            f"\nTD3: *** " +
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
            print(f"TD3: Congratulations! Spec met at iter 0 (sim 0)!")
            if pass_count == 0:
                pass_time = self.get_time('total')
            pass_count += 1

        # Start the loop
        max_iter = self.max_iter
        start_iter = self.start_iter
        iter += 1
        step += 1
        sim  += 1
        state = info['obs'][0]
        while iter <= max_iter:
            # Train agent after collecting sufficient data
            if iter >= start_iter:
                self.policy_update()

            print(
                f"\nTD3: *** " +
                f"Iter: {iter} | " +
                f"Episode: {episode} | " +
                f"Step: {step} | " +
                f"Sim: {sim} | " +
                f"Pass: {pass_count} | " +
                f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
            )

            if iter < start_iter:
                print("TD3: Select action using uniform distribution")
                action = np.random.uniform(low=self.min_search, high=self.max_search, size=(1, self.env.act_size))
            else:
                print(f"TD3: Select action using policy with noise sigma = {self.expl_noise:.4f}")
                action = self.select_action(state)
                self.expl_noise *= self.expl_noise_decay
                self.expl_noise = max([self.expl_noise, self.expl_noise_min])

            # Perform action and store result into history buffer
            self.reset_time('sim')
            info = self.env.step(action)
            sim_time += self.get_time('sim')
            print("TD3: Store current result into history buffer")
            history_buffer.add(
                epi  = episode        ,
                iter = iter           ,
                sim  = sim            ,
                des  = info['des'][0] ,
                meas = info['meas'][0],
                rew  = info['rew'][0] ,
            )

            # Check if meet spec
            if info['rew'][0] >= 0:
                print(f"TD3: Congratulations! Spec met at iter {iter} (sim {sim})!")
                if pass_count == 0:
                    pass_time = self.get_time('total')
                pass_count += 1

            print("TD3: Store current transition into replay buffer")
            # Store data in replay buffer
            self.replay_buffer.add(
                state = state,
                action = info['act'][0],
                next_state = info['obs'][0],
                reward = info['rew'][0],
                done = 1 if step == self.episode_step else 0
            )

            if step == self.episode_step:
                print("TD3: Warning! Reaches terminal state. Run reset")
                info = self.env.reset()
                episode += 1
                step = 0

            state = info['obs'][0]

            iter_time = self.get_time('total')
            print(f"TD3: Iter {iter:d} finished at {str(timedelta(seconds=iter_time))}")
            iter_time_dict.update({iter: iter_time})

            step += 1
            sim  += 1
            iter += 1

        total_time = self.get_time('total')
        return sim_time, pass_time, total_time, iter_time_dict

    def save_critic(self, file_str=None): # .pth
        if not file_str is None:
            print(f"TD3: Saving critic network to '{file_str}'")
            torch.save(self.critic1.state_dict(), file_str)
        else: pass
        return
