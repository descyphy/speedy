import math, time
from datetime import timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.func import grad_and_value, functional_call, stack_module_state, vmap
from buffers.replay_buffer import ReplayBufferKT, ReplayBufferNoState


# CUDA setup
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')
torch.set_num_threads(4)


# Actor and critic networks
class Actor(nn.Module):
    def __init__(self, init_action): # input init_action must be 1-D array
        super(Actor, self).__init__()
        self.mean = nn.Parameter(torch.FloatTensor(init_action))
        return

    def reset(self, new_action):
        with torch.no_grad():
            self.mean.copy_(torch.FloatTensor(new_action))
        return

    def forward(self):
        return self.mean


class Critic(nn.Module):
    def __init__(self, action_size, out_size, critic_param):
        # out_size is the environment observation/measurement size when
        # performance_modeling is True (predict measurements), or 1 when it
        # is False (predict the scalar reward directly).
        super(Critic, self).__init__()

        assert critic_param['num_layer'] > 1

        layers = []
        layers.append(nn.Linear(action_size, critic_param['num_width']))
        for i in range(1,critic_param['num_layer']):
            if i == critic_param['num_layer']-1:
                layers.append(nn.Linear(critic_param['num_width'], out_size))
            else:
                layers.append(nn.Linear(critic_param['num_width'], critic_param['num_width']))
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)
        torch.rand(1)
        return

    def forward(self, action):
        return self.network(action)


class Speedy(object):
    # Keyword parameters
    param_dtype = {
        'performance_modeling': 'bool',
        'dynamic_actors': 'bool',
        'max_sim': 'int',
        'max_iter': 'int',
        'num_parallel': 'int',
        'start_sim': 'int',
        'start_iter': 'int',
        'use_init_des': 'bool',
        'expl_noise': 'float',
        'expl_noise_decay': 'float',
        'expl_noise_min': 'float',
        'replay_buffer_size': 'int',
        'batch_size': 'int',
        'grad_step': 'int',
        'actor_param': {
            'no_expl_noise': 'bool',
            'num_action': 'int',
            'num_actor': 'int',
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

        # performance_modeling toggles between two flavors of the algorithm:
        #   True  -> "Speedy-PM":    critic predicts the measurement/observation
        #            vector and the reward is derived via env.get_rew_from_norm_meas.
        #   False -> "Speedy": critic predicts the scalar reward directly.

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
        self.actors = list()
        num_actor = self.actor_param['num_actor']
        for _ in range(num_actor):
            # Initialize actors within the normalized search range
            init_pos = np.random.uniform(low=self.min_search, high=self.max_search, size=self.env.act_size)
            actor = Actor(init_pos).to(device)
            # actor = torch.compile(actor)
            self.actors.append(actor)

        actor_params = list()
        for actor in self.actors:
            actor_params += list(actor.parameters())
        self.actor_optimizer = torch.optim.Adam(actor_params, lr=self.actor_param['learning_rate'])

        # Setup critic network. The output size depends on performance_modeling.
        critic_out_size = self.env.obs_size if self.performance_modeling else 1
        self.critic = Critic(self.env.act_size, critic_out_size, self.critic_param).to(device)
        # self.critic = torch.compile(self.critic)
        if self.critic_param['load_file'] != 'None':
            critic_state_dict = torch.load(self.critic_param['load_file'], map_location=device, weights_only=True)
            self.critic.load_state_dict(critic_state_dict)
        critic_params = self.critic.parameters()
        self.critic_optimizer = torch.optim.Adam(critic_params, lr=self.critic_param['learning_rate'])

        # Buffers. Store measurements (KT) or rewards (NoState) as the critic target.
        if self.performance_modeling:
            self.replay_buffer = ReplayBufferKT(self.env.act_size, self.env.obs_size, self.replay_buffer_size)
        else:
            self.replay_buffer = ReplayBufferNoState(self.env.act_size, self.replay_buffer_size)

        self.failure_tolerance = math.ceil(self.env.act_size / self.num_parallel)

        # Losses
        self.actor_losses = list()
        self.critic_losses = list()
        return

    def _critic_reward(self, actions):
        # Map critic output to a reward, honoring performance_modeling.
        critic_out = self.critic(actions)
        if self.performance_modeling:
            return self.env.get_rew_from_norm_meas(critic_out)
        return critic_out

    def _reward_from_target(self, targets):
        # Map a replay-buffer critic target (measurements or rewards) to a reward.
        if self.performance_modeling:
            return self.env.get_rew_from_norm_meas(targets)
        return targets

    def sample_from_replay_buffer(self, get_all=False):
        assert self.batch_size > 0
        if get_all:
            actions, targets = self.replay_buffer.sample(self.replay_buffer.size)
        else:
            actions, targets = self.replay_buffer.sample(self.batch_size)
        return actions, targets

    # Update actor/critic network parameters
    def _compute_actor_loss(self, params, buffers):
        actions = functional_call(self.actors[0], (params, buffers)).unsqueeze(0)
        q_mu = self._critic_reward(actions)
        return -q_mu

    def _compute_total_loss(self, params, buffers):
        losses = vmap(self._compute_actor_loss, in_dims=(0,0))(params, buffers)
        return losses.sum()

    def actor_update(self, min_search, max_search):
        params, buffers = stack_module_state(self.actors)

        grads, total_loss = grad_and_value(self._compute_total_loss)(params, buffers)
        self.actor_optimizer.zero_grad()
        for i, actor in enumerate(self.actors):
            actor.mean.grad = grads['mean'][i]
        self.actor_optimizer.step()

        # Clamp the points if reaching bounds
        with torch.no_grad():
            all_means = torch.stack([actor.mean for actor in self.actors])
            # min_search = torch.as_tensor(self.min_search, device=all_means.device).unsqueeze(0)
            # max_search = torch.as_tensor(self.max_search, device=all_means.device).unsqueeze(0)
            clamped_means = torch.clamp(all_means, min=min_search, max=max_search)
            for i, actor in enumerate(self.actors):
                actor.reset(clamped_means[i])

        actor_loss = float(total_loss.detach() / len(self.actors))
        return actor_loss

    def critic_update(self, actions, targets):
        actions = actions.detach()
        targets = targets.detach()

        current_Q = self.critic(actions)
        critic_loss = F.mse_loss(current_Q, targets)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return float(critic_loss.detach())

    def policy_update(self):
        critic_loss = 0
        actor_loss  = 0

        print("Speedy: Executing policy update ...")

        # Set up gradient steps
        assert self.grad_step > 0
        print(f"Speedy: {self.grad_step} gradient steps used")
        g_step = self.grad_step

        print(f"Speedy: Update critic and then actor")
        for g in range(g_step):
            print(f"Speedy: Gradient step for critic: ({g+1}/{g_step})     ", end="\r")
            # Accessing refactored dictionary keys: grad_freq
            if g % self.critic_param['grad_freq'] == 0:
                actions, targets = self.sample_from_replay_buffer()
                critic_loss = self.critic_update(actions, targets)
        print( "\n")

        num_actor = self.actor_param['num_actor']
        # Use this if you want to make it more deterministic
        # actions, targets = self.sample_from_replay_buffer(get_all=True)

        # dynamic_actors=True is the original Speedy: actors are re-initialized from
        # the top history designs before each round of actor gradient steps. When
        # dynamic_actors=False we skip this re-initialization (this variant is called
        # Speedy-S) and let the actors continue from their previous positions.
        if self.dynamic_actors:
            print(f"Speedy: Dynamically re-initialize actors from top history designs")
            with torch.no_grad():
                actions, _ = self.sample_from_replay_buffer()
                # actions = torch.round(actions * (10**6)) / (10**6)
                actions = torch.unique(actions, dim=0)

                if actions.shape[0] > num_actor:
                    q_mu = self._critic_reward(actions).squeeze()
                    _, idx = torch.topk(q_mu, k=num_actor)
                    actions = actions[idx, :]

                # Re-initialize actors
                for i in range(actions.shape[0]):
                    self.actors[i].reset(actions[i])

        min_search = torch.FloatTensor(self.min_search).detach()
        max_search = torch.FloatTensor(self.max_search).detach()
        for g in range(g_step):
            print(f"Speedy: Gradient step for actor: ({g+1}/{g_step})     ", end="\r")
            if g % self.actor_param['grad_freq'] == 0:
                actor_loss = self.actor_update(min_search, max_search)
                # print(self.actors[0].mean)
        print( "\n")

        # For debugging - using refactored loss list names
        print(f"Speedy: Critic loss: {critic_loss}")
        print(f"Speedy: Actor loss: {actor_loss}")
        self.actor_losses.append(actor_loss)
        self.critic_losses.append(critic_loss)
        return

    def _select_single_action(self, params, buffers):
        actions = functional_call(self.actors[0], (params, buffers))
        return actions

    def select_actions(self):
        # Accessing refactored dictionary keys
        num_action = self.actor_param['num_action']
        num_actor = self.actor_param['num_actor']
        num_parallel = self.num_parallel

        if num_action * num_actor < num_parallel:
            raise ValueError(
                f"Speedy: Error! The product of 'num_action' and 'num_actor' "
                f"({num_action * num_actor}) must not be smaller than 'num_parallel' ({num_parallel})!"
            )

        with torch.no_grad():
            max_search = torch.FloatTensor(self.max_search).detach()
            min_search = torch.FloatTensor(self.min_search).detach()
            params, buffers = stack_module_state(self.actors)
            select_actions_vmap = vmap(self._select_single_action, in_dims=(0,0))
            base_actions = select_actions_vmap(params, buffers)

            # Shaping, adding noise, and clamping
            action_batch = base_actions.unsqueeze(1).repeat(1, num_action, 1)
            expl_noise_arr = torch.randn_like(action_batch) * self.expl_noise
            if self.actor_param['no_expl_noise']:
                expl_noise_arr[:, 0, :] = 0  # Keep one "pure" greedy action
            candidate_tensor = action_batch + expl_noise_arr

            # Flatten and clamp
            candidate_tensor = candidate_tensor.view(-1, self.env.act_size)
            candidate_tensor = torch.clamp(candidate_tensor, min=min_search, max=max_search)

            # Select best actions
            if num_action * num_actor > num_parallel:
                print("Speedy: Select top designs from critic")
                unique_candidate_tensor = candidate_tensor
                # unique_candidate_tensor = torch.round(candidate_tensor * (10**6)) / (10**6)
                unique_candidate_tensor = torch.unique(unique_candidate_tensor, dim=0)
                # Clean history actions
                q_values = self._critic_reward(unique_candidate_tensor)
                history_actions, _ = self.sample_from_replay_buffer(get_all=True)
                mask = torch.ones(unique_candidate_tensor.shape[0], dtype=torch.bool)
                # print(unique_candidate_tensor.shape)
                for test_idx in range(unique_candidate_tensor.shape[0]):
                    candidate = unique_candidate_tensor[test_idx]
                    if torch.isclose(history_actions, candidate, atol=1e-3).all(dim=1).any():
                        mask[test_idx] = False
                if not mask.any():
                    _, idx = torch.max(q_values)
                    unique_candidate_tensor = unique_candidate_tensor[idx].unsqueeze(0)
                else:
                    unique_candidate_tensor = unique_candidate_tensor[mask]
                # print(unique_candidate_tensor.shape)
                actual_k = min(num_parallel, unique_candidate_tensor.shape[0])
                q_values = self._critic_reward(unique_candidate_tensor).squeeze()
                _, top_idx = torch.topk(q_values, k=actual_k)

                if actual_k == num_parallel:
                    final_actions = unique_candidate_tensor[top_idx]
                else:
                    final_actions = torch.cat([unique_candidate_tensor[top_idx], unique_candidate_tensor[top_idx[:num_parallel-actual_k]]], dim=0)
            else:
                final_actions = candidate_tensor

            return final_actions.cpu().numpy()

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
        iter       = 0
        pass_count = 0
        failure_counter = 0

        # Collect init design into history buffer and replay buffer
        if self.use_init_des:
            print( "Speedy: Run initialization")
            print(
                f"\nSpeedy: *** " +
                f"Iter: 0 | " +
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
            if self.performance_modeling:
                self.replay_buffer.add(act=info['act'][0], obs=info['obs'][0])
            else:
                self.replay_buffer.add(act=info['act'][0], rew=info['rew'][0])
            if info['rew'][0] >= 0:
                print(f"Speedy: Congratulations! Spec met at iter 0 (sim 0)!")
                if pass_count == 0:
                    pass_time = self.get_time('total')
                pass_count += 1

        # Start the loop
        assert self.max_sim == 0 or self.max_iter == 0
        if self.max_sim == 0:
            assert self.max_iter > 0
            max_iter = self.max_iter
        if self.max_iter == 0:
            assert self.max_sim > 0
            max_iter = math.ceil(self.max_sim / self.num_parallel)
        # Select action randomly or according to policy
        assert self.start_sim == 0 or self.start_iter == 0
        if self.start_sim == 0:
            assert self.start_iter > 0
            start_iter = self.start_iter
        if self.start_iter == 0:
            assert self.start_sim > 0
            start_iter = math.ceil(self.start_sim / self.num_parallel)

        restart_iter = 1
        iter += 1
        while iter <= max_iter:
            sim_start = sim + 1
            sim_end   = sim + self.num_parallel

            # Train agent after collecting sufficient data
            if restart_iter >= start_iter:
                self.policy_update()

            if history_buffer.size == 0:
                if self.num_parallel == 1:
                    print(
                        f"\nSpeedy: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start} ***"
                    )
                else:
                    print(
                        f"\nSpeedy: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start}~{sim_end} *** "
                    )
            else:
                if self.num_parallel == 1:
                    print(
                        f"\nSpeedy: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start} | " +
                        f"Pass: {pass_count} | " +
                        f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                        f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                        f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
                    )
                else:
                    print(
                        f"\nSpeedy: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start}~{sim_end} | " +
                        f"Pass: {pass_count} | " +
                        f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                        f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                        f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
                    )

            if restart_iter < start_iter:
                print("Speedy: Select action using uniform distribution")
                actions = np.random.uniform(low=self.min_search, high=self.max_search, size=(self.num_parallel, self.env.act_size))
            else:
                print(f"Speedy: Select action using policy with noise sigma = {self.expl_noise:.4f}")
                if self.actor_param['no_expl_noise']:
                    print("Speedy: Warning! First action from each actor will not include exploration noise")
                actions = self.select_actions()
                self.expl_noise *= self.expl_noise_decay
                self.expl_noise = max([self.expl_noise, self.expl_noise_min])

            # Perform action and store result into history buffer
            self.reset_time('sim')
            info = self.env.step(actions)
            sim_time += self.get_time('sim')

            new_rewards = torch.FloatTensor(info['rew'])
            if restart_iter >= start_iter:
                _, targets = self.sample_from_replay_buffer(get_all=True)
                with torch.no_grad():
                    best_reward = torch.max(self._reward_from_target(targets).squeeze())
                if max(new_rewards) <= best_reward:
                    failure_counter += 1
                else:
                    failure_counter = 0
                print(f"Speedy: Failure count: {failure_counter}")
                if failure_counter >= self.failure_tolerance:
                    print("Speedy: Warning! Optimization converged! Reset optimization")
                    self.replay_buffer.reset()
                    failure_counter = 0
                    restart_iter = 0

            print("Speedy: Store current result into history buffer")
            for i in range(sim_end-sim_start+1):
                history_buffer.add(
                    epi  = sim+i+1        ,
                    iter = iter           ,
                    sim  = sim+i+1        ,
                    des  = info['des'][i] ,
                    meas = info['meas'][i],
                    rew  = info['rew'][i] ,
                )

                # Check if meet spec
                if info['rew'][i] >= 0:
                    print(f"Speedy: Congratulations! Spec met at iter {iter} (sim {sim+i+1})!")
                    if pass_count == 0:
                        pass_time = self.get_time('total')
                    pass_count += 1

            print("Speedy: Store current transition into replay buffer")
            for i in range(sim_end-sim_start+1):
                # Store data in replay buffer
                if self.performance_modeling:
                    self.replay_buffer.add(act=info['act'][i], obs=info['obs'][i])
                else:
                    self.replay_buffer.add(act=info['act'][i], rew=info['rew'][i])
            iter_time = self.get_time('total')
            print(f"Speedy: Iter {iter:d} finished at {str(timedelta(seconds=iter_time))}")
            iter_time_dict.update({iter: iter_time})

            restart_iter += 1
            sim  += self.num_parallel
            iter += 1

        total_time = self.get_time('total')
        return sim_time, pass_time, total_time, iter_time_dict

    def save_critic(self, file_str=None): # .pth
        if not file_str is None:
            print(f"Speedy: Saving critic network to '{file_str}'")
            torch.save(self.critic.state_dict(), file_str)
        else: pass
        return
