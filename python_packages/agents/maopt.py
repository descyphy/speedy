import math, time
from datetime import timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import grad_and_value, stack_module_state, functional_call, vmap
from buffers.replay_buffer import ReplayBufferKT


# CUDA setup
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')
torch.set_num_threads(4)


# Actor and critic networks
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
        action = self.network(state)
        return action


class Critic(nn.Module):
    def __init__(self, state_size, action_size, perf_size, critic_param):
        super(Critic, self).__init__()

        assert critic_param['num_layer'] > 1

        layers = []
        layers.append(nn.Linear(state_size + action_size, critic_param['num_width']))
        for i in range(1,critic_param['num_layer']):
            if i == critic_param['num_layer']-1:
                layers.append(nn.Linear(critic_param['num_width'], perf_size))
            else:
                layers.append(nn.Linear(critic_param['num_width'], critic_param['num_width']))
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)
        torch.rand(1)
        return

    def forward(self, state, action):
        combined_input = torch.cat([state, action], dim=1)
        perf = self.network(combined_input)
        return perf


class MAOpt(object):
    # Keyword parameters
    param_dtype = {
        'max_sim': 'int',
        'max_iter': 'int',
        'num_parallel': 'int',
        'start_sim': 'int',
        'start_iter': 'int',
        'use_init_des': 'bool',
        'orig_reward': 'bool',
        'lambda_coef': 'float',
        'replay_buffer_size': 'int',
        'batch_size': 'int',
        'elite_size': 'int',
        'grad_step': 'int',
        'actor_param': {
            'num_actor': 'int',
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
            self.min_search = -1 * np.ones(self.env.act_size)
            self.max_search =  1 * np.ones(self.env.act_size)

        # Setup actor networks
        self.actors = list()
        num_actor = self.actor_param['num_actor']
        for _ in range(num_actor):
            # Initialize actors within the normalized search range
            self.actors.append(Actor(self.env.des_size, self.env.des_size, self.actor_param).to(device))
        actor_params = list()
        for actor in self.actors:
            actor_params += list(actor.parameters())
        self.actor_optimizer = torch.optim.Adam(actor_params, lr=self.actor_param['learning_rate'])

        # Setup critic networks
        self.critic = Critic(self.env.des_size, self.env.des_size, self.env.meas_size, self.critic_param).to(device)
        if self.critic_param['load_file'] != 'None':
            critic_state_dict = torch.load(self.critic_param['load_file'], map_location=device, weights_only=True)
            self.critic.load_state_dict(critic_state_dict)
        critic_params = self.critic.parameters()
        self.critic_optimizer = torch.optim.Adam(critic_params, lr=float(self.critic_param['learning_rate']))

        # Buffers
        self.replay_buffer = ReplayBufferKT(self.env.des_size, self.env.meas_size, self.replay_buffer_size)

        # Losses
        self.actor_losses = list()
        self.critic_losses = list()
        return

    def sample_from_replay_buffer(self):
        assert self.replay_buffer.size > 0
        actions, observations = self.replay_buffer.sample(self.replay_buffer.size)
        return actions, observations

    def create_pseudo_samples(self, actions, observations):
        # Convert inputs back to np
        norm_des = actions.cpu().numpy()
        norm_meas = observations.cpu().numpy()

        num_des = norm_des.shape[0]
        des_a = np.repeat(norm_des, num_des, axis=0)
        des_b = np.tile(norm_des, (num_des, 1))
        pseudo_des = np.stack([des_a, des_b], axis=1)
        pseudo_meas = np.tile(norm_meas, (num_des, 1))
        
        pseudo_des[:,1,:] = pseudo_des[:,1,:] - pseudo_des[:,0,:]
        return (
            torch.from_numpy(pseudo_des[:,0,:]).float().to(device),
            torch.from_numpy(pseudo_des[:,1,:]).float().to(device),
            torch.from_numpy(pseudo_meas).float().to(device),
        )

    # Update actor/critic network parameters
    def _compute_actor_loss(self, params, buffers, actions, min_search, max_search):
        delta_actions = functional_call(self.actors[0], (params, buffers), actions)
        viol = torch.clamp( (actions+delta_actions)-max_search, min=0.0) + \
               torch.clamp(-(actions+delta_actions)+min_search, min=0.0)
        viol_loss = self.lambda_coef * torch.linalg.norm(viol,ord=2,dim=1)
        if self.orig_reward:
            q_mu = self.env.get_rew_from_norm_meas_maopt(self.critic(actions, delta_actions))
        else:
            q_mu = self.env.get_rew_from_norm_meas(self.critic(actions, delta_actions))
        total_loss = q_mu - viol_loss
        return -total_loss.mean()

    def _compute_total_loss(self, params, buffers, actions, min_search, max_search):
        losses = vmap(self._compute_actor_loss, in_dims=(0,0,None,None,None))(params, buffers, actions, min_search, max_search)
        return losses.sum()

    def actor_update(self, actions):
        actions       = actions.detach()
        min_search = torch.FloatTensor(self.min_search).detach()
        max_search = torch.FloatTensor(self.max_search).detach()
        
        params, buffers = stack_module_state(self.actors)
        grads, total_loss = grad_and_value(self._compute_total_loss)(params, buffers, actions, min_search, max_search)
        
        self.actor_optimizer.zero_grad()
        for i, actor in enumerate(self.actors):
            for name, param in actor.named_parameters():
                functional_grad = grads[name][i]
                if param.grad is None:
                    param.grad = functional_grad.clone()
                else:
                    param.grad.copy_(functional_grad)
        self.actor_optimizer.step()

        actor_loss = float(total_loss.detach() / len(self.actors))
        return actor_loss

    def critic_update(self, actions, delta_actions, observations):
        actions       = actions.detach()
        delta_actions = delta_actions.detach()
        observations  = observations.detach()
        
        current_Q = self.critic(actions, delta_actions)
        critic_loss = F.mse_loss(current_Q, observations)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        return float(critic_loss.detach())

    def _sample_from_pseudo_samples(self, actions, delta_actions, observations):
        if self.batch_size >= actions.shape[0]:
            ind = torch.arange(actions.shape[0])
        else:
            ind = torch.randperm(actions.shape[0])[:self.batch_size]
        batch_actions = actions[ind]
        batch_delta_actions = delta_actions[ind]
        batch_observations = observations[ind]
        return batch_actions, batch_delta_actions, batch_observations

    def policy_update(self):
        critic_loss = 0
        actor_loss  = 0

        print("MAOpt: Executing policy update ...")

        # Set up gradient steps
        assert self.grad_step > 0
        print(f"MAOpt: {self.grad_step} gradient steps used")
        g_step = self.grad_step

        print(f"MAOpt: Update critic and then actor")
        orig_actions, orig_observations = self.sample_from_replay_buffer()
        actions, delta_actions, observations = self.create_pseudo_samples(orig_actions, orig_observations)
        
        for g in range(g_step):
            print(f"MAOpt: Gradient step for critic/actor: ({g+1}/{g_step})     ", end="\r")
            # Accessing refactored dictionary keys: grad_freq
            batch_tuple = self._sample_from_pseudo_samples(actions, delta_actions, observations)
            if g % self.critic_param['grad_freq'] == 0:
                critic_loss = self.critic_update(*batch_tuple)
            if g % self.actor_param['grad_freq'] == 0:
                actor_loss = self.actor_update(batch_tuple[0])
        print( "\n")

        # For debugging - using refactored loss list names
        print(f"MAOpt: Critic loss: {critic_loss}")
        print(f"MAOpt: Actor loss: {actor_loss}")
        self.actor_losses.append(actor_loss)
        self.critic_losses.append(critic_loss)
        return

    def create_elite_samples(self, actions, observations):        
        if self.orig_reward:
            q_mu = self.env.get_rew_from_norm_meas_maopt(observations).squeeze()
        else:
            q_mu = self.env.get_rew_from_norm_meas(observations).squeeze()
        if self.replay_buffer.size <= self.elite_size:
            _, idx = torch.topk(q_mu, k=self.replay_buffer.size)
        else:
            _, idx = torch.topk(q_mu, k=self.elite_size)
        return actions[idx]
    
    def _select_single_action(self, params, buffers, actions):
        delta_actions = functional_call(self.actors[0], (params, buffers), actions)
        if self.orig_reward:
            q_mu = self.env.get_rew_from_norm_meas_maopt(self.critic(actions, delta_actions))
        else:
            q_mu = self.env.get_rew_from_norm_meas(self.critic(actions, delta_actions))
        _, idx = torch.max(q_mu, dim=0)
        delta_action = torch.index_select(delta_actions, 0, idx)
        action = torch.index_select(actions, 0, idx)
        return action + delta_action

    def select_actions(self, elite_samples):
        print("MAOpt: Select top designs from elite samples")
        
        min_search = torch.FloatTensor(self.min_search).detach()
        max_search = torch.FloatTensor(self.max_search).detach()
        
        with torch.no_grad():
            params, buffers = stack_module_state(self.actors)
            select_actions_vmap = vmap(self._select_single_action, in_dims=(0,0,None))
            final_actions = select_actions_vmap(params, buffers, elite_samples)
            final_actions = final_actions[:,0,:]
            final_actions = torch.clamp(final_actions, min=min_search, max=max_search)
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

        # Collect init design into history buffer and replay buffer
        if self.use_init_des:
            print( "MAOpt: Run initialization")
            print(
                f"\nMAOpt: *** " +
                f"Iter: 0 | " +
                f"Sim: 0 ***"
            )
            self.reset_time('sim')
            if self.orig_reward:
                info = self.env.reset_maopt()
            else:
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
            self.replay_buffer.add(
                act = info['act'][0],
                obs = info['obs'][0],
            )
            if self.env.get_rew_from_norm_meas(info['obs'][0].reshape(1,-1)) >= 0:
                print(f"MAOpt: Congratulations! Spec met at iter 0 (sim 0)!")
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

        iter += 1
        while iter <= max_iter:
            sim_start = sim + 1
            sim_end   = sim + self.num_parallel

            # Train agent after collecting sufficient data
            if iter >= start_iter:
                self.policy_update()
            
            if history_buffer.size == 0:
                if self.num_parallel == 1:
                    print(
                        f"\nMAOpt: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start} ***"
                    )
                else:
                    print(
                        f"\nMAOpt: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start}~{sim_end} *** "
                    )
            else:
                if self.num_parallel == 1:
                    print(
                        f"\nMAOpt: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start} | " +
                        f"Pass: {pass_count} | " +
                        f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                        f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                        f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
                    )
                else:
                    print(
                        f"\nMAOpt: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start}~{sim_end} | " +
                        f"Pass: {pass_count} | " +
                        f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                        f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                        f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
                    )

            if iter < start_iter:
                print("MAOpt: Select action using uniform distribution")
                actions = np.random.uniform(low=self.min_search, high=self.max_search, size=(self.num_parallel, self.env.act_size))
            else:
                print(f"MAOpt: Select action using from elite buffer")
                actions, observations = self.sample_from_replay_buffer()
                elite_samples = self.create_elite_samples(actions, observations)
                actions = self.select_actions(elite_samples)

            # Perform action and store result into history buffer
            self.reset_time('sim')
            if self.orig_reward:
                info = self.env.step_maopt(actions)
            else:
                info = self.env.step(actions)
            sim_time += self.get_time('sim')
            print("MAOpt: Store current result into history buffer")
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
                if self.env.get_rew_from_norm_meas(info['obs'][i].reshape(1,-1)) >= 0:
                    print(f"MAOpt: Congratulations! Spec met at iter {iter} (sim {sim+i+1})!")
                    if pass_count == 0:
                        pass_time = self.get_time('total')
                    pass_count += 1

            print("MAOpt: Store current transition into replay buffer")
            for i in range(sim_end-sim_start+1):
                # Store data in replay buffer
                replay_kwargs = {
                    'act': info['act'][i],
                    'obs': info['obs'][i],
                }
                self.replay_buffer.add(**replay_kwargs)

            iter_time = self.get_time('total')
            print(f"MAOpt: Iter {iter:d} finished at {str(timedelta(seconds=iter_time))}")
            iter_time_dict.update({iter: iter_time})
            
            sim  += self.num_parallel
            iter += 1

        total_time = self.get_time('total')
        return sim_time, pass_time, total_time, iter_time_dict

    def save_critic(self, file_str=None): # .pth
        if not file_str is None:
            print(f"MAOpt: Saving critic network to '{file_str}'")
            torch.save(self.critic.state_dict(), file_str)
        else: pass
        return
    