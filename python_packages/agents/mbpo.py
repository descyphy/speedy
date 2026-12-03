import math, time
from datetime import timedelta
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from buffers.replay_buffer import ReplayBuffer


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# From SAC
class GaussianActor(nn.Module):
    def __init__(self, state_size, action_size, actor_param):
        super(GaussianActor, self).__init__()

        layers = []
        layers.append(nn.Linear(state_size, actor_param['num_width']))
        for _ in range(1, actor_param['num_layer'] - 1):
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
        raw_action = dist.rsample()  # Reparameterization trick
        action = torch.tanh(raw_action)

        # Enforcing action bounds
        log_prob = dist.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(1, keepdim=True)


# From SAC
class TwinCritic(nn.Module):
    def __init__(self, state_size, action_size, critic_param):
        super(TwinCritic, self).__init__()

        assert critic_param['num_layer'] > 1

        layers1 = []
        layers1.append(nn.Linear(state_size + action_size, critic_param['num_width']))
        for i in range(1, critic_param['num_layer']):
            if i == critic_param['num_layer'] - 1:
                layers1.append(nn.Linear(critic_param['num_width'], 1))
            else:
                layers1.append(nn.Linear(critic_param['num_width'], critic_param['num_width']))
                layers1.append(nn.ReLU())
        self.network1 = nn.Sequential(*layers1)

        layers2 = []
        layers2.append(nn.Linear(state_size + action_size, critic_param['num_width']))
        for i in range(1, critic_param['num_layer']):
            if i == critic_param['num_layer'] - 1:
                layers2.append(nn.Linear(critic_param['num_width'], 1))
            else:
                layers2.append(nn.Linear(critic_param['num_width'], critic_param['num_width']))
                layers2.append(nn.ReLU())
        self.network2 = nn.Sequential(*layers2)

        torch.rand(1)
        return

    def forward(self, state, action):
        q1 = self.network1(torch.cat([state, action], dim=1))
        q2 = self.network2(torch.cat([state, action], dim=1))
        return q1, q2


# MBPO-specific
class ProbMLP(nn.Module):
    def __init__(self, obs_size, act_size, num_layer, num_width):
        super().__init__()
        self.obs_size = obs_size
        in_dim = obs_size + act_size
        out_dim = obs_size + 1
        layers = [nn.Linear(in_dim, num_width), nn.ReLU()]
        for _ in range(num_layer - 2):
            layers += [nn.Linear(num_width, num_width), nn.ReLU()]
        self.body = nn.Sequential(*layers)
        self.mean_head = nn.Linear(num_width, out_dim)
        self.logvar_head = nn.Linear(num_width, out_dim)
        self.max_logvar = nn.Parameter(torch.ones(out_dim) * 0.5)
        self.min_logvar = nn.Parameter(torch.ones(out_dim) * -10.0)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        h = self.body(x)
        mean = self.mean_head(h)
        logvar = self.logvar_head(h)
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar


# MBPO-specific
class EnsembleDynamics(nn.Module):
    def __init__(self, obs_size, act_size, mp):
        super().__init__()
        self.obs_size = obs_size
        self.out_dim = obs_size + 1
        self.ensemble_size = mp['ensemble_size']
        self.num_elites = min(mp['num_elites'], self.ensemble_size)
        self.members = nn.ModuleList([
            ProbMLP(obs_size, act_size, mp['num_layer'], mp['num_width'])
            for _ in range(self.ensemble_size)
        ]).to(device)
        self.opt = torch.optim.Adam(self.parameters(), lr=mp['learning_rate'])
        self.elites = list(range(self.ensemble_size))

    @staticmethod
    def _nll(mean, logvar, target): # Negative log likelihood. logvar means log variance
        # -log(p) = 0.5*log(sigma^2) + 0.5 * (target - mean)^2 / sigma^2 + const
        inv_var = torch.exp(-logvar)
        return (((mean - target) ** 2) * inv_var + logvar).mean()

    def fit(self, sample_fn, model_batch, grad_steps):
        self.train()
        for _ in range(grad_steps):
            s, a, ns, r, _ = sample_fn(model_batch)
            # Predict [delta_state, reward]
            y = torch.cat([ns - s, r], dim=1)
            loss = 0.0
            for m in self.members:
                idx = torch.randint(0, s.shape[0], (s.shape[0],), device=device)
                mean, logvar = m(s[idx], a[idx])
                loss = loss + self._nll(mean, logvar, y[idx])
            self.opt.zero_grad(); loss.backward(); self.opt.step()

        self.eval()
        with torch.no_grad():
            s, a, ns, r, _ = sample_fn(model_batch)
            y = torch.cat([ns - s, r], dim=1)
            val = []
            for m in self.members:
                mean, _ = m(s, a)
                val.append(F.mse_loss(mean, y).item())
        self.elites = list(np.argsort(val)[: self.num_elites])
        print(f"MBPO(model): val MSE per member = "
              f"[{', '.join(f'{v:.5f}' for v in val)}] | elites = {self.elites}")

    @torch.no_grad()
    def predict(self, state, action):
        # Compute only the elite members (not all ensemble members)
        # Output mean of the randomly-sampled member
        n = state.shape[0]
        means, logvars = [], []
        for e in self.elites:
            mean, logvar = self.members[e](state, action); means.append(mean); logvars.append(logvar)
        means = torch.stack(means); logvars = torch.stack(logvars)
        pick = torch.tensor(np.random.randint(0, len(self.elites), size=n), device=device)
        rows = torch.arange(n, device=device)
        mean = means[pick, rows]; logvar = logvars[pick, rows]
        out = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        next_state = state + out[:, : self.obs_size]
        reward = out[:, self.obs_size:]
        return next_state, reward


class MBPO:
    """
    Model-Based Policy Optimization (MBPO) built on SAC, based on Janner et al.
    (NeurIPS'19).
    """
    param_dtype = {
        'max_iter': 'int',
        'start_iter': 'int',
        'episode_step': 'int',
        'gamma': 'float',
        'tau': 'float',
        'alpha': 'float',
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
        'real_ratio': 'float',
        'model_train_freq': 'int',
        'rollout_length': 'int',
        'rollout_batch': 'int',
        'model_buffer_size': 'int',
        'model_param': {
            'ensemble_size': 'int',
            'num_elites': 'int',
            'num_layer': 'int',
            'num_width': 'int',
            'learning_rate': 'float',
            'model_batch': 'int',
            'model_grad_steps': 'int',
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

        try:
            norm_search_arr = self.env.get_norm_search()
            self.min_search = norm_search_arr[0, :]
            self.max_search = norm_search_arr[1, :]
        except:
            self.min_search = -1 * np.ones(self.env.act_size)
            self.max_search = 1 * np.ones(self.env.act_size)

        self.actor = GaussianActor(self.env.obs_size, self.env.act_size, self.actor_param).to(device)
        self.critic = TwinCritic(self.env.obs_size, self.env.act_size, self.critic_param).to(device)
        self.critic_target = TwinCritic(self.env.obs_size, self.env.act_size, self.critic_param).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_param['learning_rate'])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_param['learning_rate'])

        self.replay_buffer = ReplayBuffer(self.env.obs_size, self.env.act_size, self.replay_buffer_size)

        self.model = EnsembleDynamics(self.env.obs_size, self.env.act_size, self.model_param)
        self.model_buffer = ReplayBuffer(self.env.obs_size, self.env.act_size, self.model_buffer_size)
        self._update_calls = 0
        self._model_trained = False
        self._model_ready = False

        self.actor_losses = list()
        self.critic_losses = list()
        return

    def train_model(self):
        print("MBPO: training dynamics ensemble ...")
        self.model.fit(self.replay_buffer.sample,
                       self.model_param['model_batch'],
                       self.model_param['model_grad_steps'])
        self._model_trained = True

    @torch.no_grad()
    def rollout_model(self):
        min_s = torch.FloatTensor(self.min_search)
        max_s = torch.FloatTensor(self.max_search)
        state, *_ = self.replay_buffer.sample(self.rollout_batch)
        alive = torch.ones(state.shape[0], dtype=torch.bool, device=device)
        for _ in range(self.rollout_length):
            if alive.sum() == 0:
                break
            idx = torch.where(alive)[0]
            s = state[idx]
            action, _ = self.actor.sample(s)
            action = torch.clamp(action, min=min_s, max=max_s)
            next_s, reward = self.model.predict(s, action)
            done = (reward >= 0).float()
            # Store synthetic transitions
            s_np, a_np = s.cpu().numpy(), action.cpu().numpy()
            ns_np, r_np, d_np = next_s.cpu().numpy(), reward.cpu().numpy(), done.cpu().numpy()
            for i in range(s_np.shape[0]):
                self.model_buffer.add(state=s_np[i], action=a_np[i],
                                      next_state=ns_np[i], reward=float(r_np[i, 0]),
                                      done=int(d_np[i, 0]))
            self._model_ready = True
            # Continue only non-terminated trajectories
            state = state.clone(); state[idx] = next_s
            still = idx[(done[:, 0] == 0)]
            new_alive = torch.zeros_like(alive); new_alive[still] = True
            alive = new_alive

    # Sample a real/model mixture for the SAC update
    def _sample_mixed(self, batch_size):
        if not self._model_ready:
            return self.replay_buffer.sample(batch_size)
        n_real = max(1, int(self.real_ratio * batch_size))
        n_model = batch_size - n_real
        rs = self.replay_buffer.sample(n_real)
        ms = self.model_buffer.sample(n_model)
        return tuple(torch.cat([r, m], dim=0) for r, m in zip(rs, ms))

    def policy_update(self):
        critic_loss = 0
        actor_loss = 0

        print("MBPO: Executing policy update ...")

        if self._update_calls % self.model_train_freq == 0:
            self.train_model()
            self.model_buffer = ReplayBuffer(self.env.obs_size, self.env.act_size, self.model_buffer_size)
            self._model_ready = False
        self._update_calls += 1
        if self._model_trained:
            self.rollout_model()

        min_search = torch.FloatTensor(self.min_search).detach()
        max_search = torch.FloatTensor(self.max_search).detach()

        assert self.grad_step > 0
        print(f"MBPO: {self.grad_step} gradient steps used")
        g_step = self.grad_step

        print(f"MBPO: Update critic and then actor (real+model mixture)")
        for g in range(g_step):
            print(f"MBPO: Gradient step for critic/actor: ({g+1}/{g_step})     ", end="\r")
            state, action, next_state, reward, done = self._sample_mixed(self.batch_size)

            if g % self.critic_param['grad_freq'] == 0:
                with torch.no_grad():
                    next_action, next_log_pi = self.actor.sample(next_state)
                    target_Q1, target_Q2 = self.critic_target(next_state, next_action)
                    # Use min to avoid overestimation
                    target_V = torch.min(target_Q1, target_Q2) - self.alpha * next_log_pi
                    target_Q = reward + ((1 - done) * self.gamma * target_V)

                current_Q1, current_Q2 = self.critic(state, action)
                critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()

            if g % self.actor_param['grad_freq'] == 0:
                sampled_action, log_pi = self.actor.sample(state)
                q1, q2 = self.critic(state, sampled_action)
                # Apply viol to prevent actor from going somewhere bad
                viol = torch.clamp((sampled_action) - max_search, min=0.0) + \
                    torch.clamp(-(sampled_action) + min_search, min=0.0)
                viol_loss = self.lambda_coef * torch.linalg.norm(viol, ord=2, dim=1)
                # Use min to avoid overestimation
                actor_loss = (self.alpha * log_pi - torch.min(q1, q2) + viol_loss).mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # Soft update
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                    tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        
        print("\n")
        print(f"MBPO: Critic loss: {critic_loss}")
        print(f"MBPO: Actor loss: {actor_loss}")
        self.actor_losses.append(actor_loss)
        self.critic_losses.append(critic_loss)
        return

    def select_action(self, state):
        with torch.no_grad():
            max_search = torch.FloatTensor(self.max_search).detach()
            min_search = torch.FloatTensor(self.min_search).detach()

            action, _ = self.actor.sample(torch.FloatTensor(state).unsqueeze(0))
            action = torch.clamp(action, min=min_search, max=max_search)
            return action.cpu().numpy()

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
        episode    = 0
        step       = 0
        iter       = 0
        pass_count = 0

        print("MBPO: Run initialization")
        print(
            f"\nMBPO: *** " +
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
            print(f"MBPO: Congratulations! Spec met at iter 0 (sim 0)!")
            if pass_count == 0:
                pass_time = self.get_time('total')
            pass_count += 1

        max_iter = self.max_iter
        start_iter = self.start_iter
        iter += 1
        step += 1
        sim  += 1
        state = info['obs'][0]
        while iter <= max_iter:
            if iter >= start_iter:
                self.policy_update()

            print(
                f"\nMBPO: *** " +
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
                print("MBPO: Select action using uniform distribution")
                action = np.random.uniform(low=self.min_search, high=self.max_search, size=(1, self.env.act_size))
            else:
                print(f"MBPO: Select action using stochastic policy")
                action = self.select_action(state)

            self.reset_time('sim')
            info = self.env.step(action)
            sim_time += self.get_time('sim')
            print("MBPO: Store current result into history buffer")
            history_buffer.add(
                epi  = episode        ,
                iter = iter           ,
                sim  = sim            ,
                des  = info['des'][0] ,
                meas = info['meas'][0],
                rew  = info['rew'][0] ,
            )

            if info['rew'][0] >= 0:
                print(f"MBPO: Congratulations! Spec met at iter {iter} (sim {sim})!")
                if pass_count == 0:
                    pass_time = self.get_time('total')
                pass_count += 1

            print("MBPO: Store current transition into replay buffer")
            self.replay_buffer.add(
                state = state,
                action = info['act'][0],
                next_state = info['obs'][0],
                reward = info['rew'][0],
                done = 1 if step == self.episode_step else 0
            )

            if step == self.episode_step:
                print("MBPO: Warning! Reaches terminal state. Run reset")
                info = self.env.reset()
                episode += 1
                step = 0

            state = info['obs'][0]

            iter_time = self.get_time('total')
            print(f"MBPO: Iter {iter:d} finished at {str(timedelta(seconds=iter_time))}")
            iter_time_dict.update({iter: iter_time})

            step += 1
            sim  += 1
            iter += 1

        total_time = self.get_time('total')
        return sim_time, pass_time, total_time, iter_time_dict

    def save_critic(self, file_str=None):  # .pth
        if not file_str is None:
            print(f"MBPO: Saving critic network to '{file_str}'")
            torch.save(self.critic.state_dict(), file_str)
        else:
            pass
        return
