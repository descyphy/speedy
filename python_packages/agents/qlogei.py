# TURBO implementation based on the tutorial from Botorch
# https://github.com/meta-pytorch/botorch/blob/main/tutorials/turbo_1/turbo_1.ipynb

import math, time
from datetime import timedelta
import numpy as np
import torch
import warnings
from gpytorch.constraints import Interval
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import qLogExpectedImprovement
from botorch.exceptions import BadInitialCandidatesWarning
from botorch.models.transforms.input import Normalize # Useful for auto-scaling
from botorch.models.transforms.outcome import Standardize # Replaces manual normalization
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.test_functions.synthetic import SyntheticTestFunction
from buffers.replay_buffer import ReplayBufferNoState


warnings.filterwarnings("ignore", category=BadInitialCandidatesWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')
torch.set_num_threads(4)


class qLogEI(object):
    # Keyword parameters
    param_dtype = {
        'max_sim': 'int',
        'max_iter': 'int',
        'num_parallel': 'int',
        'start_sim': 'int',
        'start_iter': 'int',
        'num_restarts': 'int',
        'raw_samples': 'int',
        'replay_buffer_size': 'int',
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

    def __init__(
        self,
        env,
        **kwargs
    ):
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
        
        self.replay_buffer = ReplayBufferNoState(self.env.act_size, self.replay_buffer_size)
        return

    def sample_from_replay_buffer(self):
        actions, rewards = self.replay_buffer.sample(self.replay_buffer.size)
        return actions, rewards

    def policy_update_and_select_actions(self):
        print("qLogEI: Executing policy update ...")
        min_search = torch.FloatTensor(self.min_search).to(device=device, dtype=torch.double).detach()
        max_search = torch.FloatTensor(self.max_search).to(device=device, dtype=torch.double).detach()
        bounds = torch.stack([min_search, max_search])

        actions, rewards = self.sample_from_replay_buffer()
        actions = actions.to(device=device, dtype=torch.double)
        rewards = rewards.to(device=device, dtype=torch.double)
        train_rewards = (rewards - rewards.mean()) / rewards.std()
        
        print( "qLogEI: Setting up Gaussian process ...")
        likelihood = GaussianLikelihood(noise_constraint=Interval(1e-8, 1e-3)).to(device=device, dtype=torch.double)
        model = SingleTaskGP(
            actions,
            train_rewards,
            likelihood=likelihood,
            input_transform=Normalize(d=actions.shape[1], bounds=bounds),
            outcome_transform=Standardize(m=1),
        ).to(device=device, dtype=torch.double)
        
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)

        print( "qLogEI: Creating acquisition function ...")
        log_ei = qLogExpectedImprovement(model, train_rewards.max())
        
        print( "qLogEI: Optimizing over acquisition ...")
        select_actions, _ = optimize_acqf(
            log_ei,
            bounds=bounds,
            q=self.num_parallel,
            num_restarts=self.num_restarts,
            raw_samples=self.raw_samples,
        )
        return select_actions.cpu().numpy()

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
            if history_buffer.size == 0:
                if self.num_parallel == 1:
                    print(
                        f"\nqLogEI: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start} ***"
                    )
                else:
                    print(
                        f"\nqLogEI: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start}~{sim_end} *** "
                    )
            else:
                if self.num_parallel == 1:
                    print(
                        f"\nqLogEI: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start} | " +
                        f"Pass: {pass_count} | " +
                        f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                        f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                        f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
                    )
                else:
                    print(
                        f"\nqLogEI: *** " +
                        f"Iter: {iter} | " +
                        f"Sim: {sim_start}~{sim_end} | " +
                        f"Pass: {pass_count} | " +
                        f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                        f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                        f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
                    )

            if iter < start_iter:
                print("qLogEI: Select action using uniform distribution")
                actions = np.random.uniform(low=self.min_search, high=self.max_search, size=(self.num_parallel, self.env.act_size))
            else:
                print(f"qLogEI: Select action using policy")
                actions = self.policy_update_and_select_actions()

            # Perform action and store result into history buffer
            self.reset_time('sim')
            info = self.env.step(actions)
            sim_time += self.get_time('sim')
            print("qLogEI: Store current result into history buffer")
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
                    print(f"qLogEI: Congratulations! Spec met at iter {iter} (sim {sim+i+1})!")
                    if pass_count == 0:
                        pass_time = self.get_time('total')
                    pass_count += 1

            print("qLogEI: Store current transition into replay buffer")
            for i in range(sim_end-sim_start+1):
                # Store data in replay buffer
                self.replay_buffer.add(
                    act = info['act'][i],
                    rew = info['rew'][i],
                )

            iter_time = self.get_time('total')
            print(f"qLogEI: Iter {iter:d} finished at {str(timedelta(seconds=iter_time))}")
            iter_time_dict.update({iter: iter_time})
            
            sim  += self.num_parallel
            iter += 1

        total_time = self.get_time('total')
        return sim_time, pass_time, total_time, iter_time_dict
        