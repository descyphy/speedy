import math, time
from datetime import timedelta
import numpy as np
import torch
import warnings
from tabpfn import TabPFNRegressor
from buffers.replay_buffer import ReplayBufferNoState

warnings.filterwarnings("ignore", category=RuntimeWarning)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class CPN(object):
    """
    Circuit Prior Network (CPN) using TabPFN v3 and Direct Expected Improvement (DEI)
    based on Liu et al. (DAC '26).
    """
    param_dtype = {
        'max_sim': 'int',
        'max_iter': 'int',
        'start_sim': 'int',
        'start_iter': 'int',
        'replay_buffer_size': 'int',
        'num_candidates': 'int',  # Number of candidate points sampled (typically 1000-10000)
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

    def __init__(
        self,
        env,
        **kwargs
    ):
        self.env = env
        if 'num_candidates' not in kwargs:
            kwargs['num_candidates'] = 5000

        config_fixed = self._correct_param_dtype(kwargs, self.param_dtype)
        
        for key, value in config_fixed.items():
            self.__setattr__(key, value)
        
        # Get search boundaries
        try:
            norm_search_arr = self.env.get_norm_search()
            self.min_search = norm_search_arr[0, :]
            self.max_search = norm_search_arr[1, :]
        except:
            self.min_search = -1 * np.ones(self.env.act_size)
            self.max_search =  1 * np.ones(self.env.act_size)
        
        self.replay_buffer = ReplayBufferNoState(self.env.act_size, self.replay_buffer_size)
        
        print("CPN: Initializing TabPFN v3 surrogate model...")
        self.model = TabPFNRegressor(device=device)
        return

    def sample_from_replay_buffer(self):
        actions, rewards = self.replay_buffer.sample(self.replay_buffer.size)
        return actions, rewards

    def compute_dei(self, X_cand, f_best):
        """
        Computes Direct Expected Improvement (DEI) directly on TabPFN's discrete posterior.
        Eq. (8): DEI(x) = sum_{k=1}^K max(0, c_k - f*) * p_k(x)
        """
        # Obtain discrete posterior distributions. The 'full' output exposes the bar
        # distribution: 'logits' holds the per-bin scores, 'criterion' the bin borders.
        pred = self.model.predict(X_cand, output_type='full')

        logits  = pred['logits']
        borders = pred['criterion'].borders

        # p_k(x): softmax over the bin axis -> (num_candidates, K)
        logits = logits.detach().cpu().numpy() if isinstance(logits, torch.Tensor) else logits
        logits = logits.astype(np.float64)
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)

        # c_k: bin centers from the K+1 borders -> (K,)
        borders = borders.detach().cpu().numpy() if isinstance(borders, torch.Tensor) else borders
        borders = borders.astype(np.float64)
        bin_centers = 0.5 * (borders[:-1] + borders[1:])

        # Calculate improvement: max(0, c_k - f*)
        improvements = np.maximum(0.0, bin_centers - f_best)
        
        # Exact expected improvement under discrete posterior
        dei_scores = np.dot(probs, improvements)
        return dei_scores

    def policy_update_and_select_actions(self):
        print("CPN: Executing policy update with TabPFN v3...")
        actions, rewards = self.replay_buffer.sample(self.replay_buffer.size)
        
        X_train = actions.cpu().numpy() if isinstance(actions, torch.Tensor) else actions
        y_train = rewards.cpu().numpy().ravel() if isinstance(rewards, torch.Tensor) else rewards.ravel()

        # Incumbent value (best observed reward)
        f_best = np.max(y_train)

        # In-context fitting for TabPFN
        print("CPN: Updating TabPFN context buffer...")
        self.model.fit(X_train, y_train)

        print(f"CPN: Sampling {self.num_candidates} candidate points uniformly from design space...")
        # Randomly sample candidate pool
        X_cand = np.random.uniform(
            low=self.min_search, 
            high=self.max_search, 
            size=(self.num_candidates, self.env.act_size)
        )

        print("CPN: Calculating Direct Expected Improvement (DEI)...")
        dei_scores = self.compute_dei(X_cand, f_best)

        # Select single highest-scoring candidate point
        best_idx = np.argmax(dei_scores)
        selected_action = X_cand[best_idx : best_idx + 1]

        return selected_action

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

        assert self.max_sim == 0 or self.max_iter == 0
        if self.max_sim == 0:
            assert self.max_iter > 0
            max_iter = self.max_iter
        if self.max_iter == 0:
            assert self.max_sim > 0
            max_iter = self.max_sim

        assert self.start_sim == 0 or self.start_iter == 0
        if self.start_sim == 0:
            assert self.start_iter > 0
            start_iter = self.start_iter
        if self.start_iter == 0:
            assert self.start_sim > 0
            start_iter = self.start_sim

        iter += 1
        while iter <= max_iter:
            sim_count = sim + 1

            if history_buffer.size == 0:
                print(
                    f"\nCPN: *** " +
                    f"Iter: {iter} | " +
                    f"Sim: {sim_count} ***"
                )
            else:
                print(
                    f"\nCPN: *** " +
                    f"Iter: {iter} | " +
                    f"Sim: {sim_count} | " +
                    f"Pass: {pass_count} | " +
                    f"Best reward: {np.max(history_buffer.rew_buf):.6f} @ " +
                    f"Iter {history_buffer.iter_buf[np.argmax(history_buffer.rew_buf)]:d} " +
                    f"(sim {history_buffer.sim_buf[np.argmax(history_buffer.rew_buf)]:d}) ***"
                )

            if iter < start_iter:
                print("CPN: Select action using uniform distribution")
                actions = np.random.uniform(low=self.min_search, high=self.max_search, size=(1, self.env.act_size))
            else:
                print("CPN: Select action using CPN-DEI policy")
                actions = self.policy_update_and_select_actions()

            self.reset_time('sim')
            info = self.env.step(actions)
            sim_time += self.get_time('sim')
            print("CPN: Store current result into history buffer")
            
            history_buffer.add(
                epi  = sim + 1,
                iter = iter,
                sim  = sim + 1,
                des  = info['des'][0],
                meas = info['meas'][0],
                rew  = info['rew'][0],
            )

            if info['rew'][0] >= 0:
                print(f"CPN: Congratulations! Spec met at iter {iter} (sim {sim + 1})!")
                if pass_count == 0:
                    pass_time = self.get_time('total')
                pass_count += 1

            print("CPN: Store current transition into replay buffer")
            self.replay_buffer.add(
                act = info['act'][0],
                rew = info['rew'][0],
            )

            iter_time = self.get_time('total')
            print(f"CPN: Iter {iter:d} finished at {str(timedelta(seconds=iter_time))}")
            iter_time_dict.update({iter: iter_time})
            
            sim  += 1
            iter += 1

        total_time = self.get_time('total')
        return sim_time, pass_time, total_time, iter_time_dict