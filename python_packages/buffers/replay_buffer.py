import numpy as np
import torch


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')


class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=1e6):
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.reset()
        return

    def reset(self):
        self.state = np.zeros((self.max_size, self.state_dim))
        self.action = np.zeros((self.max_size, self.action_dim))
        self.next_state = np.zeros((self.max_size, self.state_dim))
        self.reward = np.zeros((self.max_size, 1))
        self.done = np.zeros((self.max_size, 1))
        return

    def add(self, state, action, next_state, reward, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        if batch_size >= self.size:
            ind = np.arange(self.size)
        else:
            ind = np.random.choice(self.size, size=batch_size, replace=False)
        return (
            torch.FloatTensor(self.state[ind]).to(device),
            torch.FloatTensor(self.action[ind]).to(device),
            torch.FloatTensor(self.next_state[ind]).to(device),
            torch.FloatTensor(self.reward[ind]).to(device),
            torch.FloatTensor(self.done[ind]).to(device),
        )
    

class ReplayBufferNoState():
    def __init__(self, act_size, max_size=int(1e6)):
        self.act_size = int(act_size)
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0

        self.reset()
        return

    def reset(self):
        self.act = np.zeros((self.max_size, self.act_size))
        self.rew = np.zeros((self.max_size, 1))
        return
    
    
    def add(self, act, rew):
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        return

    def sample(self, batch_size):
        if batch_size >= self.size:
            ind = np.arange(self.size)
        else:
            ind = np.random.choice(self.size, size=batch_size, replace=False)
        return (
            torch.FloatTensor(self.act[ind]).to(device),
            torch.FloatTensor(self.rew[ind]).to(device),
        )
    

class ReplayBufferKT():
    def __init__(self, act_size, obs_size, max_size=int(1e6)):
        self.act_size = int(act_size)
        self.obs_size = int(obs_size)
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0

        self.reset()
        return

    def reset(self):
        self.act = np.zeros((self.max_size, self.act_size))
        self.obs = np.zeros((self.max_size, self.obs_size))
        return
    
    def add(self, act, obs):
        self.act[self.ptr]  = act
        self.obs[self.ptr] = obs

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        return

    def sample(self, batch_size):
        if batch_size >= self.size:
            ind = np.arange(self.size)
        else:
            ind = np.random.choice(self.size, size=batch_size, replace=False)
        return (
            torch.FloatTensor(self.act[ind]).to(device),
            torch.FloatTensor(self.obs[ind]).to(device),
        )
    