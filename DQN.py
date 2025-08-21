import torch.nn as nn
import torch.optim as optim
from typing import NamedTuple, Tuple, Union
from collections import deque
import copy
import random
import numpy as np
import torch

 
 
class network(nn.Module):

    def __init__ (self,actionspace,
                  device=torch.device("cuda" if torch.cuda.is_available() else "cpu") ):
        super().__init__()
        self.device =  device

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),   
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        ).to(self.device)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(22528, 512),   
            nn.ReLU(),
            nn.Linear(512, actionspace)
        ).to(self.device)

    def preprocess(self, obs: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
 
        if isinstance(obs, np.ndarray):
            x = obs.astype(np.float32)
            if x.ndim == 3:
                x = x.transpose(2, 0, 1)
                x = x[None, ...]          
            elif x.ndim == 4:
                x = x.transpose(0, 3, 1, 2)
            else:
                raise ValueError(f"Unexpected ndarray ndim: {x.ndim}")
            t = torch.from_numpy(x)
        elif isinstance(obs, torch.Tensor):
            t = obs   
            if t.ndim == 3:
                t = t.unsqueeze(0)
        else:
            raise TypeError("obs must be np.ndarray or torch.Tensor")

        return t.to(self.device) / 255.0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
     
        x = self.conv(x)
        x = x.reshape(x.shape[0], -1) 
        return self.fc(x)   
     
 

class experience(NamedTuple):
    state: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_state: torch.Tensor
    done: torch.Tensor




class replay_buffer():
      
    def __init__(self,batch_size = 1,buffer_size=1000):
        self.batch_size = batch_size
        self.buffer = deque(maxlen = buffer_size)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
    def add(self,
            state: Union[np.ndarray, Tuple],
            action: int,
            reward :float,
            next_state: Union[np.ndarray, Tuple],
            done):
        self.buffer.append(( (state),(action),reward, (next_state),done))

    def get(self) -> experience:
    
        batch = random.sample(self.buffer, self.batch_size)
 
        states     = np.stack([x[0] for x in batch], axis=0).astype(np.uint8)   # (B, H, W, C)
        actions    = np.array([x[1] for x in batch], dtype=np.int64)            # (B,)
        rewards    = np.array([x[2] for x in batch], dtype=np.float32)          # (B,)
        next_states= np.stack([x[3] for x in batch], axis=0).astype(np.uint8)   # (B, H, W, C)
        dones      = np.array([x[4] for x in batch], dtype=np.bool_)            # (B,)

        return experience(states, actions, rewards, next_states, dones)
    
    def to_tensor(self, arr: Union[np.ndarray, Tuple]) -> torch.Tensor:
     
        x = np.asarray(arr, dtype=np.float32)
 
        if x.ndim == 3:
       
            x = np.transpose(x, (2, 0, 1))
            x = x[None, ...]          
        elif x.ndim == 4:
 
            x = np.transpose(x, (0, 3, 1, 2))
        else:
            raise ValueError(f"Unexpected input ndim: {x.ndim}")

        # ３）Tensor 化
        return torch.from_numpy(x).to(self.device)
        

 

class agent ():
     
    def __init__(self,action_space,timesteps):
        self.action_network = network(action_space)
        self.target_network= network(action_space)
        self.action_space = action_space
        self.max_buffer = 10000
        self.batch_size = 32
        self.replay = replay_buffer(batch_size=self.batch_size, buffer_size=self.max_buffer)
         
        self.data = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print (f"device : {self.device}")
        self.epsilon_start = 1.0
        self.epsilon_end = 0.1
        self.epsilon_decay = (self.epsilon_start - self.epsilon_end) / 250000
        self.epsilon = self.epsilon_start
        self.gamma =0.99
        self.lr  = 2.5 * 1e-4

        self.net_sync()
        self.optimizer = optim.Adam(self.action_network.parameters(), self.lr)
         

    def net_sync(self):
      
        self.target_network = copy.deepcopy(self.action_network)
        return 

    def update(self):
        if len(self.replay.buffer) < self.batch_size:
            return
            
        self.data = self.replay.get()

        states      = self.action_network.preprocess(self.data.state)        
        next_states = self.action_network.preprocess(self.data.next_state) 

        q_c = self.action_network(states)
        q   = q_c[torch.arange(self.batch_size), self.data.action]

        with torch.no_grad():
            next_q_c = self.target_network(next_states)
            next_q = next_q_c.max(1)[0]
            rewards = torch.from_numpy(self.data.reward).float().to(self.device)   
            dones   = torch.from_numpy(self.data.done.astype(np.float32)).to(self.device)   

            non_final = 1.0 - dones                                    
            target    = rewards + self.gamma * non_final * next_q        

        loss_function = nn.MSELoss()
        loss = loss_function(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
 
        return

    def add(self,observation,action,reward,next_observation,terminated):
        self.replay.add(observation,action,reward,next_observation,terminated)

    def set_epsilon(self) -> None:
        self.epsilon -= self.epsilon_decay
        self.epsilon = max(self.epsilon,self.epsilon_end)
        self.epsilon = min(self.epsilon,self.epsilon_start)

    
    def save_model(self,path='model.pth') -> None:
        torch.save(self.action_network.state_dict(), path)


    def select_action(self, observation: np.ndarray) -> int:
        state = self.action_network.preprocess(observation)  
        self.set_epsilon()
        if random.random() < self.epsilon:
            return random.randrange(self.action_space)

        with torch.no_grad():
            q_values = self.action_network(state)     
        return q_values.argmax(dim=1).item()
    
    def set_network(self,model_path ):
        self.action_network.load_state_dict(torch.load(model_path, map_location=self.device))