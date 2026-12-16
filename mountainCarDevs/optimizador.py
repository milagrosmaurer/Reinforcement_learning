import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from .utiles import DQN
import os
from pypdevs.infinity import INFINITY
from pypdevs.DEVS import AtomicDEVS
import numpy as np

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

class OptimizadorState:
    def __init__(self):
        self.policy_pesos = None
        self.sigma = INFINITY

class Optimizador(AtomicDEVS):
    def __init__(self, seed: int, carpeta: str, n_obs: int, n_actions: int,name: str ="Optimizador",gamma: float = 0.99, lr: float = 1e-3, N: int = 500, guardar_cada: int = 50):
        '''
        seed: semilla
        carpeta: carpeta de la corrida. Los checkpoints se guardan en <carpeta>/checkpoints/
        n_obs: cantidad de observaciones que tiene el entorno
        n_actions: cantidad de acciones que tiene el entorno
        name: nombre del atómico
        gamma: parámetro gamma (discount factor)
        lr: parámetro learning rate (de la red DQN)
        N: cantidad de optimizaciones realizadas a la red para hacer la copia de la policy net a la target net
        guardar_cada: cada cuántos episodios terminados se guarda un checkpoint de la policy net

        '''
        AtomicDEVS.__init__(self, name = name)
        torch.manual_seed(seed)
        self.state = OptimizadorState()
        self.policy_net = DQN(n_obs,n_actions).to(device = device)
        self.target_net = DQN(n_obs,n_actions).to(device = device)
        self.state.policy_pesos = self.policy_net.state_dict()
        self.gamma = gamma
        self.lr = lr
        self.pasos_actualizar = N
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr = self.lr)
        self.rng = np.random.default_rng(seed = seed)
        self.criterion = nn.SmoothL1Loss()
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.BATCH = self.addInPort("BATCH")
        self.TRANSICION = self.addInPort("TRANSICION")
        self.PESOS = self.addOutPort("PESOS")
        self.pasos = 0
        self.episodios = 1
        self.n_actualizaciones = 0
        self.ventana = 100
        self.pasos_ep = 0
        self.carpeta_checkpoints = os.path.join(carpeta, "checkpoints")
        os.makedirs(self.carpeta_checkpoints, exist_ok=True)
        self.guardar_cada = guardar_cada
        
        
    def intTransition(self):
        '''
        Luego de optimizar los pesos de la red en la delta externa, se pasiva esperando
        más trayectorias del batch.
        '''
        self.state.sigma = INFINITY
        return self.state

    def extTransition(self, inputs):
        '''
        El batch no está preparado para que pase los datos directamente a la red
        los tengo que convertir en tensores.
        '''
        transiciones = inputs.get(self.BATCH)
        transition = inputs.get(self.TRANSICION)

        if transition is not None:
            _, _, terminated, truncated = transition
            self.pasos += 1
            self.state.sigma = INFINITY
            if terminated or truncated:
                self.episodios += 1
                # self.episodios arranca en 1, así que los terminados son episodios - 1.
                # ep00050.pth = pesos al terminar el episodio 50 (se corresponde con rewards[:50]).
                terminados = self.episodios - 1
                if terminados % self.guardar_cada == 0:
                    torch.save(self.policy_net.state_dict(),
                               os.path.join(self.carpeta_checkpoints, f"ep{terminados:05d}.pth"))
                self.pasos_ep = 0
            else:
                self.pasos_ep += 1
            

        if transiciones is not None:

            #Se suma uno cada vez que se OPTIMIZA la red de la política
            self.n_actualizaciones += 1
            states, actions, rewards, next_states, terminals = transiciones
            q = self.policy_net(states).gather(1, actions).squeeze(1)
            with torch.no_grad():
                next_v = self.target_net(next_states).max(1).values
                target = rewards + self.gamma * next_v * (1.0 - terminals)
            
            loss = self.criterion(q, target)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
            self.optimizer.step()
            self.state.policy_pesos = self.policy_net.state_dict()

            self.state.policy_pesos = self.policy_net.state_dict() 
            self.state.sigma = 0.0
            if self.n_actualizaciones % self.pasos_actualizar == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

        return self.state

    def outputFnc(self):
        return {self.PESOS: self.state.policy_pesos}

    def timeAdvance(self):
        return self.state.sigma

    def __lt__(self, other):
        # pypdevs (Classic DEVS) hace imminent.sort() cuando hay modelos simultáneos; el desempate real lo hace select().
        return self.model_id < other.model_id