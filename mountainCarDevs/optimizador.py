import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from .utiles import DQN, ruta_resultado
from collections import namedtuple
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
    def __init__(self, seed: int, nombre_archivos: str, n_obs: int, n_actions: int,name: str ="Optimizador",gamma: float = 0.99, lr: float = 1e-3, N: int = 500):
        '''
        seed: semilla
        nombre_archivos: nombre de los archivos donde se guardan los datos
        n_obs: cantidad de observaciones que tiene el entorno
        n_actions: cantidad de acciones que tiene el entorno
        name: nombre del atómico
        gamma: parámetro gamma (discount factor)
        lr: parámetro learning rate (de la red DQN)
        N: cantidad de optimizaciones realizadas a la red para hacer la copia de la policy net a la target net

        '''
        #TODO guardar la red solo si episodios > eps_decay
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
        self.retornos = []
        self.mejor_recompensa = -float("inf")
        self.nombre_archivos = nombre_archivos
        
        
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
                self.retornos.append(self.pasos_ep)
                if self.pasos_ep > self.mejor_recompensa:
                    self.mejor_recompensa = self.pasos_ep
                    torch.save(self.policy_net.state_dict(), ruta_resultado(f"mejor_modelo_{self.nombre_archivos}.pth"))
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

            if self.pasos % 5000 == 0:
                torch.save(self.policy_net.state_dict(), ruta_resultado(f"modelo_pesos_{self.nombre_archivos}.pth"))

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