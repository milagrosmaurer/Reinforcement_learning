import numpy as np
from pypdevs.DEVS import AtomicDEVS
from pypdevs.infinity import INFINITY
import time
import pickle
from .utiles import guardar_json
import math


FORCE = 0.001
GRAVITY = 0.0025

class EntornoMCState:
    def __init__(self, rng,vel = 0.0, sigma = 0.0, terminated = False, truncated = False, reward = -1):
        self.pos = rng.uniform(low=-0.6, high=-0.4)
        self.vel = vel
        self.sigma = sigma
        self.terminated = terminated
        self.truncated = truncated
        self.reward = reward      

class EntornoMC(AtomicDEVS):

    def __init__(self, carpeta, seed,name = "EntornoV2", max_episodios = None):
        '''
        carpeta: carpeta de la corrida, donde se guarda rewards.json.
        '''
        AtomicDEVS.__init__(self,name=name)
        # Si se indica, al completar max_episodios el entorno se pasiva (no hace más resets)
        # la simulación termina sola porque todos los atómicos del acoplado se pasivan. 
        self.max_episodios = max_episodios
        self.rng = np.random.default_rng(seed)
        self.state = EntornoMCState(self.rng)
        self.OBSERVACION = self.addOutPort("OBSERVACION")
        self.ACCION = self.addInPort("ACCION")
        self.episodios = 1
        self.pasos = 0
        self.cum_reward = 0
        self.max_pos = self.state.pos
        self.carpeta = carpeta
        self.rewards = []
        self.max_positions = []
        self.transiciones = []
        self.estados = []
        self.velocidades = []
        
    def extTransition(self, inputs):
        
        accion = inputs.get(self.ACCION)
        vel_vie = self.state.vel
        pos_vie = self.state.pos
        self.pasos += 1
        self.cum_reward += self.state.reward

        self.estados.append(pos_vie)
        self.velocidades.append(vel_vie)

        #Actualizamos velocidad
        vel = vel_vie + ((accion - 1) * FORCE + math.cos(3 * pos_vie) * (-GRAVITY))
        vel = np.clip(vel,-0.07, 0.07)

        #Actualizamos posicion
        pos = pos_vie + vel
        pos = np.clip(pos, -1.2, 0.6)
        
        self.state.pos = pos
        self.state.vel = 0.0 if (self.state.pos == -1.2 and vel < 0) else vel

        self.transiciones.append((np.array([pos_vie, vel_vie], dtype = np.float32), accion, np.array([self.state.pos, self.state.vel], dtype = np.float32)))
        
        self.state.truncated = True if self.pasos >= 200 else False
        self.state.terminated = True if (self.state.pos >= 0.5 and self.state.vel >= 0) else False
        if self.state.terminated or self.state.truncated:
            self.episodios += 1
            self.pasos = 0
            self.max_positions.append(self.max_pos)
            self.max_pos = -1.2
            if self.episodios % 50 == 0:
                print(f'El episodio {self.episodios} terminó con una recompensa acumulada de {self.cum_reward}')
        self.state.sigma = 1.0

        return self.state

    def intTransition(self):

        if self.state.truncated or self.state.terminated:
            self.rewards.append(self.cum_reward)
            if len(self.rewards) % 50 == 0:
                ult = np.array(self.rewards[-100:])
                print(f"ep {len(self.rewards)}: prom100={ult.mean():.1f}  mejor={ult.max():.0f}")
            self.cum_reward = 0
            if self.max_episodios is not None and len(self.rewards) >= self.max_episodios:
                self.guardar_rewards()
                self.state.sigma = INFINITY
                return self.state
            self.state = EntornoMCState(self.rng)
            self.state.sigma = 1.0
            if len(self.rewards) % 500 == 0:
                # Guardado parcial
                self.guardar_rewards()
        else:
            self.state.sigma = INFINITY
        return self.state

    def guardar_rewards(self):
        guardar_json(self.carpeta, "rewards.json", {"rewards": self.rewards})

    def timeAdvance(self):

        return self.state.sigma

    def __lt__(self, other):
        # pypdevs (Classic DEVS) hace imminent.sort() cuando hay modelos simultáneos; el desempate real lo hace select().
        # es por mi versión de pypdevs
        return self.model_id < other.model_id

    def outputFnc(self):

        transicion = ([self.state.pos, self.state.vel], self.state.reward, self.state.terminated, self.state.truncated)
        return {self.OBSERVACION : transicion}
