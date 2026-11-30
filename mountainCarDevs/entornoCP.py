import numpy as np
from pypdevs.DEVS import AtomicDEVS
from pypdevs.infinity import INFINITY
import json
from .utiles import ruta_resultado
import math

'''
Termination: angulo_poste mayor a +/-12 o la posición del carro es mayor a +/-2.4.
Truncation: la longitud del episodio es 500
'''


class EntornoCPState:
    def __init__(self, rng, sigma = 0.0, terminated = False, truncated = False, reward = 1):
        self.x = rng.uniform(low=-0.05, high=0.05)
        self.x_dot = rng.uniform(low=-0.05, high=0.05)
        self.theta = rng.uniform(low=-0.05, high=0.05)
        self.theta_dot = rng.uniform(low=-0.05, high=0.05)
        self.sigma = sigma
        self.terminated = terminated
        self.truncated = truncated
        self.reward = reward      

class EntornoCP(AtomicDEVS):

    def __init__(self,nombre_archivos, seed,name = "EntornoCP", max_episodios = None):
        AtomicDEVS.__init__(self,name=name)
        # Si se indica, al completar max_episodios el entorno se pasiva (no hace más resets)
        # y la simulación termina sola, igual que el for de episodios de Gym.
        self.max_episodios = max_episodios
        self.rng = np.random.default_rng(seed)
        self.state = EntornoCPState(self.rng)
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.kinematics_integrator = 'euler'
        self.theta_threshold_radians = 12 * 2 * math.pi / 360
        self.x_threshold = 2.4
        self.OBSERVACION = self.addOutPort("OBSERVACION")
        self.ACCION = self.addInPort("ACCION")
        self.episodios = 1
        self.pasos = 0
        self.cum_reward = 0
        self.nombre_archivo = nombre_archivos
        self.rewards = []
        self.start_pos = []
        self.max_positions = []

        self.transiciones = []
        self.estados = []
        self.velocidades = []
        
    def extTransition(self, inputs):
        '''
        A partir de la acción que toma del agente, actualiza su estado.
        '''
        accion = inputs.get(self.ACCION)
        x = self.state.x
        x_dot = self.state.x_dot
        theta = self.state.theta
        theta_dot = self.state.theta_dot

        force = np.sign(accion - 0.5) * self.force_mag
        costheta = np.cos(theta)
        sentheta = np.sin(theta)
        temp = (
            force + self.polemass_length * np.square(theta_dot) * sentheta
                ) / self.total_mass

        thetaacc = (
            self.gravity * sentheta - costheta * temp
        )/(
            self.length *
            (4.0/3.0 - self.masspole * np.square(costheta) / self.total_mass)
        )

        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        self.state.x = x + self.tau * x_dot
        self.state.x_dot = x_dot + self.tau * xacc
        self.state.theta = theta + self.tau * theta_dot
        self.state.theta_dot = theta_dot + self.tau * thetaacc
        self.pasos += 1
        self.cum_reward += self.state.reward

        self.state.terminated = bool((self.state.x < -self.x_threshold) or
                           (self.state.x > self.x_threshold) or
                           (self.state.theta < -self.theta_threshold_radians) or
                           (self.state.theta > self.theta_threshold_radians))

        self.state.truncated = True if self.pasos >= 500 else False


        if self.state.terminated or self.state.truncated:
            self.episodios += 1
            self.pasos = 0
            if self.episodios % 50 == 0:
                print(f'El episodio {self.episodios} terminó con una recompensa acumulada de {self.cum_reward}')
        self.state.sigma = 1.0

        return self.state

    def intTransition(self):

        if self.state.truncated or self.state.terminated:
            self.rewards.append(self.cum_reward)
            if len(self.rewards) % 50 == 0:
                ult = np.array(self.rewards[-100:])
                print(f"ep {len(self.rewards)}: prom100={ult.mean():.1f}  mejor={ult.max():.0f}  "
                    f"episodios en 500={np.mean(ult == 500)*100:.0f}%")
            self.cum_reward = 0
            if self.max_episodios is not None and len(self.rewards) >= self.max_episodios:
                with open(ruta_resultado(f"resultados_{self.nombre_archivo}.json"), "w") as archivo:
                    json.dump({"rewards": self.rewards}, archivo)
                self.state.sigma = INFINITY
                return self.state
            self.state = EntornoCPState(self.rng)
            self.state.sigma = 1.0
            if self.episodios % 500 == 0:
                with open(ruta_resultado(f"resultados_{self.nombre_archivo}.json"), "w") as archivo:
                    json.dump({"rewards": self.rewards}, archivo)
        else:
            self.state.sigma = INFINITY
        return self.state

    def timeAdvance(self):

        return self.state.sigma

    def __lt__(self, other):
        # pypdevs (Classic DEVS) hace imminent.sort() cuando hay modelos simultáneos; el desempate real lo hace select().
        return self.model_id < other.model_id

    def outputFnc(self):

        transicion = ([self.state.x, self.state.x_dot, self.state.theta, self.state.theta_dot], 
                      self.state.reward, 
                      self.state.terminated, 
                      self.state.truncated)
        return {self.OBSERVACION : transicion}
