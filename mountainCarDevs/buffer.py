from pypdevs.DEVS import AtomicDEVS
from pypdevs.infinity import INFINITY
import torch
import numpy as np

class BufferState():
    def __init__(self, capacity, n_obs):
        self.capacity = capacity
        self.states = np.zeros((capacity, n_obs), dtype = np.float32)
        self.next_states = np.zeros((capacity, n_obs), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype = np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminals = np.zeros(capacity, dtype = np.float32)
        self.size = 0
        self.sigma = INFINITY


class Buffer(AtomicDEVS):
    '''
    - Cada transición (s, a, s', r, terminated) se escribe completa en el slot idx
    recién cuando llega s'. Así nunca hay slots a medio
    escribir.
    - Muestrea con rng.integers(0, size, batch_size) sobre los mismos índices.
    - Pide un batch cuando pasos_globales % M == 0 y size >= batch_size, justo después
    de guardar la transición (solo samplea cuando el optimizador va a optimizar).
    '''
    def __init__(self, capacity: int, n_obs: int, seed: int = None,name: str = 'BufferV3', batch_size: int = 128, M: int = 4):
        '''
        capacity: cantidad de transiciones a guardar en el buffer
        n_obs: cantidad de observaciones del entorno
        seed: semilla
        name: nombre del atómico
        batch_size: número de transiciones a samplear por el buffer
        M: cantidad de pasos para la optimización de la red.
        '''
        AtomicDEVS.__init__(self, name = name)
        self.state = BufferState(capacity=capacity, n_obs=n_obs)
        self.idx = 0
        self.rng = np.random.default_rng(seed)
        self.pasos = 0                 # pasos del episodio en curso (0 = espera la observación inicial)
        self.pasos_globales = 0        # transiciones guardadas en total (= pasos_global de Gym)
        self.last_complete = -1        # slot de la última transición guardada
        self.estado_previo = None      # s de la transición en curso
        self.accion_previa = None      # a de la transición en curso
        self.batch_size = batch_size
        self.M = M

        self.TRANSICION = self.addInPort("TRANSICION")
        self.ACCION = self.addInPort("ACCION")
        self.BATCH = self.addOutPort("BATCH")

    def intTransition(self):
        self.state.sigma = INFINITY
        return self.state

    def push(self, estado, accion, siguiente, recompensa, terminado):
        i = self.idx
        self.state.states[i] = estado
        self.state.actions[i] = accion
        self.state.next_states[i] = siguiente
        self.state.rewards[i] = recompensa
        self.state.terminals[i] = 1.0 if terminado else 0.0
        self.last_complete = i
        self.idx = (i + 1) % self.state.capacity
        self.state.size = min(self.state.size + 1, self.state.capacity)

    def extTransition(self, inputs):

        transicion = inputs.get(self.TRANSICION)
        accion = inputs.get(self.ACCION)

        if accion is not None and self.pasos > 0:
            self.accion_previa = accion

        if transicion is not None:
            estado, recompensa, terminado, truncacion = transicion
            self.state.sigma = INFINITY
            if self.pasos > 0:
                # Se completa (s, a, s', r, terminated) con la observación que acaba de llegar
                self.push(self.estado_previo, self.accion_previa, estado, recompensa, terminado)
                self.pasos_globales += 1
                if self.pasos_globales % self.M == 0 and self.state.size >= self.batch_size:
                    #El hiperparameto de M lo maneja el buffer
                    self.state.sigma = 0.0

            if terminado or truncacion:
                self.pasos = 0
                self.estado_previo = None
                self.accion_previa = None
            else:
                self.estado_previo = estado
                self.pasos += 1
        return self.state

    def outputFnc(self):
        ids = self.rng.integers(0, self.state.size, self.batch_size)

        return {self.BATCH:
                (torch.from_numpy(self.state.states[ids]),
                torch.from_numpy(self.state.actions[ids]),
                torch.from_numpy(self.state.rewards[ids]),
                torch.from_numpy(self.state.next_states[ids]),
                torch.from_numpy(self.state.terminals[ids]))}

    def timeAdvance(self):
        return self.state.sigma

    def __lt__(self, other):
        # pypdevs (Classic DEVS) hace imminent.sort() cuando hay modelos simultáneos; el desempate real lo hace select().
        return self.model_id < other.model_id



