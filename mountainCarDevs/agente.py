import numpy as np
from pypdevs.DEVS import AtomicDEVS
from pypdevs.infinity import INFINITY
import torch
from .utiles import DQN, ruta_resultado
import json

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

class AgenteState:
    def __init__(self, action = None, sigma = INFINITY):
        self.action = action
        self.sigma = sigma
        # Observación (no terminal) para la que todavía hay que decidir la acción.
        self.estado_pendiente = None

class Agente(AtomicDEVS):
    def __init__(self, nombre_archivo: str,seed: int, n_obs: int, n_actions: int,epsilon: float = None,eps_start: float = 1.0, eps_end: float = 0.01, eps_decay: int = 3500, pesos: str = None,name: str = "agente"):
        '''
        Atómico que simula el comportamiento del agente. Durante el entrenamiento toma los pesos del optimizador, sino toma los pesos del parámetro de la función. Si se especifica epsilon, eps_start y eps_end = 0,
        el agente NO toma acciones aleatorias.
            nombre_archivo: nombre de los archivos resultantes que guardan datos.
            seed: semilla
            n_obs: el número de observaciones del entorno
            n_actions: el número de acciones que puede tomar el entorno. Se asume que si n_actions = 2,
            el agente puede tomar las siguientes acciones {0,1}
            epislon: epsilon con el cuál inicia el agente. Si es 0.0 el agente NO realiza acciones random.
            pesos: si el agente esta fuera de entrenamiento, pasar los pesos de la red a utilizar.
            eps_start: número por el cuál comienza el epsilon.
            eps_end: número tope en el decaimiento del epsilon.
        '''
        AtomicDEVS.__init__(self, name=name)
        self.state = AgenteState()
        torch.manual_seed(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.nombre_archivo = nombre_archivo
        self.policy_net = DQN(n_obs, n_actions).to(device=device)
        self.policy_net.eval()
        self.PESOS = self.addInPort("PESOS")
        self.TRANSICION = self.addInPort("TRANSICION")
        self.ACCION = self.addOutPort("ACCION")
        self.epsilon = 1.0 if epsilon is None else epsilon
        self.pasos = 0
        self.eps_end = eps_end
        self.eps_start = eps_start
        self.eps_decay = eps_decay
        self.episodios = 1
        self.epsilons = []
        self.n_obs = n_obs
        self.n_actions = n_actions
        if pesos:
            cargar_pesos = torch.load(pesos, weights_only=True)
            self.policy_net.load_state_dict(cargar_pesos)
        

    def intTransition(self):
        self.state.sigma = INFINITY
        return self.state

    def extTransition(self, inputs):
        
        pesos = inputs.get(self.PESOS)
        transicion = inputs.get(self.TRANSICION)
        
        if pesos is not None:

            self.policy_net.load_state_dict(pesos)

        if transicion is not None:
            estado_actual, reward, terminated, truncated = transicion
            self.pasos += 1
            if terminated or truncated:
                self.pasos = 0
                self.episodios += 1
                self.state.sigma = INFINITY
                self.state.estado_pendiente = None
                self.epsilons.append(self.epsilon)
                if self.episodios % 500 == 0:
                    with open(ruta_resultado(f"resultados_eps_{self.nombre_archivo}.json"), "w") as archivo:
                        json.dump({
                            "eps": self.epsilons
                        }, archivo)
            else:
                # La acción NO se sortea acá: se decide al emitirla (outputFnc),
                # así no se consumen números aleatorios en estados terminales y
                # se usan los pesos que lleguen en este mismo instante.
                self.state.estado_pendiente = estado_actual
                self.state.sigma = 0.0

            self.epsilon = max(
                self.eps_end,
                self.eps_start - (self.eps_start - self.eps_end) * (self.episodios / self.eps_decay)
            )

        return self.state

    def elegir_accion(self, estado):
        '''Misma lógica y mismo consumo de números aleatorios que AgenteDQN.elegir_accion de Gym.'''
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        
        estado_tensor = torch.tensor(estado, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return int(self.policy_net(estado_tensor).argmax(1).item())

    def outputFnc(self):
        self.state.action = self.elegir_accion(self.state.estado_pendiente)
        return {self.ACCION : self.state.action}

    def timeAdvance(self):
        return self.state.sigma

    def __lt__(self, other):
        # pypdevs (Classic DEVS) hace imminent.sort() cuando hay modelos simultáneos; el desempate real lo hace select().
        return self.model_id < other.model_id

    

        

                

