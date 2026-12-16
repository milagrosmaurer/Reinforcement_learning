from pypdevs.DEVS import AtomicDEVS
from pypdevs.DEVS import CoupledDEVS
from .agente import Agente
from .optimizador import Optimizador
from .entornoMC import EntornoMC
from pypdevs.simulator import Simulator
from .buffer import Buffer
import time
from.entornoCP import EntornoCP
from .utiles import HiperParametros, crear_carpeta_corrida, guardar_json
from dataclasses import asdict
from datetime import datetime



#AGENTE: IN -> TRANSITION_INPUT, PESOS_INPUT
#        OUT -> ACCION
#BUFFER: IN -> TRANSITION_INPUT, ACTION_INPUT
#        OUT -> BATCH
#OPTIMIZADOR: IN -> TRANSITION_INPUT, BATCH_INPUT
#             OUT -> PESOS
#ENTORNO: IN -> ACTION
#         OUT -> OBSERVATION
#

class CartPoleDevs(CoupledDEVS):
    def __init__(self, carpeta:str,n_obs: int, n_actions: int, name: str = "CartPoleDevs", seed: int = 42, episodios: int = None, hiper: HiperParametros = None):
        CoupledDEVS.__init__(self, name = name)
        self.hiper = hiper or HiperParametros()
        self.entorno = self.addSubModel(EntornoCP(carpeta,seed = seed, max_episodios = episodios))
        self.agente = self.addSubModel(Agente(seed = seed, n_obs = n_obs, n_actions = n_actions, epsilon = self.hiper.epsilon,
                                              eps_start=self.hiper.eps_start, eps_end = self.hiper.eps_end, eps_decay= self.hiper.eps_decay))
        self.buffer = self.addSubModel(Buffer(seed = seed, n_obs=n_obs, capacity=self.hiper.mem_size, M = self.hiper.M, batch_size= self.hiper.batch_size))
        self.optimizador = self.addSubModel(Optimizador(carpeta=carpeta, seed = seed, n_obs = n_obs, n_actions=n_actions, gamma = self.hiper.gamma, lr = self.hiper.lr, N = self.hiper.N))

        #El mensaje del entorno hacia los distintos atómicos
        self.connectPorts(self.entorno.OBSERVACION, self.agente.TRANSICION)
        self.connectPorts(self.entorno.OBSERVACION, self.buffer.TRANSICION)
        self.connectPorts(self.entorno.OBSERVACION, self.optimizador.TRANSICION)

        #El batch le manda al optimizador
        self.connectPorts(self.buffer.BATCH, self.optimizador.BATCH)

        #El optimizador le mando los pesos al entorno
        self.connectPorts(self.optimizador.PESOS, self.agente.PESOS)

        #El agente le manda la acción al entorno y al buffer
        self.connectPorts(self.agente.ACCION, self.buffer.ACCION)
        self.connectPorts(self.agente.ACCION, self.entorno.ACCION)

    def select(self, imm_children):
        '''
        Desempate para eventos simultáneos (Classic DEVS ejecuta uno por vez).
        Orden = el de un paso de Gym: guardar transición -> optimizar -> elegir acción.
            1. Buffer: manda el batch.
            2. Optimizador: actualiza la red y manda los pesos.
            3. Agente: recién ahí decide la acción, con los pesos ya actualizados.
        '''
        for clase in (Buffer, Optimizador, Agente, EntornoCP):
            for m in imm_children:
                if isinstance(m, clase):
                    return m
        return imm_children[0]
    

class MountainCarDevs(CoupledDEVS):
    def __init__(self, carpeta:str,n_obs: int, n_actions : int, name: str = "MountainCarDevs", seed: int = 42, episodios: int = None,hiper : HiperParametros = None):
        CoupledDEVS.__init__(self, name = name)
        self.hiper = hiper or HiperParametros()
        self.entorno = self.addSubModel(EntornoMC(carpeta,seed = seed, max_episodios = episodios))
        self.agente = self.addSubModel(Agente(seed = seed, n_obs = n_obs, n_actions=n_actions,
                                              epsilon= self.hiper.epsilon, eps_start = self.hiper.eps_start, eps_end = self.hiper.eps_end,
                                              eps_decay=self.hiper.eps_decay))
        self.buffer = self.addSubModel(Buffer(n_obs=n_obs, seed = seed, capacity= self.hiper.mem_size,batch_size = self.hiper.batch_size, M = self.hiper.M))
        self.optimizador = self.addSubModel(Optimizador(carpeta=carpeta, seed = seed, n_obs=n_obs, n_actions=n_actions,gamma=self.hiper.gamma,
                                                         lr = self.hiper.lr, N = self.hiper.N))

        #El mensaje del entorno hacia los distintos atómicos
        self.connectPorts(self.entorno.OBSERVACION, self.agente.TRANSICION)
        self.connectPorts(self.entorno.OBSERVACION, self.buffer.TRANSICION)
        self.connectPorts(self.entorno.OBSERVACION, self.optimizador.TRANSICION)

        #El batch le manda al optimizador
        self.connectPorts(self.buffer.BATCH, self.optimizador.BATCH)

        #El optimizador le mando los pesos al entorno
        self.connectPorts(self.optimizador.PESOS, self.agente.PESOS)

        #El agente le manda la acción al entorno y al buffer
        self.connectPorts(self.agente.ACCION, self.buffer.ACCION)
        self.connectPorts(self.agente.ACCION, self.entorno.ACCION)

    def select(self, imm_children):
        '''
        Desempate para eventos simultáneos (Classic DEVS ejecuta uno por vez).
        Orden = el de un paso de Gym: guardar transición -> optimizar -> elegir acción.
          1. Buffer: manda el batch.
          2. Optimizador: actualiza la red y manda los pesos.
          3. Agente: recién ahí decide la acción, con los pesos ya actualizados.
        '''
        for clase in (Buffer, Optimizador, Agente, EntornoMC):
            for m in imm_children:
                if isinstance(m, clase):
                    return m
        return imm_children[0]

class MountainCarDevsAprendido(CoupledDEVS):
    def __init__(self, carpeta: str, pesos: str, n_obs: int, n_actions : int,name: str = 'AprendizajeMountainCar', seed: int = 42):
        CoupledDEVS.__init__(self, name = name)
        self.entorno = self.addSubModel(EntornoMC(carpeta,seed = seed))
        self.agente = self.addSubModel(Agente(n_obs=n_obs, n_actions=n_actions,seed = seed, epsilon = 0.0, eps_start=0.0, eps_end=0.0, pesos=pesos))

        self.connectPorts(self.entorno.OBSERVACION, self.agente.TRANSICION)
        self.connectPorts(self.agente.ACCION, self.entorno.ACCION)

    def select(self, imm_children):
        
            for m in imm_children:
                if isinstance(m, EntornoMC):
                    return m
            return imm_children[0]

def main(etiqueta: str, name: str, pasos: float = None, seed: int = 42,entrenamiento = False,
         episodios: int = None, hiper: HiperParametros = None, pesos: str = None):
    '''
    Función para comenzar el entrenamiento de RL sobre el entorno especificado.
    Cada corrida se guarda en su propia carpeta:
        resultados/devs/mountaincar/<fecha>_<hora>_seed<seed>_<etiqueta>/
            config.json     -> parámetros de la corrida y tiempo de simulación
            rewards.json    -> recompensa acumulada de cada episodio
            checkpoints/    -> (solo entrenamiento) pesos de la policy net cada 50 episodios

        etiqueta: texto que se agrega al nombre de la carpeta para identificar la corrida.
        name: nombre del acoplado.
        pasos: tiempo de terminación de la simulación (cada paso del entorno dura 1.0 y cada reset otro 1.0).
        seed: semilla
        entrenamiento: booleano que indica si se está entrenando o no.
        episodios: (solo entrenamiento) corta después de esa cantidad de episodios.
        hiper: (solo entrenamiento) hiperparámetros del entrenamiento (dataClass).
        pesos: en caso de hacer inferencia se pasa la ruta al archivo donde se encuentran los pesos de la red entrenada.
    '''
    hiper = HiperParametros() if not hiper else hiper
    if pasos is None and episodios is None:
        raise ValueError("Hay que indicar 'pasos' o 'episodios'")

    modo = "entrenamiento" if entrenamiento else "inferencia"
    carpeta = crear_carpeta_corrida("mountaincar", seed, f"{etiqueta}_{modo}" if etiqueta else modo)

    if entrenamiento:
        sistema = MountainCarDevs(carpeta = carpeta, n_obs = 2, n_actions = 3,name = name, seed= seed, episodios=episodios, hiper = hiper)
    else:
        sistema = MountainCarDevsAprendido(carpeta = carpeta, pesos = pesos,n_obs = 2, n_actions = 3, name = name, seed=seed)

    # Se guarda la configuración ANTES de simular: si la corrida se corta, igual queda registrada.
    config = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modo": modo,
        "seed": seed,
        "episodios": episodios,
        "pasos": pasos,
        "hiperparametros": asdict(hiper) if entrenamiento else None,
        "pesos": pesos,
        "tiempo_simulacion_s": None,
    }
    guardar_json(carpeta, "config.json", config, indent=4)

    sim = Simulator(sistema)
    if pasos is not None:
        sim.setTerminationTime(pasos)
    sim.setClassicDEVS()
    sim.setMessageCopy("none")
    tiempo_inicial = time.time()
    sim.simulate()
    tiempo_final = time.time()
    tiempo = tiempo_final - tiempo_inicial

    config["tiempo_simulacion_s"] = round(tiempo, 3)
    config["episodios_completados"] = len(sistema.entorno.rewards)
    guardar_json(carpeta, "config.json", config, indent=4)
    print(f'Resultados guardados en {carpeta}')

if __name__ == '__main__':

    main(etiqueta = None, name = 'MountainCar', episodios = 10000, entrenamiento = True)
        
