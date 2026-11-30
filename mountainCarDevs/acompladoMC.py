from pypdevs.DEVS import AtomicDEVS
from pypdevs.DEVS import CoupledDEVS
from .agente import Agente
from .optimizador import Optimizador
from .entornoMC import EntornoMC
from pypdevs.simulator import Simulator
from .buffer import Buffer
import time
from.entornoCP import EntornoCP
from .utiles import HiperParametros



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
    def __init__(self, nombre_archivos:str,n_obs: int, n_actions: int, name: str = "CartPoleDevs", seed: int = 42, episodios: int = None, hiper: HiperParametros = None):
        CoupledDEVS.__init__(self, name = name)
        self.hiper = hiper or HiperParametros()
        self.entorno = self.addSubModel(EntornoCP(nombre_archivos,seed = seed, max_episodios = episodios))
        self.agente = self.addSubModel(Agente(nombre_archivos, seed = seed, n_obs = n_obs, n_actions = n_actions, epsilon = self.hiper.epsilon,
                                              eps_start=self.hiper.eps_start, eps_end = self.hiper.eps_end, eps_decay= self.hiper.eps_decay))
        self.buffer = self.addSubModel(Buffer(seed = seed, n_obs=n_obs, capacity=self.hiper.mem_size, M = self.hiper.M, batch_size= self.hiper.batch_size))
        self.optimizador = self.addSubModel(Optimizador(nombre_archivos=nombre_archivos, seed = seed, n_obs = n_obs, n_actions=n_actions, gamma = self.hiper.gamma, lr = self.hiper.lr, N = self.hiper.N))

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
    def __init__(self, nombre_archivos:str,n_obs: int, n_actions : int, name: str = "MountainCarDevs", seed: int = 42, episodios: int = None,hiper : HiperParametros = None):
        CoupledDEVS.__init__(self, name = name)
        self.hiper = hiper or HiperParametros()
        self.entorno = self.addSubModel(EntornoMC(nombre_archivos,seed = seed, max_episodios = episodios))
        self.agente = self.addSubModel(Agente(nombre_archivos, seed = seed, n_obs = n_obs, n_actions=n_actions,
                                              epsilon= hiper.epsilon, eps_start = hiper.eps_start, eps_end = hiper.eps_end,
                                              eps_decay=hiper.eps_decay))
        self.buffer = self.addSubModel(Buffer(n_obs=n_obs, seed = seed, capacity= hiper.mem_size,batch_size = hiper.batch_size, M = hiper.M))
        self.optimizador = self.addSubModel(Optimizador(nombre_archivos=nombre_archivos, seed = seed, n_obs=n_obs, n_actions=n_actions,gamma=hiper.gamma,
                                                         lr = hiper.lr, N = hiper.N))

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
    def __init__(self, nombre_archivos: str, pesos: str, n_obs: int, n_actions : int,name: str = 'AprendizajeMountainCar', seed: int = 42):
        CoupledDEVS.__init__(self, name = name)
        self.entorno = self.addSubModel(EntornoMC(nombre_archivos,seed = seed))
        self.agente = self.addSubModel(Agente(nombre_archivo = nombre_archivos, n_obs=n_obs, n_actions=n_actions,seed = seed, epsilon = 0.0, eps_start=0.0, eps_end=0.0, pesos=pesos, epsilon = 0.0, eps_end = 0.0, eps_start = 0.0))

        self.connectPorts(self.entorno.OBSERVACION, self.agente.TRANSICION)
        self.connectPorts(self.agente.ACCION, self.entorno.ACCION)

    def select(self, imm_children):
        
            for m in imm_children:
                if isinstance(m, EntornoMC):
                    return m
            return imm_children[0]

def main(nombre_archivos: str, name: str, pasos: float = None, seed: int = 42,entrenamiento = False,
         episodios: int = None, hiper: HiperParametros = None, pesos: str = None):
    '''
    Función para comenzar el entrenamiento de RL sobre el entorno especificado.
        nombre_archivos: nombres de los archivos donde se van a guardar los datos de la corrida.
        name: nombre del acoplado.
        pasos: tiempo de terminación de la simulación (cada paso del entorno dura 1.0 y cada reset otro 1.0).
        seed: semilla
        entrenamiento: booleano que indica si se está entrenando o no.
        episodios: (solo entrenamiento) corta después de esa cantidad de episodios.
        hiper: (solo entrenamiento) hiperparámetros del entrenamiento (dataClass).
        pesos: en caso de hacer inferencia se pasa la ruta al archivo donde se encuentran los pesos de la red entrenada.
    '''
    #TODO agregar carpeta de guardado de pesos y datos.
    hiper = HiperParametros() if not hiper else hiper
    if pasos is None and episodios is None:
        raise ValueError("Hay que indicar 'pasos' o 'episodios'")

    if entrenamiento:
        sistema = MountainCarDevs(nombre_archivos= nombre_archivos, n_obs = 2, n_actions = 3,name = name, seed= seed, episodios=episodios, hiper = hiper)
    else:

        sistema = MountainCarDevsAprendido(nombre_archivos=nombre_archivos, pesos = pesos,n_obs = 2, n_actions = 3, name = name, seed=seed)


    sim = Simulator(sistema)
    if pasos is not None:
        sim.setTerminationTime(pasos)
    sim.setClassicDEVS()
    sim.setMessageCopy("none")
    tiempo_inicial = time.time()
    sim.simulate()
    tiempo_final = time.time()
    print(f'El tiempo que tardó DEVS fue {(tiempo_final - tiempo_inicial):.3f}')

if __name__ == '__main__':
    
    main(nombre_archivos = 'archivos_devs', name = 'MountainCar', episodios = 10000)
        
