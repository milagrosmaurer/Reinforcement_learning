import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import numpy as np
import torch
import json
import os
import matplotlib.pyplot as plt

# Carpeta donde se guardan los resultados de DEVS (relativa al directorio desde donde se corre)
CARPETA_RESULTADOS_DEVS = os.path.join("resultados", "resultados_devs")


def ruta_resultado(nombre_archivo: str) -> str:
    '''Devuelve resultados/resultados_devs/<nombre_archivo> y crea la carpeta si no existe.'''
    os.makedirs(CARPETA_RESULTADOS_DEVS, exist_ok=True)
    return os.path.join(CARPETA_RESULTADOS_DEVS, nombre_archivo)


FORCE = 0.001
GRAVITY = 0.0025

class DQN(nn.Module):

    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 64)
        self.layer2 = nn.Linear(64, n_actions)
        
    def forward(self, x):
        x = F.relu(self.layer1(x))
        return self.layer2(x)


@dataclass
class HiperParametros:
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay: int = 3500
    epsilon: int = 1.0
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 128
    mem_size: int = 50000
    M: int = 1
    N: int = 500



def graficar_recompensas(recompensas: list, episodios:int =  10, window: int = 100):

    recompensas_promedio = np.zeros(len(recompensas))
    for i in range(len(recompensas)):
        recompensas_promedio[i] = np.mean(recompensas[max(0,i - window):i+1])

    plt.figure(figsize=(10, 5))

    plt.plot(recompensas_promedio, color='royalblue', linewidth=2, label='Recompensa promedio')

    plt.xlabel('Episodios', fontsize=12)
    plt.ylabel(f'Promedio de recompensas (ventana = {window})', fontsize=12)
    plt.title('Evolución de las recompensas durante el entrenamiento', fontsize=14)

    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()




    