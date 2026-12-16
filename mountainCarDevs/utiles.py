import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import numpy as np
import torch
import json
import os
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt

# Carpeta raíz de los resultados de DEVS. Se ancla a la raíz del proyecto (no al directorio
# desde donde se corre), así los resultados siempre terminan en el mismo lugar.
RAIZ_RESULTADOS_DEVS = Path(__file__).resolve().parent.parent / "resultados" / "devs"


def crear_carpeta_corrida(entorno: str, seed: int, etiqueta: str = None) -> str:
    '''
    Crea y devuelve la carpeta de una corrida:
        resultados/devs/<entorno>/<fecha>_<hora>_seed<seed>[_<etiqueta>]/
    '''
    nombre = f"{datetime.now():%Y-%m-%d_%H%M%S}_seed{seed}"
    if etiqueta:
        nombre += f"_{etiqueta}"
    carpeta = RAIZ_RESULTADOS_DEVS / entorno / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    return str(carpeta)


def guardar_json(carpeta: str, nombre_archivo: str, datos: dict, indent: int = None):
    '''Guarda datos en <carpeta>/<nombre_archivo>.'''
    with open(os.path.join(carpeta, nombre_archivo), "w") as archivo:
        json.dump(datos, archivo, indent=indent)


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




    