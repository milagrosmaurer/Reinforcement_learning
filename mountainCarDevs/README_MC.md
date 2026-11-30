# mountainCarModularizado

<!-- 2-3 líneas: qué es (DQN modelado como sistema DEVS con PythonPDEVS),
     para qué entornos (MountainCar, CartPole) y que se valida contra la versión con Gym. -->

## Requisitos
<!-- Versión de Python (3.10), dependencias y versiones: pypdevs 2.4.1 (de dónde bajarlo,
     no está en pip), torch, numpy, matplotlib. gymnasium solo para la comparación. -->

## Estructura
| Archivo | Contenido |
|---|---|
| `acompladoMC.py` | Estructura del acomplado de MountainCar, con un acomplado para entrenamiento (Entorno, Agente, Buffer y Opitimizador) y otro para inferencia (Entorno y Agente) |
| `agente.py` | Atómico que refiere al comportamiento del agente que toma las acciones del entorno|
| `buffer.py` | Atómico del buffer que guarda las transiciones del entorno y las acciones del agente|
| `optimizador.py` | Atómico que se encarga de optimizar la red determinada|
| `entornoMC.py` | Atómico que simula el comportamiento del entorno, en este caso del MountainCar|
| `utiles.py` | Definición de la red, dataClass de los hiperparámetros (definición de parámetros por default),  |


## Cómo correrlo
<!-- Desde qué carpeta (Devs/), el comando exacto, ejemplo de entrenamiento y
     ejemplo de evaluación con pesos ya entrenados. Explicar parámetros de main():
     nombre_archivos, pasos vs episodios, seed, entrenamiento, hiper. -->

```python
# si se quiere entrenar, sino cambiar el main de acompladoMC.py
py acopladoMC.py
```


## Hiperparámetros
| Parámetro | Default | Significado |
|---|---|---|
| eps_start | 1.0| Valor en el cual arranca el epsilon |
| eps_end | 0.01 | Valor hasta el cual decae el epislon (decaimiento lineal) |
| eps_decay | 3500 | Episodio hasta el cual decae el epsilon |
| gamma | 0.99| Factor de descuento del algoritmo RL|
| lr | 5e-4| Learning rate |
| batch_size | 128| Cantidad de transiciones que se le pasan a la red para que se optimice |
| mem_size | 50000| Cantidad de transiciones que se guardan en el Buffer |
| M | 1 | Cantidad de pasos en los que se optimiza la red de la política |
| N | 500 | Cantidad de optimizaciones para hacer la copia de la red de la política a la red objetivo |

## Resultados
Los resultados se encuentran en una carpeta llamada Resultados/resultados_devs, se guarda un archivo json para el valor del epsilon y otro para las recompensas.

