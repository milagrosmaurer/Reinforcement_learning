from mountainCarDevs.acompladoMC import main
from entrenamiento_gym.aprendizaje_gym import train
from mountainCarDevs.utiles import HiperParametros

if __name__ == '__main__':
    episodios = 5000
    semillas = [87, 21, 10]
    hiper = HiperParametros(eps_start=1.0,
                            eps_end =0.04589729953753734,
                            eps_decay= int(0.8396658311039662 * episodios),
                            epsilon = 1.0,
                            gamma = 0.9908160853265874,
                            lr = 0.0012700434891993822,
                            batch_size=128,
                            mem_size=50000,
                            M = 1,
                            N = 674)
    for semilla in semillas:

        train(episodios, 'gym_3_12', hiper = hiper,seed= semilla, guardar = True)

        main('devs_3_12','MC_3_12',2000000.0, episodios= episodios,seed = semilla, entrenamiento=True, hiper=hiper)
