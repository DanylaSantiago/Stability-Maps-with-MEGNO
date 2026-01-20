import rebound
import numpy as np
from multiprocess import Pool
import matplotlib.pyplot as plt


data = np.loadtxt('kepler-62.txt', dtype={
'names': ('planet', 'mass', 'a', 'e', 'i'),
'formats': ('U10', 'f8', 'f8', 'f8', 'f8')
}
)

Msun = 1.988511886e30 # Masa solar en kg

np.random.seed(15) # Para reproducibilidad



## Funcion de simulacion (MEGNO)
#########

def simulation(par):
    """
    La idea es: ejecutar una simulación con MEGNO variando únicamente
    los parámetros orbitales del planeta Kepler-62e.

    par = (a_factor, e_factor)
    """
    a_factor, e_factor = par

    # Crear simulación
    sim = rebound.Simulation()
    sim.integrator = "whfast"
    sim.ri_whfast.safe_mode = 0

    # Paso temporal (adecuado para el planeta de periodo + corto)
    sim.dt = 0.00076

    # Añadir estrella Kepler-62
    sim.add(m=0.69)  # masas solares

    for d in data:

        # SOLO el planeta Kepler-62e se modifica
        if d['planet'] == 'e':
            sim.add(
                m=d['mass'] / Msun,
                a=d['a'] * a_factor,      # parametros que
                e=d['e'] * e_factor,      # varian para kepler-62 e
                inc=d['i'] * np.pi / 180,
                omega=np.random.uniform(0, 2*np.pi),
                Omega=np.random.uniform(0, 2*np.pi),
                M=np.random.uniform(0, 2*np.pi),
                hash='e'
            )

        # Todos los demás planetas permanecen fijos
        else:
            sim.add(
                m=d['mass'] / Msun,
                a=d['a'],
                e=d['e'],
                inc=d['i'] * np.pi / 180,
                omega=np.random.uniform(0, 2*np.pi),
                Omega=np.random.uniform(0, 2*np.pi),
                M=np.random.uniform(0, 2*np.pi),
                hash=d['planet']
            )
    #Inicializar MEGNO e integrar

    sim.move_to_com()          # Centro de masa
    sim.init_megno()           # Inicializar MEGNO
    sim.exit_max_distance = 10.

    try:
        # Integración (en unidades internas: ~órbitas internas)
        sim.integrate(1e4, exact_finish_time=0)
        return sim.megno()

    except rebound.Escape:
        # Si el sistema se vuelve inestable
        return 10.



#Construcción del mapa
##########

# Resolucion mapa
Ngrid = 9

# Factores relativos (no valores absolutos)
# a_e, e_e: hasta 10%

par_a = np.linspace(0.427 , 0.467 , Ngrid)
par_e = np.linspace(0.13, 0.14, Ngrid)

# Combinaciones de parametros
parameters = [(a, e) for e in par_e for a in par_a]



#Paralelizacion
##########

with Pool() as pool:
    results = pool.map(simulation, parameters)

results2d = np.array(results).reshape(Ngrid, Ngrid)