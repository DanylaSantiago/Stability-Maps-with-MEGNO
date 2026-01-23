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

## Funcion de simulaci0n (MEGNO)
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

    # Paso temporal (adecuado para el planeta más interno)
    sim.dt = 0.0006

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
        sim.integrate(5e3, exact_finish_time=0)
        return sim.megno()

    except rebound.Escape:
        # Si el sistema se vuelve inestable
        return 10.




#Construcción del mapa

# Resoluci0n del mapa
Ngrid = 10

# Factores relativos (no valores absolutos)
# a_e: +-10%
# e_e: hasta el doble
par_a = np.linspace(0.387 , 0.467 , Ngrid)
par_e = np.linspace(0.0, 0.26, Ngrid)

# Combinaciones de parámetros
parameters = [(a, e) for e in par_e for a in par_a]



#Paralelizacion:

with Pool() as pool:
    results = pool.map(simulation, parameters)

results2d = np.array(results).reshape(Ngrid, Ngrid)

np.save("megno_map_kepler62e.npy", results2d)
np.save("par_a_kepler62e.npy", par_a)
np.save("par_e_kepler62e.npy", par_e)


simulation((7,0.1))


fig = plt.figure(figsize=(7, 5))
ax = plt.subplot(111)

extent = [min(par_a), max(par_a), min(par_e), max(par_e)]

im = ax.imshow(
    results2d,
    origin="lower",
    aspect="auto",
    extent=extent,
    vmin=1.9,
    vmax=4,
    cmap="RdYlGn_r"
)

ax.set_xlabel(r"$a_e / a_{e,0}$")
ax.set_ylabel(r"$e_e / e_{e,0}$")
ax.scatter(0.427, 0.13, color='k', marker='o', s=200, label='Kepler-62e Nominal')


cb = plt.colorbar(im, ax=ax)
cb.set_label(r"$\langle Y \rangle$")

plt.tight_layout()
plt.show()
