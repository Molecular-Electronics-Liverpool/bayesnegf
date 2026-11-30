import numpy as np
from . import transmission as tran

# Generates a current value for a given voltage
def current(N, H, gamma_L, gamma_R, V_applied, E_start, E_end, alpha=0.5, g=1.0, kT=0.025, E_points=200, dE_target=0.01, starkON=True):
    
    # Chemical potentials of leads fixed symmetric, Stark handles asymmetry.
    V = V_applied
    mu_L = V / 2.0
    mu_R = -V / 2.0

    pad = 15.0 * kT
    E_low = max(E_start, min(mu_L, mu_R) - pad)
    E_high = min(E_end, max(mu_L, mu_R) + pad)
    if E_low >= E_high:
        raise ValueError("Energy range is invalid. Ensure that E_start < E_end and that the energy range covers the chemical potentials.")
        return 0.0

    if E_points is None:
        n_pts = max(50, int(np.ceil((E_high - E_low) / dE_target)) + 1)
    else:
        n_pts = E_points

    Energies, T_E = tran.transmission(N, E_low, E_high, H, gamma_L, gamma_R, V, alpha, n_pts, g, starkON)

    f_L = tran.fermi_dirac(Energies, mu_L, kT)
    f_R = tran.fermi_dirac(Energies, mu_R, kT)

    I = T_E * (f_L - f_R)
    dE = Energies[1] - Energies[0]
    Integral = np.trapezoid(I, dx=dE)

    G0 = 7.748092e-5 # units: S

    current = G0 * Integral

    return current


