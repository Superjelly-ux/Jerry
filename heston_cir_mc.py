import numpy as np
from cir import CIR
from heston import Heston

def european_call_mc(S0, K, T, cir_params, heston_params, N=252, n_paths=20000):
    cir = CIR(*cir_params)  # (kappa, theta, sigma, r0)
    r_paths = cir.simulate(T, N, n_paths)

    heston = Heston(*heston_params, S0=S0)
    S_paths, v_paths = heston.simulate(r_paths, T, N)

    payoff = np.maximum(S_paths[:,-1] - K, 0)
    # Use the average discount of the CIR path (approximately), strictly speaking it should be exp(-∫r dt)
    disc = np.exp(-np.mean(r_paths,axis=1)*T)
    price = np.mean(payoff*disc)
    stderr = np.std(payoff*disc)/np.sqrt(n_paths)
    return price, 1.96*stderr
