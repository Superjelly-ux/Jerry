import numpy as np
from math import log, sqrt, exp
from math import erf

def N(x):
    """normal CDF"""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def bs_call(S0, K, T, r, sigma):
    """Black-Scholes EU option"""
    if T <= 0:
        return max(S0 - K, 0.0)
    d1 = (log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)
    return S0 * N(d1) - K * exp(-r*T) * N(d2)

def bs_put(S0, K, T, r, sigma):
    """Black-Scholes EU option"""
    if T <= 0:
        return max(K - S0, 0.0)
    d1 = (log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)
    return K * exp(-r*T) * N(-d2) - S0 * N(-d1)
