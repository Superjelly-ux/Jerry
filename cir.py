import numpy as np

class CIR:
    def __init__(self, kappa, theta, sigma, r0):
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.r0 = r0

    def simulate(self, T=1.0, N=252, n_paths=10000, seed=42):
        np.random.seed(seed)
        dt = T/N
        r = np.zeros((n_paths, N+1))
        r[:,0] = self.r0
        for t in range(1,N+1):
            dW = np.random.randn(n_paths)*np.sqrt(dt)
            r[:,t] = np.maximum(r[:,t-1] + self.kappa*(self.theta-r[:,t-1])*dt + self.sigma*np.sqrt(np.maximum(r[:,t-1],0))*dW, 0)
        return r
