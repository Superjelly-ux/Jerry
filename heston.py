import numpy as np

class Heston:
    def __init__(self, kappa, theta, sigma, rho, v0, S0):
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.v0 = v0
        self.S0 = S0

    def simulate(self, r_paths, T=1.0, N=252, seed=42):
        """
        r_paths: interest rate paths obtained from CIR simulation (n_paths, N+1)
        """
        np.random.seed(seed)
        n_paths = r_paths.shape[0]
        dt = T/N
        S = np.zeros((n_paths,N+1))
        v = np.zeros((n_paths,N+1))
        S[:,0] = self.S0
        v[:,0] = self.v0

        for t in range(1,N+1):
            Z1 = np.random.randn(n_paths)
            Z2 = np.random.randn(n_paths)
            dW1 = Z1*np.sqrt(dt)
            dW2 = (self.rho*Z1 + np.sqrt(1-self.rho**2)*Z2)*np.sqrt(dt)

            v[:,t] = np.maximum(v[:,t-1] + self.kappa*(self.theta-v[:,t-1])*dt + self.sigma*np.sqrt(np.maximum(v[:,t-1],0))*dW2, 0)
            r_t = r_paths[:,t-1]
            S[:,t] = S[:,t-1]*np.exp((r_t-0.5*v[:,t-1])*dt + np.sqrt(v[:,t-1])*dW1)
        return S, v
