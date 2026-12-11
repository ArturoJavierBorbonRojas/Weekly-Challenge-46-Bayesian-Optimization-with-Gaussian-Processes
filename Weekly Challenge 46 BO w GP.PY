import numpy as np
import math

# Week 46: Bayesian Optimization with Gaussian Processes from Scratch
# Author: Ing. Arturo Javier Borbon Rojas

print("🎯 Initializing Bayesian Optimization (Gaussian Process + EI) Engine...")
print("-" * 65)

# 1. Black-Box Objective Function (Simulating Model Validation F1-Score vs. Hyperparameter)
def objective_function(x):
    """
    Simulates an expensive cross-validation F1-score (0.0 to 1.0)
    as a non-convex function of a hyperparameter x in [0, 10]
    (e.g., scaled regularization or tree depth parameter).
    """
    return np.sin(x) * np.cos(0.5 * x) * 0.15 + 0.78 - 0.005 * (x - 4.2) ** 2

# 2. Pure Python/NumPy Normal PDF & CDF for Expected Improvement
def norm_pdf(z):
    return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * z ** 2)

def norm_cdf(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / np.sqrt(2.0)))

# 3. Gaussian Process Surrogate Model
class GaussianProcess:
    def __init__(self, length_scale=1.0, sigma_f=1.0, noise=1e-6):
        self.l = length_scale
        self.sigma_f = sigma_f
        self.noise = noise
        self.X_train = None
        self.y_train = None
        self.K_inv = None

    def rbf_kernel(self, X1, X2):
        """Squared Exponential (RBF) covariance kernel."""
        sqdist = np.sum(X1 ** 2, axis=1).reshape(-1, 1) + np.sum(X2 ** 2, axis=1) - 2 * np.dot(X1, X2.T)
        return (self.sigma_f ** 2) * np.exp(-0.5 / (self.l ** 2) * sqdist)

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        K = self.rbf_kernel(X, X) + self.noise * np.eye(len(X))
        self.K_inv = np.linalg.inv(K)

    def predict(self, X_star):
        """Computes posterior mean (mu) and standard deviation (sigma) at candidate points."""
        K_s = self.rbf_kernel(self.X_train, X_star)
        K_ss = self.rbf_kernel(X_star, X_star)
        
        mu = K_s.T.dot(self.K_inv).dot(self.y_train)
        cov = K_ss - K_s.T.dot(self.K_inv).dot(K_s)
        sigma = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        return mu.ravel(), sigma.ravel()

# 4. Acquisition Function: Expected Improvement (EI)
def expected_improvement(X_candidates, gp, y_best, xi=0.01):
    """Balances exploration (high sigma) and exploitation (high mu)."""
    mu, sigma = gp.predict(X_candidates)
    improvement = mu - y_best - xi
    Z = improvement / sigma
    ei = improvement * norm_cdf(Z) + sigma * norm_pdf(Z)
    ei[sigma == 0.0] = 0.0
    return ei

# --- Run Bayesian Optimization Loop ---
np.random.seed(42)

# Search space: 500 candidate hyperparameter values between 0.0 and 10.0
X_grid = np.linspace(0.0, 10.0, 500).reshape(-1, 1)

# Start with 2 random initial evaluations
X_obs = np.array([[1.0], [8.5]])
y_obs = objective_function(X_obs)

gp = GaussianProcess(length_scale=1.2, sigma_f=0.2, noise=1e-5)
n_iterations = 8

print(f"⚙️ Starting with {len(X_obs)} initial samples. Running {n_iterations} Bayesian iterations:")

for i in range(n_iterations):
    # 1. Fit Gaussian Process to all observations so far
    gp.fit(X_obs, y_obs)
    
    # 2. Compute Expected Improvement across the search space
    y_best = np.max(y_obs)
    ei_values = expected_improvement(X_grid, gp, y_best, xi=0.01)
    
    # 3. Select the next hyperparameter point that maximizes EI
    next_x = X_grid[np.argmax(ei_values)].reshape(1, 1)
    next_y = objective_function(next_x)
    
    # 4. Append new evaluation to history
    X_obs = np.vstack((X_obs, next_x))
    y_obs = np.vstack((y_obs, next_y))
    
    print(f"   ➔ Iter {i+1:02d} | Tested x = {next_x[0,0]:5.2f} | F1-Score = {next_y[0,0]:.4f} | Best so far = {np.max(y_obs):.4f}")

# --- Compare against True Global Optimum ---
best_idx = np.argmax(y_obs)
true_best_idx = np.argmax(objective_function(X_grid))

print("-" * 65)
print("🏆 OPTIMIZATION RESULTS:")
print(f"   Bayesian Optimum Found:  x = {X_obs[best_idx, 0]:.3f} ➔ F1-Score = {y_obs[best_idx, 0]:.4f}")
print(f"   True Global Optimum:     x = {X_grid[true_best_idx, 0]:.3f} ➔ F1-Score = {objective_function(X_grid[true_best_idx, 0]):.4f}")
print(f"   Total Evaluations Used:  {len(X_obs)} (vs. 500 for exhaustive Grid Search)")