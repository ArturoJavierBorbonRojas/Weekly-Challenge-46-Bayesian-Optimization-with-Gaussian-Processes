#  Weekly Challenge 46: Bayesian Optimization (Gaussian Processes & Expected Improvement from Scratch)

## Description
For Week 46, I implemented **Bayesian Optimization** from scratch using pure Python and NumPy.

When tuning hyperparameters for expensive Machine Learning models (such as Gradient Boosting or Deep Autoencoders on large educational datasets), exhaustive Grid Search is computationally prohibitive and Random Search ignores past evaluations. Bayesian Optimization solves this by building a probabilistic surrogate model—a **Gaussian Process (GP)**—to estimate both the expected performance and the uncertainty across the entire search space, selecting the next most promising point via an acquisition function.

## How it works (The Math)
1. **RBF Covariance Kernel:** Measures similarity between hyperparameter points $x_1$ and $x_2$:
   $$k(x_1, x_2) = \sigma_f^2 \exp\left(-\frac{\|x_1 - x_2\|^2}{2l^2}\right)$$
2. **Gaussian Process Posterior:** Given observed evaluations $(X, y)$, the posterior predictive mean $\mu_*$ and covariance $\Sigma_*$ for candidate points $X_*$ are computed analytically:
   $$\mu_* = K_*^T (K + \sigma_n^2 I)^{-1} y$$
   $$\Sigma_* = K_{**} - K_*^T (K + \sigma_n^2 I)^{-1} K_*$$
3. **Expected Improvement (EI):** Balances **exploitation** (high $\mu$) and **exploration** (high $\sigma$) to select the next point to evaluate:
   $$\text{EI}(x) = (\mu(x) - y_{\text{best}} - \xi)\Phi(Z) + \sigma(x)\phi(Z), \quad Z = \frac{\mu(x) - y_{\text{best}} - \xi}{\sigma(x)}$$

## Technical Highlights
* **Zero ML/SciPy Dependencies:** Even the standard normal PDF ($\phi$) and CDF ($\Phi$) required for Expected Improvement are computed natively using `math.erf` and `NumPy`.
* **Sample Efficiency:** Converges to the true global optimum of a non-convex objective function in just 10 total evaluations (compared to 500 evaluations for an exhaustive grid).

## Dependencies
* Python 3.14.3
* NumPy
