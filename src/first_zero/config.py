"""Parameters of the experiments in the report (Table 1 and the figure captions)."""

# bridge B(0) = A, B(T) = B_END
A, B_END, T = -1.0, 1.0, 2.0

# Table 1: scaling experiments (Figs. 1 and 2)
EPS_GRID = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
DELTA_GRID = [1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
SEEDS = [0, 1, 2, 3, 4]
PATHS_SCALING = 500

# Fig. 2 (b): reproducibility across seeds at one threshold
EPS_SEED_PANEL = 1e-10

# Fig. 3: one run of the algorithm, with a step floor above delta so that halving is visible
SINGLE_RUN = dict(eps=1e-10, delta=1e-13, min_step=1e-5, seed=4)

# Fig. 4: probability of having missed the first zero
PATHS_MISS = 300
SEED_MISS = 0

# Fig. 5: lines g(t) = ALPHA + beta t of several slopes (beta = 0 is the zero level)
ALPHA = 0.0
BETAS = [-3.0, -1.0, -0.3, 0.0, 0.2, 0.45]     # alpha + beta T < b, so every line is crossed
PATHS_LINES = 500
SEED_LINES = 0

# Check of t_0 against its exact law (not a figure in the report)
LAW_CHECK = dict(eps=1e-10, delta=1e-12, n_paths=10_000, seed=0)
