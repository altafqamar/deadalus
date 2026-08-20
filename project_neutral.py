import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpi4py import MPI
import time

# ==========================================
# 0. MPI Initialization & Logging setup
# ==========================================
comm = MPI.COMM_WORLD
rank = comm.rank
size = comm.size

# Suppress Dedalus solver logs to keep the console clean
logging.getLogger('dedalus').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ==========================================
# 1. Global Parameters & Setup
# ==========================================
Nz = 128 
Lz = 2.0

Pr = 7.0
Ra_nl = 0.0
T_max_scaled = 0.4 

# Base Dedalus Setup
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=np.complex128)
zbasis = d3.ChebyshevT(zcoord, size=Nz, bounds=(-1, 1))
z = dist.local_grid(zbasis)

# ==========================================
# 2. EVP Solver Function
# ==========================================
def compute_max_growth_rate(Re_val, alpha_val):
    """Builds and solves the full multi-physics EVP for a given Re and alpha."""
    p = dist.Field(name='p', bases=zbasis)
    u = dist.Field(name='u', bases=zbasis)
    w = dist.Field(name='w', bases=zbasis)
    theta = dist.Field(name='theta', bases=zbasis)
    eta = dist.Field(name='eta') 
    
    tau_p   = dist.Field(name='tau_p')
    tau_u1  = dist.Field(name='tau_u1')
    tau_u2  = dist.Field(name='tau_u2')
    tau_w1  = dist.Field(name='tau_w1')
    tau_w2  = dist.Field(name='tau_w2')
    tau_t1  = dist.Field(name='tau_t1')
    tau_t2  = dist.Field(name='tau_t2')
    sigma   = dist.Field(name='sigma')

    U_base = dist.Field(bases=zbasis)
    U_base['g'] = 1.0 - z**2
    U_dz = dist.Field(bases=zbasis)
    U_dz['g'] = -2.0 * z

    T_base = dist.Field(bases=zbasis)
    T_base['g'] = 0.5 * (1.0 - z)
    T_dz = dist.Field(bases=zbasis)
    T_dz['g'] = -0.5

    dz = lambda A: d3.Differentiate(A, zcoord)
    dx = lambda A: 1j * alpha_val * A
    lift_basis = zbasis.derivative_basis(1)
    lift = lambda A: d3.Lift(A, lift_basis, -1)
    lift2 = lambda A: d3.Lift(A, lift_basis, -2)

    ns = globals().copy()
    ns.update(locals())

    problem = d3.EVP([p, u, w, theta, eta, 
                      tau_p, tau_u1, tau_u2, tau_w1, tau_w2, tau_t1, tau_t2], 
                     eigenvalue=sigma, namespace=ns)

    problem.add_equation("dx(u) + dz(w) + tau_p = 0")
    problem.add_equation("sigma*u + U_base*dx(u) + w*U_dz + dx(p) - (1/Re_val)*(dx(dx(u)) + dz(dz(u))) + lift(tau_u1) + lift2(tau_u2) = 0")
    problem.add_equation("sigma*w + U_base*dx(w) + dz(p) - (1/Re_val)*(dx(dx(w)) + dz(dz(w))) - Ra_nl*(T_base - T_max_scaled)*theta + lift(tau_w1) + lift2(tau_w2) = 0")
    problem.add_equation("sigma*theta + U_base*dx(theta) + w*T_dz - (1/(Re_val*Pr))*(dx(dx(theta)) + dz(dz(theta))) + lift(tau_t1) + lift2(tau_t2) = 0")

    problem.add_equation("u(z='left') = 0")
    problem.add_equation("w(z='left') = 0")
    problem.add_equation("theta(z='left') = 0")
    problem.add_equation("u(z='right') + eta*U_dz(z='right') = 0")
    problem.add_equation("w(z='right') - sigma*eta - U_base(z='right')*dx(eta) = 0")
    problem.add_equation("theta(z='right') + eta*T_dz(z='right') = 0")
    problem.add_equation("eta = 0") 
    problem.add_equation("integ(p) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    valid_evals = evals[np.isfinite(evals)]
    valid_evals = valid_evals[np.abs(valid_evals) < 1e2]
    
    if len(valid_evals) > 0:
        return np.max(valid_evals.real)
    else:
        return -1e10  # Very negative number as fallback

# ==========================================
# 3. MPI Distributed Parameter Sweep
# ==========================================
num_re_points = 100
num_alpha_points = 100

Re_list = np.linspace(4000, 10000, num_re_points)
alpha_list = np.linspace(0.7, 1.2, num_alpha_points)

Re_grid, alpha_grid = np.meshgrid(Re_list, alpha_list)
total_points = num_re_points * num_alpha_points

# Initialize a flat 1D array for easier MPI distribution
local_growth_rates_flat = np.full(total_points, -1e10)

if rank == 0:
    logger.info(f"Starting MPI sweep with {size} cores for {total_points} total solves...")
    start_time = time.time()

# Round-robin distribution across available cores
points_calculated = 0
for idx in range(rank, total_points, size):
    i = idx // num_re_points
    j = idx % num_re_points
    local_growth_rates_flat[idx] = compute_max_growth_rate(Re_grid[i, j], alpha_grid[i, j])
    points_calculated += 1
    
    if rank == 0 and points_calculated % 25 == 0:
        logger.info(f"Rank 0 Progress: ~{points_calculated * size}/{total_points} total solves completed.")

# Synchronize and gather all data to Rank 0
comm.Barrier()
global_growth_rates_flat = np.full(total_points, -1e10)
# Using MPI.MAX means the dummy -1e10 values get overwritten by actual computed values
comm.Reduce(local_growth_rates_flat, global_growth_rates_flat, op=MPI.MAX, root=0)

# ==========================================
# 4. Plotting (Only on Rank 0)
# ==========================================
if rank == 0:
    elapsed_time = time.time() - start_time
    logger.info(f"Sweep complete in {elapsed_time:.2f} seconds. Generating plot...")
    
    # Reshape back to 2D
    growth_rates = global_growth_rates_flat.reshape((num_alpha_points, num_re_points))

    plt.figure(figsize=(10, 7))

    norm = TwoSlopeNorm(vcenter=0.0, vmin=growth_rates.min(), vmax=growth_rates.max())
    contour_filled = plt.contourf(Re_grid, alpha_grid, growth_rates, levels=100, cmap='RdBu_r', norm=norm, alpha=0.9)
    cbar = plt.colorbar(contour_filled, label=r'Maximum Growth Rate $\Re(\sigma)$')

    neutral_curve = plt.contour(Re_grid, alpha_grid, growth_rates, levels=[0.0], colors='black', linewidths=2.5)
    plt.clabel(neutral_curve, inline=True, fmt='Neutral Curve (0.0)', fontsize=12)

    Re_crit_theory = 5772.22
    alpha_crit_theory = 1.02056
    plt.scatter(Re_crit_theory, alpha_crit_theory, color='lime', s=150, edgecolor='black', zorder=5, label='Theoretical Critical Point\n(Re=5772, $\\alpha$=1.02)')

    plt.xlabel('Reynolds Number (Re)', fontsize=14)
    plt.ylabel(r'Streamwise Wavenumber ($\alpha$)', fontsize=14)
    plt.title('High-Resolution Neutral Stability Curve (Ra=0)', fontsize=16)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig('neutral_curve_100x100.png', dpi=300)
    logger.info("Plot saved as 'neutral_curve_100x100.png'.")