import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpi4py import MPI
import time

# ==========================================
# 0. MPI & Logging Setup
# ==========================================
comm = MPI.COMM_WORLD
rank = comm.rank
size = comm.size

# Suppress Dedalus logs so the terminal isn't overwhelmed during the sweep
logging.getLogger('dedalus').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ==========================================
# 1. Fixed Parameters: Penetrative Convection
# ==========================================
Nz = 96           
Lz = 2.0          
Re_fixed = 1000.0  
Pr = 7.0          
S_fixed = 0.1     # Highly active melting interface
T_max_scaled = 0.4 # Density anomaly point (4 degrees C)

zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=np.complex128)
zbasis = d3.ChebyshevT(zcoord, size=Nz, bounds=(-1, 1))
z = dist.local_grid(zbasis)

# Base State Profiles
U_base = dist.Field(bases=zbasis)
U_base['g'] = 1.0 - z**2
U_dz = dist.Field(bases=zbasis)
U_dz['g'] = -2.0 * z

T_base = dist.Field(bases=zbasis)
T_base['g'] = 0.5 * (1.0 - z)
T_dz = dist.Field(bases=zbasis)
T_dz['g'] = -0.5

# ==========================================
# 2. Solver Function
# ==========================================
def compute_growth_rate(Ra_val, alpha_val):
    p, u, w, theta, eta = [dist.Field(name=n, bases=zbasis) if n != 'eta' else dist.Field(name=n) for n in ['p', 'u', 'w', 'theta', 'eta']]
    tau = [dist.Field(name=f'tau_{n}') for n in range(7)]
    c = dist.Field(name='c')

    dz = lambda A: d3.Differentiate(A, zcoord)
    dx = lambda A: 1j * alpha_val * A
    lift = lambda A: d3.Lift(A, zbasis.derivative_basis(1), -1)
    lift2 = lambda A: d3.Lift(A, zbasis.derivative_basis(1), -2)

    ns = globals().copy(); ns.update(locals())
    problem = d3.EVP([p, u, w, theta, eta] + tau, eigenvalue=c, namespace=ns)

    problem.add_equation("dx(u) + dz(w) + tau[0] = 0")
    problem.add_equation("-1j*alpha_val*c*u + U_base*dx(u) + w*U_dz + dx(p) - (1/Re_fixed)*(dx(dx(u)) + dz(dz(u))) + lift(tau[1]) + lift2(tau[2]) = 0")
    
    # Z-Momentum featuring the quadratic density anomaly term
    problem.add_equation("-1j*alpha_val*c*w + U_base*dx(w) + dz(p) - (1/Re_fixed)*(dx(dx(w)) + dz(dz(w))) - (2*Ra_val/(Re_fixed**2 * Pr))*(T_base - T_max_scaled)*theta + lift(tau[3]) + lift2(tau[4]) = 0")
    
    problem.add_equation("-1j*alpha_val*c*theta + U_base*dx(theta) + w*T_dz - (1/(Re_fixed*Pr))*(dx(dx(theta)) + dz(dz(theta))) + lift(tau[5]) + lift2(tau[6]) = 0")

    # Boundary Conditions
    problem.add_equation("u(z='left')=0"); problem.add_equation("w(z='left')=0"); problem.add_equation("theta(z='left')=0")
    problem.add_equation("u(z='right') + eta*U_dz(z='right') = 0")
    problem.add_equation("w(z='right') + 1j*alpha_val*c*eta - U_base(z='right')*dx(eta) = 0")
    problem.add_equation("theta(z='right') + eta*T_dz(z='right') = 0")
    
    # Active Stefan melting condition
    problem.add_equation(f"-1j*alpha_val*c*eta + (1/(Re_fixed*Pr*{S_fixed})) * dz(theta)(z='right') = 0")
    problem.add_equation("integ(p) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    ev = solver.eigenvalues[np.isfinite(solver.eigenvalues)]
    ev = ev[np.abs(ev.imag) < 50]
    
    if len(ev) > 0:
        return np.max(alpha_val * ev.imag)
    return -1e10

# ==========================================
# 3. MPI Parameter Sweep Grid (ZOOMED)
# ==========================================
num_ra = 120
num_alpha = 120

# Zoomed in to center the neutral boundary and resolve the mode competition kink
Ra_list = np.linspace(1e5, 8e6, num_ra)
alpha_list = np.linspace(0.5, 3.5, num_alpha)

Ra_grid, alpha_grid = np.meshgrid(Ra_list, alpha_list)
total_points = num_ra * num_alpha
local_growth_flat = np.full(total_points, -1e10)

if rank == 0:
    logger.info(f"Starting Zoomed Sweep: {total_points} solves across {size} cores...")
    start_time = time.time()

# Distribute the grid points across available MPI cores
count = 0
for idx in range(rank, total_points, size):
    i, j = divmod(idx, num_ra)
    local_growth_flat[idx] = compute_growth_rate(Ra_grid[i, j], alpha_grid[i, j])
    count += 1
    if rank == 0 and count % 10 == 0:
        logger.info(f"Rank 0 Progress: ~{count*size}/{total_points} solves completed.")

# Wait for all cores to finish, then gather the data to Rank 0
comm.Barrier()
global_growth_flat = np.full(total_points, -1e10)
comm.Reduce(local_growth_flat, global_growth_flat, op=MPI.MAX, root=0)

# ==========================================
# 4. Plotting (Rank 0 Only)
# ==========================================
if rank == 0:
    elapsed = time.time() - start_time
    logger.info(f"Sweep complete in {elapsed:.2f} seconds. Generating plot...")
    
    growth_rates = global_growth_flat.reshape((num_alpha, num_ra))

    plt.figure(figsize=(11, 8))
    
    # Use TwoSlopeNorm to center the colormap exactly at growth_rate = 0.0
    norm = TwoSlopeNorm(vcenter=0.0, vmin=growth_rates.min(), vmax=growth_rates.max())
    cf = plt.contourf(Ra_grid, alpha_grid, growth_rates, levels=60, cmap='RdBu_r', norm=norm, alpha=0.9)
    plt.colorbar(cf, label=r'Maximum Growth Rate ($\sigma_r$)')

    # Draw the critical Neutral Stability Curve
    neutral = plt.contour(Ra_grid, alpha_grid, growth_rates, levels=[0.0], colors='black', linewidths=3.0)
    
    # Safely label the contour if it exists in the frame
    try:
        plt.clabel(neutral, inline=True, fmt='Neutral Stability Curve', fontsize=13, manual=False)
    except Exception:
        pass

    plt.xlabel('Rayleigh Number ($Ra$)', fontsize=14)
    plt.ylabel(r'Wavenumber ($\alpha$)', fontsize=14)
    plt.title(f'Zoomed Penetrative Convection Neutral Curve\n(Re={Re_fixed}, S={S_fixed}, $T_{{max}}$ Anomaly Included)', fontsize=16)
    
    # Optional styling
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    # Save the output
    filename = 'neutral_curve_zoomed2.png'
    plt.savefig(filename, dpi=300)
    logger.info(f"Plot saved successfully as '{filename}'")
    plt.show()