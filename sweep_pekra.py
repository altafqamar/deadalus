import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
from mpi4py import MPI
import time

# ==========================================
# 0. MPI & Logging Setup
# ==========================================
comm = MPI.COMM_WORLD
rank = comm.rank
size = comm.size

# Suppress Dedalus logs so the terminal isn't overwhelmed
logging.getLogger('dedalus').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ==========================================
# 1. Fixed Parameters: Penetrative Convection
# ==========================================
Nz = 96           
Lz = 2.0          
Pr = 7.0          
S_fixed = 0.1     
T_max_scaled = 0.4 

# Smooth progression to capture the transition
Ra_list = [0, 1e7, 2e7, 3e7, 5e7]
colors = ['black', 'royalblue', 'mediumseagreen', 'orange', 'crimson'] 

zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=np.complex128)
zbasis = d3.ChebyshevT(zcoord, size=Nz, bounds=(-1, 1))
z = dist.local_grid(zbasis)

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
def compute_growth_rate(Re_val, alpha_val, Ra_val):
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
    problem.add_equation("-1j*alpha_val*c*u + U_base*dx(u) + w*U_dz + dx(p) - (1/Re_val)*(dx(dx(u)) + dz(dz(u))) + lift(tau[1]) + lift2(tau[2]) = 0")
    
    # Z-Momentum (Penetrative Convection)
    problem.add_equation("-1j*alpha_val*c*w + U_base*dx(w) + dz(p) - (1/Re_val)*(dx(dx(w)) + dz(dz(w))) - (2*Ra_val/(Re_val**2 * Pr))*(T_base - T_max_scaled)*theta + lift(tau[3]) + lift2(tau[4]) = 0")
    
    problem.add_equation("-1j*alpha_val*c*theta + U_base*dx(theta) + w*T_dz - (1/(Re_val*Pr))*(dx(dx(theta)) + dz(dz(theta))) + lift(tau[5]) + lift2(tau[6]) = 0")

    problem.add_equation("u(z='left')=0"); problem.add_equation("w(z='left')=0"); problem.add_equation("theta(z='left')=0")
    problem.add_equation("u(z='right') + eta*U_dz(z='right') = 0")
    problem.add_equation("w(z='right') + 1j*alpha_val*c*eta - U_base(z='right')*dx(eta) = 0")
    problem.add_equation("theta(z='right') + eta*T_dz(z='right') = 0")
    
    problem.add_equation(f"-1j*alpha_val*c*eta + (1/(Re_val*Pr*{S_fixed})) * dz(theta)(z='right') = 0")
    problem.add_equation("integ(p) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    ev = solver.eigenvalues[np.isfinite(solver.eigenvalues)]
    ev = ev[np.abs(ev.imag) < 50]
    
    if len(ev) > 0:
        return np.max(alpha_val * ev.imag)
    return -1e10

# ==========================================
# 3. High-Fidelity Target Grid
# ==========================================
num_re = 100
num_alpha = 100

# Widened bounds to capture low-Re buoyancy and high-Re shear simultaneously
Re_grid_vals = np.linspace(50, 12000, num_re)
alpha_grid_vals = np.linspace(0.1, 1.5, num_alpha)

Re_grid, alpha_grid = np.meshgrid(Re_grid_vals, alpha_grid_vals)
total_points = num_re * num_alpha

results_dict = {}

# ==========================================
# 4. The MPI Sweep Loops
# ==========================================
if rank == 0:
    logger.info("==================================================")
    logger.info(f"Starting High-Fidelity Sweep: {total_points * len(Ra_list)} total solves.")
    logger.info("==================================================")
    start_time = time.time()

for Ra_val in Ra_list:
    if rank == 0:
        logger.info(f"\n--- Sweeping for Ra = {Ra_val:.1e} ---")
        
    local_growth_flat = np.full(total_points, -1e10)
    
    count = 0
    for idx in range(rank, total_points, size):
        i, j = divmod(idx, num_re)
        local_growth_flat[idx] = compute_growth_rate(Re_grid[i, j], alpha_grid[i, j], Ra_val)
        count += 1
        if rank == 0 and count % 50 == 0:
            logger.info(f"  Rank 0 Progress: ~{count*size}/{total_points} solves completed.")

    comm.Barrier()
    global_growth_flat = np.full(total_points, -1e10)
    comm.Reduce(local_growth_flat, global_growth_flat, op=MPI.MAX, root=0)
    
    if rank == 0:
        results_dict[f"Ra_{Ra_val}"] = global_growth_flat.reshape((num_alpha, num_re))

# ==========================================
# 5. Data Export & Plotting (Rank 0 Only)
# ==========================================
if rank == 0:
    elapsed = time.time() - start_time
    logger.info(f"\nAll sweeps complete in {elapsed/60:.2f} minutes.")
    
    # SAVE THE DATA SECURELY
    save_file = 'neutral_curves_data.npz'
    np.savez(save_file, Re_grid=Re_grid, alpha_grid=alpha_grid, **results_dict)
    logger.info(f"Data safely exported to '{save_file}'")

    # GENERATE THE MASTER PLOT
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for idx, Ra_val in enumerate(Ra_list):
        growth_rates = results_dict[f"Ra_{Ra_val}"]
        
        # Thicker lines (3.0) for better visibility
        contour = ax.contour(Re_grid, alpha_grid, growth_rates, levels=[0.0], 
                             colors=[colors[idx]], linewidths=3.0)
        
        # Legend proxy
        ax.plot([], [], color=colors[idx], linewidth=3.0, label=f'Ra = {Ra_val:.1e}')
        
        # Inline labels with background boxes for readability
        try:
            ax.clabel(contour, inline=True, fmt=f'Ra={Ra_val:.1e}', 
                      fontsize=11, manual=False, inline_spacing=10)
        except Exception:
            pass

    # --- VISUAL GRID UPGRADES ---
    ax.set_xlabel('Reynolds Number ($Re$)', fontsize=15, fontweight='bold')
    ax.set_ylabel(r'Wavenumber ($\alpha$)', fontsize=15, fontweight='bold')
    ax.set_title(f'Evolution of Neutral Stability Curve\n(Pr={Pr}, S={S_fixed}, $T_{{max}}$ Anomaly Included)', 
                 fontsize=17, fontweight='bold', pad=15)
    
    ax.set_xlim(Re_grid_vals.min(), Re_grid_vals.max())
    ax.set_ylim(alpha_grid_vals.min(), alpha_grid_vals.max())
    
    # Turn on minor ticks
    ax.minorticks_on()
    
    # Customize major grid (slightly darker/thicker)
    ax.grid(which='major', linestyle='-', linewidth=0.8, color='gray', alpha=0.5)
    
    # Customize minor grid (faint dotted lines)
    ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray', alpha=0.3)
    
    # Tick label formatting
    ax.tick_params(axis='both', which='major', labelsize=12)
    
    # Thicker plot borders (spines)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        
    ax.legend(loc='lower right', fontsize=13, framealpha=0.95, edgecolor='black')
    plt.tight_layout()
    
    # Save as high-res PNG and vector PDF for LaTeX
    plt.savefig('Re_alpha_evolution_HR.png', dpi=600, bbox_inches='tight')
    plt.savefig('Re_alpha_evolution_HR.pdf', bbox_inches='tight')
    
    logger.info("High-res plots (PNG and PDF) saved successfully.")
    plt.show()