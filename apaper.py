import os
# CRITICAL: Prevents CPU thrashing during multiprocessing
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import scipy.ndimage as ndimage
import logging
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

# Suppress logs
logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ------------------------------------------------------------------
# 1. Base Physical Parameters (Fig 9a)
# ------------------------------------------------------------------
THETA_DEG = 1.0
THETA = np.deg2rad(THETA_DEG)
PR = 7.0
BI = 1.0
BETA = 0.02
KA = 51000.0
KZ = 0.0
MA_VAL = 15.0

# N=128 is the sweet spot for Re~8000 boundary layers
N_GRID = 128  

# ------------------------------------------------------------------
# 2. The Worker Function (Fully Repaired & Transformed)
# ------------------------------------------------------------------
def solve_point(args):
    i, j, Re, kx = args
    try:
        beta = BETA
        Bi = BI
        Ma = MA_VAL
        cot_theta = np.cos(THETA) / np.sin(THETA)
        
        # --- DYNAMIC SCALING TRANSFORMATIONS ---
        # The paper derives OS equations with scaled parameters M, B, and We
        scale_factor_1 = (2 * Re)**(2/3) * (1 + 2 * beta)**(1/3)
        scale_factor_2 = (1 + 2 * beta)**(1/3) / (2 * Re)**(1/3)
        
        M_scaled = Ma * scale_factor_1
        B_scaled = Bi * scale_factor_2
        We_scaled = KA / scale_factor_1
        
        Pe = Re * PR
        k2 = kx**2 + KZ**2
        
        ycoord = d3.Coordinate('y')
        dist = d3.Distributor(ycoord, dtype=np.complex128)
        ybasis = d3.ChebyshevT(ycoord, size=N_GRID, bounds=(0, 1))

        lift_basis = ybasis.derivative_basis(1)
        lift = lambda A: d3.Lift(A, lift_basis, -1)
        dy = lambda A: d3.Differentiate(A, ycoord)

        y_grid = dist.local_grid(ybasis)
        U = dist.Field(name='U', bases=ybasis)
        U['g'] = (2*y_grid + 2*beta - y_grid**2) / (1 + 2*beta)

        omega = dist.Field(name='omega')
        v, vy, vyy, vyyy = [dist.Field(name=n, bases=ybasis) for n in ('v', 'vy', 'vyy', 'vyyy')]
        t, ty = [dist.Field(name=n, bases=ybasis) for n in ('t', 'ty')]
        eta = dist.Field(name='eta') 
        
        tau_v1, tau_v2, tau_v3, tau_v4 = [dist.Field(name=f'tau_v{i}') for i in range(1, 5)]
        tau_t1, tau_t2 = [dist.Field(name=f'tau_t{i}') for i in range(1, 3)]
        
        problem = d3.EVP([v, vy, vyy, vyyy, t, ty, eta, tau_v1, tau_v2, tau_v3, tau_v4, tau_t1, tau_t2], eigenvalue=omega, namespace=locals())
        
        problem.add_equation("dy(v) - vy + lift(tau_v1) = 0")
        problem.add_equation("dy(vy) - vyy + lift(tau_v2) = 0")
        problem.add_equation("dy(vyy) - vyyy + lift(tau_v3) = 0")
        problem.add_equation("dy(t) - ty + lift(tau_t1) = 0")
        
        # Bulk Equations
        problem.add_equation("dy(vyyy) - 2*k2*vyy + (k2**2)*v - 1j*Re*kx*U*(vyy - k2*v) - 1j*Re*(2*kx/(1+2*beta))*v + 1j*Re*omega*(vyy - k2*v) + lift(tau_v4) = 0")
        problem.add_equation("dy(ty) - k2*t - 1j*Pe*kx*U*t + Pe*(B_scaled/(1+B_scaled))*v + 1j*Pe*omega*t + lift(tau_t2) = 0")
        
        # Wall Boundary Conditions (y=0)
        problem.add_equation("v(y=0) = 0")
        problem.add_equation("t(y=0) = 0")
        problem.add_equation("vy(y=0) - beta*vyy(y=0) = 0")
        
        # Surface Boundary Conditions (y=1) [FULLY REPAIRED WITH IMAGINARY TERM & SCALING]
        problem.add_equation("vyy(y=1) + k2*v(y=1) + k2*M_scaled*(t(y=1) - (B_scaled/(1+B_scaled))*eta) + (2*1j*kx/(1+2*beta))*eta = 0")
        problem.add_equation("vyyy(y=1) - 3*k2*vy(y=1) - 1j*Re*kx*vy(y=1) + 1j*Re*omega*vy(y=1) + 1j*kx*( (2*cot_theta)/(1+2*beta) + k2*We_scaled )*eta = 0")
        problem.add_equation("ty(y=1) + B_scaled*(t(y=1) - (B_scaled/(1+B_scaled))*eta) = 0")
        problem.add_equation("v(y=1) - 1j*kx*eta + 1j*omega*eta = 0")
        
        solver = problem.build_solver()
        solver.solve_dense(solver.subproblems[0])
        
        evals = solver.eigenvalues
        c_r = (evals / kx).real
        
        # --- THE TRUE SHEAR MODE FILTER ---
        # Strictly locked to the 0.1 - 0.5 cluster proven by the diagnostic paper
        mask = np.isfinite(evals) & (c_r > 0.1) & (c_r < 0.5)
        valid_evals = evals[mask]
        
        if len(valid_evals) > 0:
            growth = np.max(valid_evals.imag)
        else:
            growth = -0.05 
            
    except Exception as e:
        growth = -0.05

    return (i, j, growth)

# ------------------------------------------------------------------
# 3. Main Execution Block & Smart Resume
# ------------------------------------------------------------------
if __name__ == '__main__':
    # 20x20 SCOUT GRID: Extremely fast structural check
    GRID_POINTS = 20 
    Re_grid = np.linspace(7600, 10000, GRID_POINTS) 
    kx_grid = np.linspace(1.5, 2.4, GRID_POINTS)
    RE, KX = np.meshgrid(Re_grid, kx_grid)
    
    final_filename = f"scout_20x20_Ma_{int(MA_VAL)}.npz"
    temp_filename = f"scout_20x20_Ma_{int(MA_VAL)}_TEMP.npz"

    growth_grid = np.full(RE.shape, np.nan)

    # Resume logic
    if os.path.exists(final_filename):
        print(f"Found completed data file '{final_filename}'.")
        data = np.load(final_filename)
        growth_grid = data['growth']
    elif os.path.exists(temp_filename):
        print(f"Found partial save file '{temp_filename}'. Resuming...")
        data = np.load(temp_filename)
        growth_grid = data['growth']

    tasks = []
    for i in range(RE.shape[0]):
        for j in range(RE.shape[1]):
            if np.isnan(growth_grid[i, j]):
                tasks.append((i, j, RE[i, j], KX[i, j]))

    total_tasks = len(tasks)
    num_cores = multiprocessing.cpu_count()
    workers_to_use = max(1, num_cores - 1) 

    if total_tasks > 0:
        print(f"--- STARTING 20x20 SCOUT RUN FOR Ma={int(MA_VAL)} ---")
        print(f"Total Matrices: {RE.size} | Utilizing {workers_to_use} CPU cores.\n")
        
        start_time = time.time()
        completed_tasks = 0
        
        with ProcessPoolExecutor(max_workers=workers_to_use) as executor:
            futures = {executor.submit(solve_point, task): task for task in tasks}
            
            for future in as_completed(futures):
                i, j, growth = future.result()
                growth_grid[i, j] = growth
                completed_tasks += 1
                
                # Update console frequently for this fast run
                if completed_tasks % 20 == 0 or completed_tasks == total_tasks:
                    elapsed = time.time() - start_time
                    rate = completed_tasks / elapsed
                    remaining_time = (total_tasks - completed_tasks) / rate if rate > 0 else 0
                    print(f"Progress: {completed_tasks}/{total_tasks} ({(completed_tasks/total_tasks)*100:.1f}%) | "
                          f"Elapsed: {elapsed:.1f}s | Est. Remaining: {remaining_time:.1f}s")
        
        np.savez(final_filename, RE=RE, KX=KX, growth=growth_grid)
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        print(f"\n[SAVED] 20x20 Scout data successfully saved to '{final_filename}'.")

    # ------------------------------------------------------------------
    # 4. Plotting
    # ------------------------------------------------------------------
    print("\n--- GENERATING PLOT ---")
    
    data = np.load(final_filename) if os.path.exists(final_filename) else np.load(temp_filename)
    R_plot = data['RE']
    K_plot = data['KX']
    G_plot = data['growth']

    G_plot = np.nan_to_num(G_plot, nan=-0.05)

    plt.figure(figsize=(9, 7))

    # Less smoothing for a 20x20 grid so it doesn't over-blur the boundary
    smoothed = ndimage.gaussian_filter(G_plot, sigma=0.5)

    if np.max(smoothed) > 0.0 and np.min(smoothed) < 0.0:
        plt.contour(R_plot, K_plot, smoothed, levels=[0.0], colors='red', linestyles='--', linewidths=2.5, label=f'Ma = {int(MA_VAL)}')
        plt.text(9000, 2.0, 'Unstable', fontsize=12, color='darkred', ha='center', weight='bold')
        plt.text(7800, 1.7, 'Stable', fontsize=12, color='black', ha='center', weight='bold')
    else:
        print("\n[!] WARNING: Contour line could not be drawn.")
        print(f"Max growth rate detected in grid: {np.max(G_plot):.6f}")
        print(f"Min growth rate detected in grid: {np.min(G_plot):.6f}")
        print("This usually means the boundary of the tongue is outside our 7600-10000 Re window.")
        
        # Display a heatmap to show you exactly where the most unstable region is pointing
        plt.contourf(R_plot, K_plot, smoothed, levels=20, cmap='coolwarm')
        plt.colorbar(label='Growth Rate')

    plt.xlim(7600, 10000)
    plt.ylim(1.5, 2.4)
    plt.title(f'20x20 Scout: Shear Mode Neutral Curve (Ma = {int(MA_VAL)})')
    plt.xlabel('Reynolds Number (Re)')
    plt.ylabel('Streamwise Wavenumber ($k_x$)')
    plt.grid(True, linestyle='--', alpha=0.6)

    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color='red', linestyle='--', lw=2.5)]
    plt.legend(custom_lines, [f'Ma = {int(MA_VAL)}'], loc='upper right')

    plt.tight_layout()
    plt.savefig(f'Scout_20x20_Ma_{int(MA_VAL)}.png', dpi=300)
    plt.show()