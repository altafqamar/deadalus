import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging
import time

# Suppress terminal clutter
logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1. CORE UNIFIED SOLVER (EVP)
# ==========================================
def solve_unified_evp(Nz, Ra, Pe, k, Pr=7.0, Lambda=0.1, S=10.0):
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis = d3.Chebyshev(zcoord, size=Nz, bounds=(0, 1))
    z = dist.local_grid(basis)
    
    U_base = dist.Field(name='U_base', bases=basis)
    U_base['g'] = 1 - z
    
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_basis = basis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, lift_basis, n)
    
    gamma2 = k**2
    d0 = Lambda

    w, theta_l, theta_s, h, sigma = (dist.Field(name=n, bases=basis if n!='h' and n!='sigma' else None) 
                                     for n in ['w', 'theta_l', 'theta_s', 'h', 'sigma'])
    
    tau_w1, tau_w2, tau_w3, tau_w4 = (dist.Field(name=f'tau_w{i}') for i in range(1,5))
    tau_tl1, tau_tl2 = (dist.Field(name=f'tau_tl{i}') for i in range(1,3))
    tau_ts1, tau_ts2 = (dist.Field(name=f'tau_ts1'), dist.Field(name=f'tau_ts2'))

    problem = d3.EVP([w, theta_l, theta_s, h, tau_w1, tau_w2, tau_w3, tau_w4, 
                      tau_tl1, tau_tl2, tau_ts1, tau_ts2], eigenvalue=sigma, namespace=locals())

    problem.add_equation("dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w - gamma2 * Ra * theta_l - (sigma/Pr)*( dz(dz(w)) - gamma2*w ) - (1j*k*Pe/Pr)*U_base*( dz(dz(w)) - gamma2*w ) + lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) = 0")
    problem.add_equation("dz(dz(theta_l)) - gamma2*theta_l + w - sigma*theta_l - 1j*k*Pe*U_base*theta_l + lift(tau_tl1,-1) + lift(tau_tl2,-2) = 0")
    problem.add_equation("(1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s - sigma*theta_s + lift(tau_ts1,-1) + lift(tau_ts2,-2) = 0")
    problem.add_equation("-(1/S)*dz(theta_l)(z=1) + (1/(S*d0))*dz(theta_s)(z=0) - sigma*h = 0")

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) + 1j*k*Pe*h = 0") 
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=0) - h = 0")
    problem.add_equation("theta_s(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    c = solver.eigenvalues
    mask = (np.real(c) < 50.0) & (np.abs(np.imag(c)) < 100.0)
    valid_modes = c[mask]
    return np.max(np.real(valid_modes)) if len(valid_modes) > 0 else np.nan

# ==========================================
# 2. LOGARITHMIC SWEEP & ZERO-CROSSING MATH
# ==========================================
if __name__ == '__main__':
    # Using the unstable baseline from the paper
    Ra_val = 1700
    k_val = 3.030
    d0_val = 0.1
    Pr_val = 7.0
    
    # 150 points for a perfectly smooth curve
    Pe_visc_array = np.logspace(-3, 0.5, 150)
    growth_rates = []
    
    print(f"Starting High-Res Semi-Log Sweep (150 points) for Ra = {Ra_val}...")
    start_time = time.time()
    
    for Pe_v in Pe_visc_array:
        Pe_thermal = Pe_v * Pr_val
        sigma = solve_unified_evp(Nz=80, Ra=Ra_val, Pe=Pe_thermal, k=k_val, Lambda=d0_val)
        growth_rates.append(sigma)
        
    print(f"Sweep Complete! Total time: {(time.time() - start_time) / 60:.2f} minutes.")

    # Convert to numpy arrays for interpolation
    pe_arr = np.array(Pe_visc_array)
    sigma_arr = np.array(growth_rates)
    
    # Filter any NaNs before interpolation
    valid_mask = ~np.isnan(sigma_arr)
    pe_valid = pe_arr[valid_mask]
    sigma_valid = sigma_arr[valid_mask]

    # Interpolate the exact point where sigma hits 0
    # We flip the arrays because np.interp requires the x-values (sigma) to be increasing
    crit_pe_viscous = np.interp(0, np.flip(sigma_valid), np.flip(pe_valid))
    print(f"\n--> Exact Computed Stabilization Threshold: Pe = {crit_pe_viscous:.4f}")

    # ==========================================
    # 3. PLOTTING
    # ==========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # The main smooth curve
    ax.semilogx(pe_arr, sigma_arr, '-', color='#1f77b4', linewidth=3, zorder=2, label='Max Growth Rate')
    
    # The red dotted zero-line
    ax.axhline(0, color='#ff7f0e', linestyle=':', linewidth=2, zorder=1)
    # --- NEW: Highlight the Critical Threshold ---
    ax.scatter([crit_pe_viscous], [0], color='red', s=100, zorder=5, 
               label=f'Critical Threshold ($Pe \\approx {crit_pe_viscous:.2f}$)')
    # Add a vertical drop-line to the x-axis for visual clarity
    ax.axvline(crit_pe_viscous, color='red', linestyle='--', alpha=0.5, zorder=1)
    
    # Frame formatting
    ax.set_xlim(5e-3, 3) 
    
    # Dynamic y-axis scaling
    max_growth = np.nanmax(sigma_arr)
    min_growth = np.nanmin(sigma_arr)
    ax.set_ylim(bottom=min_growth - 0.2, top=max_growth + 0.2) 
    
    # Clean axis labels
    ax.set_xlabel(r'Péclet Number (Viscous Scaling) $Pe$', fontsize=15, fontstyle='italic')
    ax.set_ylabel(r'Raw Growth Rate $\sigma_r$', fontsize=15, rotation=90)
    ax.set_title(f'Raw Dependence of $\sigma_r$ on Pe\n$d_0={d0_val}, Ra={Ra_val}, \gamma={k_val}$', fontsize=16, fontweight='bold')
    
    ax.tick_params(axis='both', which='major', labelsize=12, direction='in', top=True, right=True)
    ax.legend(frameon=True, fontsize=12, loc='lower left')
    
    plt.tight_layout()
    plt.show()