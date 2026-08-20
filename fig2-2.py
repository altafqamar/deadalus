import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging
import time
from scipy.optimize import minimize_scalar, brentq

# Suppress terminal clutter
logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1. CORE UNIFIED SOLVER (EVP)
# ==========================================
def solve_unified_evp(Nz, Ra, Pe, k, Pr=7.0, Lambda=0.1, S=10.0, kr=1.3):
    """
    Solves the eigenvalue problem. 
    Note: kr=1.3 is included to match the thermal conductivity of Cyclohexane.
    """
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
    
    # Stefan Condition with the kr parameter to accurately model the solid phase heat flux
    problem.add_equation("-(1/S)*dz(theta_l)(z=1) + (kr/(S*d0))*dz(theta_s)(z=0) - sigma*h = 0")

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
    mask = (np.real(c) < 50.0) & (np.abs(np.imag(c)) < 10.0)
    valid_modes = c[mask]
    return np.max(np.real(valid_modes)) if len(valid_modes) > 0 else -1000.0

# ==========================================
# 2. DOUBLE OPTIMIZATION LOOP
# ==========================================
current_best_k = 3.0

def get_peak_growth(Ra_guess, d0_val):
    """Inner Optimizer: Finds the most unstable wavenumber for a given Rayleigh guess."""
    def objective_k(k_guess):
        # We pass the dynamically changing Ra_guess into the matrix
        return -solve_unified_evp(Nz=64, Ra=Ra_guess, Pe=0.0, k=k_guess, Lambda=d0_val, S=7.0, kr=1.3)
    
    # Search for the optimal cell width (wavenumber)
    res = minimize_scalar(objective_k, bounds=(2.5, 3.2), method='bounded', options={'xatol': 1e-2})
    
    global current_best_k
    current_best_k = res.x
    return -res.fun

def find_critical_Ra(d0_val):
    """Outer Optimizer: Hunts for the exact Rayleigh number where peak growth is 0.0."""
    def objective_Ra(Ra_guess):
        peak = get_peak_growth(Ra_guess, d0_val)
        return peak

    try:
        # Standard bounds for the phase-change baseline (1450 to 1750)
        Ra_c = brentq(objective_Ra, a=1450, b=1750, xtol=0.5)
        return Ra_c, current_best_k
    except ValueError as e:
        print(f"  [!] Failed to find root for d0={d0_val}: {e}")
        return np.nan, np.nan

# ==========================================
# 3. MAIN EXECUTION & PLOTTING
# ==========================================
if __name__ == '__main__':
    # Sweeping various ice thicknesses (from almost zero to 1.0)
    d0_array = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    Ra_c_list = []
    gamma_c_list = []
    
    print("Starting Baseline Thermal Optimization (Pe = 0)...")
    start_time = time.time()
    
    for d0 in d0_array:
        print(f"Optimizing for ice thickness d0 = {d0}...")
        
        Ra_crit, gamma_crit = find_critical_Ra(d0_val=d0)
        
        Ra_c_list.append(Ra_crit)
        gamma_c_list.append(gamma_crit)
        print(f"  -> Found: Ra_c = {Ra_crit:.1f}, gamma_c = {gamma_crit:.3f}")

    print(f"\nOptimization Complete! Total time: {(time.time() - start_time) / 60:.2f} minutes.")

    # ==========================================
    # 4. RECREATING FIGURES 2 & 3
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

    # Figure 2: Critical Rayleigh Number vs Ice Thickness
    ax1.plot(d0_array, Ra_c_list, '-o', markerfacecolor='white', color='#d62728', linewidth=2.5, markersize=7)
    ax1.set_ylabel(r'$Ra_c$', fontsize=16, rotation=0, labelpad=20)
    ax1.set_xlim(0, 1.1)
    
    # We set limits closely matching the paper's scale
    ax1.set_ylim(1480, 1720)
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.tick_params(axis='both', which='major', labelsize=12)

    # Figure 3: Critical Wavenumber vs Ice Thickness
    ax2.plot(d0_array, gamma_c_list, '-o', markerfacecolor='white', color='#1f77b4', linewidth=2.5, markersize=7)
    ax2.set_xlabel(r'Ice Thickness $d_0$', fontsize=15)
    ax2.set_ylabel(r'$\gamma_c$', fontsize=16, rotation=0, labelpad=20)
    ax2.set_xlim(0, 1.1)
    ax2.set_ylim(2.75, 3.15)
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.tick_params(axis='both', which='major', labelsize=12)

    plt.suptitle("Baseline Marginally Stable States (Pe = 0)\nMatched to Cyclohexane Properties", fontsize=16, fontweight='bold', y=0.96)
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.show()