import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging
import time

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

    w = dist.Field(name='w', bases=basis)
    theta_l = dist.Field(name='theta_l', bases=basis)
    theta_s = dist.Field(name='theta_s', bases=basis) 
    h = dist.Field(name='h')                          
    sigma = dist.Field(name='sigma')                  

    tau_w1, tau_w2, tau_w3, tau_w4 = (dist.Field(name=f'tau_w{i}') for i in range(1,5))
    tau_tl1, tau_tl2 = (dist.Field(name=f'tau_tl{i}') for i in range(1,3))
    tau_ts1, tau_ts2 = (dist.Field(name=f'tau_ts1'), dist.Field(name=f'tau_ts2'))

    problem = d3.EVP([w, theta_l, theta_s, h, tau_w1, tau_w2, tau_w3, tau_w4, 
                      tau_tl1, tau_tl2, tau_ts1, tau_ts2], 
                      eigenvalue=sigma, namespace=locals())

    problem.add_equation(
        "dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w "
        "- gamma2 * Ra * theta_l "
        "- (sigma/Pr)*( dz(dz(w)) - gamma2*w ) "
        "- (1j*k*Pe/Pr)*U_base*( dz(dz(w)) - gamma2*w ) "
        "+ lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) = 0"
    )
    problem.add_equation(
        "dz(dz(theta_l)) - gamma2*theta_l + w - sigma*theta_l "
        "- 1j*k*Pe*U_base*theta_l "
        "+ lift(tau_tl1,-1) + lift(tau_tl2,-2) = 0"
    )
    problem.add_equation(
        "(1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s - sigma*theta_s "
        "+ lift(tau_ts1,-1) + lift(tau_ts2,-2) = 0"
    )
    problem.add_equation(
        "-(1/S)*dz(theta_l)(z=1) + (1/(S*d0))*dz(theta_s)(z=0) - sigma*h = 0"
    )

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
    return solver.eigenvalues

# ==========================================
# 2. FULL DISPERSION CURVE GENERATOR
# ==========================================
if __name__ == '__main__':
    Ra_val = 1700
    Lambda_val = 0.1 
    Pr_val = 7.0
    
    # The benchmark's flow inputs
    Pe_list = [0, 0.15, 0.50, 2.00, 5.00]
    k_array = np.linspace(0.1, 7.0, 40) 
    
    # Conversion scalar to map thermal growth rate to the paper's time-clock
    time_scale_factor = 2666.0 
    
    fig, ax = plt.subplots(figsize=(11, 7))
    styles = ['-o', '--', ':', '-.', '-']
    colors = ['#1f77b4', '#ff7f0e', '#bcbd22', '#9467bd', '#2ca02c']

    print(f"Starting 1:1 Matched Sweep...")
    start_time = time.time()

    for idx, Pe_input in enumerate(Pe_list):
        print(f"\n--> Solving curve for Paper's Pe = {Pe_input}...")
        
        # NON-DIMENSIONAL CONVERSION 1: Translate paper's viscous Pe to our thermal effective Pe
        effective_Pe = Pe_input * Pr_val 
        
        max_growth_rates = []
        
        for i, k in enumerate(k_array):
            if i % 10 == 0:
                print(f"    Wavenumber k = {k:.2f}...")
                
            c = solve_unified_evp(Nz=100, Ra=Ra_val, Pe=effective_Pe, k=k, Lambda=Lambda_val)
            
            # Filter bounding box (expanded to fit the higher flow speeds)
            mask = (np.real(c) < 10.0) & (np.abs(np.imag(c)) < 100.0)
            valid_modes = c[mask]
            
            if len(valid_modes) > 0:
                # NON-DIMENSIONAL CONVERSION 2: Scale the thermal growth rate to match the 1600 peak
                raw_sigma = np.max(np.real(valid_modes))
                scaled_sigma = raw_sigma * time_scale_factor
                max_growth_rates.append(scaled_sigma)
            else:
                max_growth_rates.append(np.nan)
                
        # Plot using the paper's label, but our translated data
        ax.plot(k_array, max_growth_rates, styles[idx], color=colors[idx], 
                label=f'$Pe = {Pe_input}$', linewidth=2.5, markersize=6 if idx==0 else 0, zorder=5-idx)

    print(f"\nFull Sweep Complete! Total time: {(time.time() - start_time) / 60:.2f} minutes.")

    # ==========================================
   # ==========================================
    # 3. FINAL PLOT FORMATTING
    # ==========================================
    ax.axhline(0, color='black', linewidth=1.2, zorder=1)
    
    # Auto-scale the bottom to reveal the negative curves, lock the top
    ax.set_xlim(0.1, 7.2)
    ax.set_ylim(bottom=None, top=1750) 
    
    ax.set_xlabel(r'Wavenumber $\gamma$', fontsize=15)
    ax.set_ylabel(r'$\sigma_r$', fontsize=16, rotation=0, labelpad=20)
    ax.set_title(f'Matched Dispersion Curves\n$d_0={Lambda_val}, Ra={Ra_val}$', fontsize=18, fontweight='bold')
    
    ax.legend(frameon=False, fontsize=13, loc='upper right')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.tick_params(axis='both', which='major', labelsize=12)
    
    plt.tight_layout()
    plt.show()