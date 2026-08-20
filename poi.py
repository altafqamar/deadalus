import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging

# Suppress excessive Dedalus logging during the loop
logging.getLogger('dedalus').setLevel(logging.WARNING)

def run_coupled_evp(Pe, N=128):
    """
    Solves the coupled EVP for a given Peclet number and Chebyshev resolution N.
    Returns the physical growth rates and phase speeds.
    """
    print(f"--- Running Solver for Pe = {Pe:.2f} (N={N}) ---")
    
    # -------------------------------------------------------------------------
    # 1. Physical Parameters
    # -------------------------------------------------------------------------
    Pr = 1.0        
    k = 2.04112     
    Ra = 0.0        
    Lambda = 1.0    
    S = 1e6         # Massive Stefan number to "freeze" the interface
    d0 = 1.0        
    j = 1j          

    # -------------------------------------------------------------------------
    # 2. Domains & Bases Setup
    # -------------------------------------------------------------------------
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)

    basis_l = d3.ChebyshevT(zcoord, size=N, bounds=(0, 1))
    basis_s = d3.ChebyshevT(zcoord, size=N, bounds=(1, 2))
    zl_grid = dist.local_grid(basis_l)

    # -------------------------------------------------------------------------
    # 3. Base State
    # -------------------------------------------------------------------------
    U = dist.Field(name='U', bases=basis_l)
    U['g'] = 4 * zl_grid * (1 - zl_grid)
    
    Uzz = dist.Field(name='Uzz', bases=basis_l)
    Uzz['g'] = -8 * np.ones_like(zl_grid)

    # -------------------------------------------------------------------------
    # 4. Fields Setup
    # -------------------------------------------------------------------------
    w = dist.Field(name='w', bases=basis_l)
    wz = dist.Field(name='wz', bases=basis_l)
    wzz = dist.Field(name='wzz', bases=basis_l)
    wzzz = dist.Field(name='wzzz', bases=basis_l)
    
    theta_l = dist.Field(name='theta_l', bases=basis_l)
    theta_lz = dist.Field(name='theta_lz', bases=basis_l)
    
    theta_s = dist.Field(name='theta_s', bases=basis_s)
    theta_sz = dist.Field(name='theta_sz', bases=basis_s)
    
    h = dist.Field(name='h')
    sigma = dist.Field(name='sigma')

    tau_w1 = dist.Field(name='tau_w1')
    tau_w2 = dist.Field(name='tau_w2')
    tau_w3 = dist.Field(name='tau_w3')
    tau_w4 = dist.Field(name='tau_w4')
    tau_tl1 = dist.Field(name='tau_tl1')
    tau_tl2 = dist.Field(name='tau_tl2')
    tau_ts1 = dist.Field(name='tau_ts1')
    tau_ts2 = dist.Field(name='tau_ts2')

    # -------------------------------------------------------------------------
    # 5. Problem Formulation
    # -------------------------------------------------------------------------
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_l = lambda A: d3.Lift(A, basis_l.derivative_basis(1), -1)
    lift_s = lambda A: d3.Lift(A, basis_s.derivative_basis(1), -1)

    variables = [w, wz, wzz, wzzz, theta_l, theta_lz, theta_s, theta_sz, h,
                 tau_w1, tau_w2, tau_w3, tau_w4, tau_tl1, tau_tl2, tau_ts1, tau_ts2]

    problem = d3.EVP(variables, eigenvalue=sigma, namespace=locals())

    problem.add_equation("dz(w) - wz + lift_l(tau_w1) = 0")
    problem.add_equation("dz(wz) - wzz + lift_l(tau_w2) = 0")
    problem.add_equation("dz(wzz) - wzzz + lift_l(tau_w3) = 0")
    
    problem.add_equation(
        "sigma*(wzz - k**2 * w) "
        "- Pr*(dz(wzzz) - 2*k**2 * wzz + k**4 * w) "
        "+ Pe*(j*k*U*(wzz - k**2 * w) - j*k*Uzz*w) "
        "+ (k**2 * Ra * Pr / Pe) * theta_l + lift_l(tau_w4) = 0"
    )
    
    problem.add_equation("dz(theta_l) - theta_lz + lift_l(tau_tl1) = 0")
    problem.add_equation(
        "sigma*theta_l - (dz(theta_lz) - k**2 * theta_l) "
        "+ Pe*(j*k*U*theta_l - w) + lift_l(tau_tl2) = 0"
    )

    problem.add_equation("dz(theta_s) - theta_sz + lift_s(tau_ts1) = 0")
    problem.add_equation("sigma*theta_s - (dz(theta_sz) - k**2 * theta_s) + lift_s(tau_ts2) = 0")
    problem.add_equation("sigma*h - (1 / (Lambda * S)) * (theta_sz(z=1) - theta_lz(z=1)) = 0")

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("wz(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    problem.add_equation("theta_s(z=2) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("wz(z=1) + 4*j*k*h = 0")
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=1) - h = 0")

    # -------------------------------------------------------------------------
    # 6. Solver Execution
    # -------------------------------------------------------------------------
    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    # -------------------------------------------------------------------------
    # 7. Post-Processing (Phase Speed Translation)
    # -------------------------------------------------------------------------
    evals = solver.eigenvalues
    finite_evals = evals[np.isfinite(evals)]
    
    # Convert to advective timescale
    scaled_evals = finite_evals / Pe

    # Extract Growth Rate and Phase Speed
    growth_rates = scaled_evals.real
    phase_speeds = -scaled_evals.imag / k

    # Filter spurious modes and stationary dummies (Phase speed > 0.05)
    mask = (growth_rates > -1.5) & (phase_speeds > 0.05) & (phase_speeds < 1.5)
    
    clean_growth_rates = growth_rates[mask]
    clean_phase_speeds = phase_speeds[mask]

    return clean_phase_speeds, clean_growth_rates


# =========================================================================
# Execution & Multi-Plotting
# =========================================================================
if __name__ == "__main__":
    
    pe_values = [5000.0, 11544.44, 20000.0]
    colors = ['mediumseagreen', 'dodgerblue', 'crimson']
    labels = ['Stable (Pe=5000)', 'Critical (Pe=11544)', 'Unstable (Pe=20000)']
    
    plt.figure(figsize=(11, 8))
    
    for i, Pe in enumerate(pe_values):
        phase_speeds, growth_rates = run_coupled_evp(Pe, N=128)
        
        # Identify dominant TS mode
        max_idx = np.argmax(growth_rates)
        max_growth = growth_rates[max_idx]
        max_c = phase_speeds[max_idx]
        
        # Plot full spectrum
        plt.scatter(phase_speeds, growth_rates, marker='o', color=colors[i], 
                    alpha=0.5, edgecolors='k', label=labels[i])
        
        # Highlight dominant mode
        plt.scatter(max_c, max_growth, marker='*', s=350, color=colors[i], 
                    edgecolors='black', linewidths=1.5, zorder=5)
        
        print(f"  -> Dominant Mode: Growth Rate = {max_growth:.6e}, Phase Speed = {max_c:.4f}\n")

    # Formatting the comparative graph
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Neutral Stability')
    
    # Locked view window strictly bounding the 0 to 1 physical phase speeds
    plt.xlim(-0.1, 1.1)
    plt.ylim(-1.0, 0.05)
    
    plt.title('Orr-Sommerfeld Eigenspectrum Comparison\nDependence of TS Waves on Peclet Number', fontsize=14, pad=15)
    plt.xlabel('Phase Speed ($c_r$)', fontsize=12)
    plt.ylabel('Growth Rate ($\sigma_r$)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower left', framealpha=0.9, fontsize=10)
    plt.tight_layout()
    plt.show()