import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging

# Suppress excessive logging during the loop
logging.getLogger('dedalus').setLevel(logging.WARNING)

def run_frozen_ts_sweep(Pe, k_val, N=128):
    """
    Solves the coupled EVP with a frozen interface (S = 1e6) and no buoyancy (Ra = 0).
    Isolates pure TS waves to check instability thresholds across different Pe.
    """
    print(f"--- Solving Frozen Coupled Matrix for Pe = {Pe:.0f} ---")
    
    j = 1j
    Pr = 1.0        
    Ra = 0.0        # Buoyancy disabled
    Lambda = 1.0    
    S = 1e6         # Massive Stefan number to freeze the boundary
    d0 = 1.0        

    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis_l = d3.ChebyshevT(zcoord, size=N, bounds=(0, 1))
    basis_s = d3.ChebyshevT(zcoord, size=N, bounds=(1, 2))
    zl_grid = dist.local_grid(basis_l)

    # Base State
    U = dist.Field(name='U', bases=basis_l)
    U['g'] = 4 * zl_grid * (1 - zl_grid)
    Uzz = dist.Field(name='Uzz', bases=basis_l)
    Uzz['g'] = -8 * np.ones_like(zl_grid)

    # Fields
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

    # Tau polynomials
    tau_w1 = dist.Field(name='tau_w1')
    tau_w2 = dist.Field(name='tau_w2')
    tau_w3 = dist.Field(name='tau_w3')
    tau_w4 = dist.Field(name='tau_w4')
    tau_tl1 = dist.Field(name='tau_tl1')
    tau_tl2 = dist.Field(name='tau_tl2')
    tau_ts1 = dist.Field(name='tau_ts1')
    tau_ts2 = dist.Field(name='tau_ts2')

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
        "sigma*(wzz - k_val**2 * w) "
        "- Pr*(dz(wzzz) - 2*k_val**2 * wzz + k_val**4 * w) "
        "+ Pe*(j*k_val*U*(wzz - k_val**2 * w) - j*k_val*Uzz*w) "
        "+ (k_val**2 * Ra * Pr / Pe) * theta_l + lift_l(tau_w4) = 0"
    )
    
    problem.add_equation("dz(theta_l) - theta_lz + lift_l(tau_tl1) = 0")
    problem.add_equation(
        "sigma*theta_l - (dz(theta_lz) - k_val**2 * theta_l) "
        "+ Pe*(j*k_val*U*theta_l - w) + lift_l(tau_tl2) = 0"
    )

    problem.add_equation("dz(theta_s) - theta_sz + lift_s(tau_ts1) = 0")
    problem.add_equation("sigma*theta_s - (dz(theta_sz) - k_val**2 * theta_s) + lift_s(tau_ts2) = 0")
    
    problem.add_equation("sigma*h - (1 / (Lambda * S)) * (theta_sz(z=1) - theta_lz(z=1)) = 0")

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("wz(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    problem.add_equation("theta_s(z=2) = 0")
    
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("wz(z=1) + 4*j*k_val*h = 0")
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=1) - h = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    finite_evals = evals[np.isfinite(evals)]
    
    # Scale to advective timescale
    scaled_evals = finite_evals / Pe
    
    growth_rates = scaled_evals.real
    phase_speeds = -scaled_evals.imag / k_val

    # Filter numerical artifacts and the stationary dummy mode
    mask = (growth_rates > -1.5) & (phase_speeds > 0.05) & (phase_speeds < 1.1)
    
    return phase_speeds[mask], growth_rates[mask]

# =========================================================================
# Execution
# =========================================================================
if __name__ == "__main__":
    
    Test_k = 2.04112 
    
    # Loop from Pe = 2000 to 14000
    pe_values = np.arange(2000, 14001, 2000)
    
    for Pe in pe_values:
        phase_speeds, growth_rates = run_frozen_ts_sweep(Pe, Test_k, N=128)
        
        # Identify dominant TS mode
        max_idx = np.argmax(growth_rates)
        max_growth = growth_rates[max_idx]
        max_c = phase_speeds[max_idx]
        
        plt.figure(figsize=(9, 7))
        
        # Color shift: Blue for stable, Red for unstable
        mode_color = 'dodgerblue' if max_growth < 0 else 'crimson'
        
        plt.scatter(phase_speeds, growth_rates, marker='o', s=80, color=mode_color, 
                    alpha=0.6, edgecolors='k', label=f'Modes (Pe={Pe:.0f})')
        
        plt.scatter(max_c, max_growth, marker='*', s=400, color='gold', 
                    edgecolors='black', linewidths=1.5, zorder=5,
                    label=f'Dominant Mode: Gr={max_growth:+.2e}')

        plt.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Neutral Stability')
        plt.xlim(-0.05, 1.05)
        plt.ylim(-1.0, 0.05)
        
        # Dynamic title based on stability
        status = "STABLE" if max_growth < 0 else "UNSTABLE"
        
        plt.title(f'Frozen Interface Eigenspectrum [{status}]\nPe={Pe:.0f}, k={Test_k}', 
                  fontsize=14, pad=15)
        plt.xlabel('Phase Speed ($c_r$)', fontsize=12)
        plt.ylabel('Growth Rate ($\sigma_r$)', fontsize=12)
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.legend(loc='lower left', framealpha=0.9, fontsize=11)
        plt.tight_layout()
        
        plt.show()