import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging

# Suppress excessive terminal output during the loop
logging.getLogger('dedalus').setLevel(logging.WARNING)

def run_classical_ts_sweep(Pe, k_val, Ra, S, Pr, Lambda, d0, N=128):
    """
    Solves the coupled multiphysics EVP mapped to the classical domain z in [-1, 1].
    All physics parameters are passed as arguments to prevent hard-coding.
    """
    print(f"--- Solving Domain [-1, 1] for Pe = {Pe:.2f} ---")
    j = 1j

    # 1. Domains
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    
    # Fluid mapped to [-1, 1]. Solid stacks on top [1, 1 + d0].
    basis_l = d3.ChebyshevT(zcoord, size=N, bounds=(-1, 1))
    basis_s = d3.ChebyshevT(zcoord, size=N, bounds=(1, 1 + d0))
    zl_grid = dist.local_grid(basis_l)

    # 2. Base State (Centered Parabola for [-1, 1])
    U = dist.Field(name='U', bases=basis_l)
    U['g'] = 1.0 - zl_grid**2
    
    Uzz = dist.Field(name='Uzz', bases=basis_l)
    Uzz['g'] = -2.0 * np.ones_like(zl_grid) 

    # 3. Fields & Polynomials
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

    # Operators
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_l = lambda A: d3.Lift(A, basis_l.derivative_basis(1), -1)
    lift_s = lambda A: d3.Lift(A, basis_s.derivative_basis(1), -1)

    variables = [w, wz, wzz, wzzz, theta_l, theta_lz, theta_s, theta_sz, h,
                 tau_w1, tau_w2, tau_w3, tau_w4, tau_tl1, tau_tl2, tau_ts1, tau_ts2]
                 
    problem = d3.EVP(variables, eigenvalue=sigma, namespace=locals())

    # 4. Governing Equations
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

    # 5. Boundary Conditions (Shifted to classical geometry)
    top_z = 1 + d0
    
    # Bottom Wall (z = -1)
    problem.add_equation("w(z=-1) = 0")
    problem.add_equation("wz(z=-1) = 0")
    problem.add_equation("theta_l(z=-1) = 0")
    
    # Top of the Ice
    problem.add_equation(f"theta_s(z={top_z}) = 0")
    
    # Interface (z = 1)
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("wz(z=1) + 2*j*k_val*h = 0")  # The coefficient is exactly 2 for U = 1-z^2
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=1) - h = 0")

    # 6. Solve
    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    finite_evals = evals[np.isfinite(evals)]
    
    # Scale back to advective timescale
    scaled_evals = finite_evals / Pe
    
    growth_rates = scaled_evals.real
    phase_speeds = -scaled_evals.imag / k_val

    # Filter numerical artifacts
    mask = (growth_rates > -1.5) & (phase_speeds > 0.05) & (phase_speeds < 1.1)
    
    return phase_speeds[mask], growth_rates[mask]

# =========================================================================
# Execution: Parameter Configuration & Plotting Loop
# =========================================================================
if __name__ == "__main__":
    
    # --- GLOBAL PHYSICS CONFIGURATION ---
    # Because we are using [-1, 1], we use exact textbook numbers.
    Test_k = 1.02056     # Classical critical wavenumber
    Test_Ra = 0.0        # No buoyancy (pure TS wave validation)
    Test_S = 1e6         # Frozen interface to simulate rigid walls
    Test_Pr = 1.0        
    Test_Lambda = 1.0    
    Test_d0 = 2.0        # Double thickness to match the half-width ruler
    
    # The exact Pe range you requested, explicitly including the critical value
    pe_values = [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 5772.22, 6000.0]
    
    for Pe in pe_values:
        # Pass all configuration variables directly to the solver
        phase_speeds, growth_rates = run_classical_ts_sweep(
            Pe=Pe, 
            k_val=Test_k, 
            Ra=Test_Ra, 
            S=Test_S, 
            Pr=Test_Pr, 
            Lambda=Test_Lambda, 
            d0=Test_d0, 
            N=128
        )
        
        # Identify the dominant TS mode
        max_idx = np.argmax(growth_rates)
        max_growth = growth_rates[max_idx]
        max_c = phase_speeds[max_idx]
        
        # Dynamic color coding based on physical stability
        if max_growth < -1e-5:
            mode_color, status = 'mediumseagreen', 'STABLE'
        elif max_growth > 1e-5:
            mode_color, status = 'crimson', 'UNSTABLE'
        else:
            mode_color, status = 'gold', 'CRITICAL'
            
        # Plotting Setup
        plt.figure(figsize=(9, 7))
        
        # Plot full physical spectrum
        plt.scatter(phase_speeds, growth_rates, marker='o', s=80, color='dodgerblue', 
                    alpha=0.6, edgecolors='k', label='Coupled Modes')
        
        # Highlight dominant mode
        plt.scatter(max_c, max_growth, marker='*', s=400, color=mode_color, 
                    edgecolors='black', linewidths=1.5, zorder=5,
                    label=f'Dominant Mode: Gr={max_growth:+.2e}')

        # Formatting
        plt.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Neutral Stability')
        plt.xlim(-0.05, 1.05)
        plt.ylim(-1.0, 0.05)
        
        plt.title(f'TS Wave Eigenspectrum [{status}]\nClassical Domain [-1, 1] | Pe={Pe:.2f}, k={Test_k}', 
                  fontsize=14, pad=15)
        plt.xlabel('Phase Speed ($c_r$)', fontsize=12)
        plt.ylabel('Growth Rate ($\sigma_r$)', fontsize=12)
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.legend(loc='lower left', framealpha=0.9, fontsize=11)
        plt.tight_layout()
        
        # Display this specific plot before looping to the next Pe
        plt.show()