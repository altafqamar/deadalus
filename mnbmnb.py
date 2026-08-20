import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging
import time

# Suppress logging to keep the terminal progress tracker clean
logging.getLogger('dedalus').setLevel(logging.WARNING)

def get_coupled_max_growth(Pe, k_val, Ra, S, Lambda, d0, N=64):
    """
    Solves the fully coupled multiphysics EVP for a specific Pe and k.
    Returns the maximum physical growth rate scaled to the advective timescale.
    """
    j = 1j
    Pr = 1.0        

    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    
    # Dual domains for Liquid and Solid
    basis_l = d3.ChebyshevT(zcoord, size=N, bounds=(0, 1))
    basis_s = d3.ChebyshevT(zcoord, size=N, bounds=(1, 1 + d0))
    zl_grid = dist.local_grid(basis_l)

    # Base State (Liquid)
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

    # Operators
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_l = lambda A: d3.Lift(A, basis_l.derivative_basis(1), -1)
    lift_s = lambda A: d3.Lift(A, basis_s.derivative_basis(1), -1)

    variables = [w, wz, wzz, wzzz, theta_l, theta_lz, theta_s, theta_sz, h,
                 tau_w1, tau_w2, tau_w3, tau_w4, tau_tl1, tau_tl2, tau_ts1, tau_ts2]
                 
    problem = d3.EVP(variables, eigenvalue=sigma, namespace=locals())

    # --- Equations ---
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

    # --- Boundary Conditions ---
    top_z = 1 + d0

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("wz(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    
    problem.add_equation(f"theta_s(z={top_z}) = 0")
    
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("wz(z=1) + 4*j*k_val*h = 0")
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=1) - h = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    # Extract and scale back to advective timescale
    evals = solver.eigenvalues
    finite_evals = evals[np.isfinite(evals)]
    scaled_evals = finite_evals / Pe
    
    growth_rates = scaled_evals.real
    phase_speeds = -scaled_evals.imag / k_val

    # Filter to catch moving modes and exclude extreme numerical artifacts
    mask = (growth_rates > -1.5) & (phase_speeds > -0.5) & (phase_speeds < 1.5)
    
    clean_growth = growth_rates[mask]
    
    if len(clean_growth) > 0:
        return np.max(clean_growth)
    else:
        return -1.0


# =========================================================================
# Execution: 80x80 Grid Sweeping & Contour Plotting
# =========================================================================
if __name__ == "__main__":
    
    # ---------------------------------------------------------
    # USER CONFIGURATION
    # ---------------------------------------------------------
    USER_Ra = 0.0       # Rayleigh number
    USER_S = 1e6        # Stefan number (Frozen limit)
    USER_Lambda = 1.0   
    USER_d0 = 1.0       
    # ---------------------------------------------------------
    
    print(f"--- Generating 80x80 Coupled Neutral Stability Curve ---")
    
    # High-Resolution Grid (80x80 = 6400 solves)
    num_Pe = 80
    num_k = 80
    
    # Define the viewport for the sweep
    Pe_array = np.linspace(2000, 25000, num_Pe)
    k_array = np.linspace(0.5, 3.5, num_k)
    
    Pe_grid, k_grid = np.meshgrid(Pe_array, k_array)
    growth_grid = np.zeros_like(Pe_grid)
    
    total_solves = num_Pe * num_k
    start_time = time.time()
    
    # Sweep the Parameter Space
    solve_count = 0
    for i in range(num_k):
        for j in range(num_Pe):
            growth_grid[i, j] = get_coupled_max_growth(
                Pe=Pe_grid[i, j], 
                k_val=k_grid[i, j], 
                Ra=USER_Ra, 
                S=USER_S, 
                Lambda=USER_Lambda, 
                d0=USER_d0, 
                N=64
            )
            
            solve_count += 1
            if solve_count % 50 == 0:
                elapsed = time.time() - start_time
                print(f"Progress: {solve_count}/{total_solves} solves completed ({elapsed:.1f} sec)")

    print("Sweep complete. Generating high-resolution plot...")

    # 3. Visualization
    plt.figure(figsize=(11, 8))
    
    # Fill the unstable regime
    plt.contourf(Pe_grid, k_grid, growth_grid, levels=[0.0, 100], 
                 colors=['crimson'], alpha=0.15)
    
    # Draw the Neutral Curve (High resolution will make this perfectly smooth)
    cs = plt.contour(Pe_grid, k_grid, growth_grid, levels=[0.0], 
                     colors='crimson', linewidths=2.5)
    
    # Add text labels
    plt.text(np.max(Pe_array)*0.8, np.mean(k_array), "UNSTABLE\n($\sigma_r > 0$)", 
             color='darkred', fontsize=14, fontweight='bold', ha='center', va='center')
    plt.text(np.min(Pe_array)*1.2, np.mean(k_array), "STABLE\n($\sigma_r < 0$)", 
             color='steelblue', fontsize=14, fontweight='bold', ha='center', va='center')

    # Formatting
    plt.title(f'High-Resolution Coupled Marginal Stability Curve (80x80)\nRa={USER_Ra}, S={USER_S}, Pr=1.0', 
              fontsize=15, pad=15)
    plt.xlabel('Peclet Number ($Pe$)', fontsize=13)
    plt.ylabel('Wavenumber ($k$)', fontsize=13)
    
    plt.xlim(np.min(Pe_array), np.max(Pe_array))
    plt.ylim(np.min(k_array), np.max(k_array))
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    
    plt.show()