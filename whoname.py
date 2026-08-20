import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging

logging.getLogger('dedalus').setLevel(logging.WARNING)

# =========================================================================
# SOLVER 1: The Coupled Multiphysics EVP (Your Code)
# =========================================================================
def run_coupled_evp(Pe, k_val, N=128):
    j = 1j
    Pr = 1.0        
    Ra = 0.0        
    Lambda = 1.0    
    S = 1e6         
    d0 = 1.0        

    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis_l = d3.ChebyshevT(zcoord, size=N, bounds=(0, 1))
    basis_s = d3.ChebyshevT(zcoord, size=N, bounds=(1, 2))
    zl_grid = dist.local_grid(basis_l)

    U = dist.Field(name='U', bases=basis_l)
    U['g'] = 4 * zl_grid * (1 - zl_grid)
    Uzz = dist.Field(name='Uzz', bases=basis_l)
    Uzz['g'] = -8 * np.ones_like(zl_grid)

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
    
    # Scale to Advective Timescale
    scaled_evals = finite_evals / Pe
    growth_rates = scaled_evals.real
    phase_speeds = -scaled_evals.imag / k_val

    mask = (growth_rates > -1.5) & (phase_speeds > 0.05) & (phase_speeds < 1.1)
    return phase_speeds[mask], growth_rates[mask]

# =========================================================================
# SOLVER 2: Standard Orr-Sommerfeld EVP
# =========================================================================
def run_standard_os(Re, k_val, N=128):
    j = 1j
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    zbasis = d3.ChebyshevT(zcoord, size=N, bounds=(0, 1))
    z = dist.local_grid(zbasis)

    U = dist.Field(name='U', bases=zbasis)
    U['g'] = 4 * z * (1 - z)
    Uzz = dist.Field(name='Uzz', bases=zbasis)
    Uzz['g'] = -8 * np.ones_like(z)

    w = dist.Field(name='w', bases=zbasis)
    wz = dist.Field(name='wz', bases=zbasis)
    wzz = dist.Field(name='wzz', bases=zbasis)
    wzzz = dist.Field(name='wzzz', bases=zbasis)
    sigma = dist.Field(name='sigma')

    tau_1 = dist.Field(name='tau_1')
    tau_2 = dist.Field(name='tau_2')
    tau_3 = dist.Field(name='tau_3')
    tau_4 = dist.Field(name='tau_4')

    dz = lambda A: d3.Differentiate(A, zcoord)
    lift = lambda A: d3.Lift(A, zbasis.derivative_basis(1), -1)

    variables = [w, wz, wzz, wzzz, tau_1, tau_2, tau_3, tau_4]
    problem = d3.EVP(variables, eigenvalue=sigma, namespace=locals())

    problem.add_equation("dz(w) - wz + lift(tau_1) = 0")
    problem.add_equation("dz(wz) - wzz + lift(tau_2) = 0")
    problem.add_equation("dz(wzz) - wzzz + lift(tau_3) = 0")
    problem.add_equation(
        "sigma*(wzz - k_val**2 * w) "
        "- (1/Re) * (dz(wzzz) - 2*k_val**2 * wzz + k_val**4 * w) "
        "+ j*k_val*U*(wzz - k_val**2 * w) - j*k_val*Uzz*w + lift(tau_4) = 0"
    )

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("wz(z=0) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("wz(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    finite_evals = evals[np.isfinite(evals)]
    
    growth_rates = finite_evals.real
    phase_speeds = -finite_evals.imag / k_val

    mask = (growth_rates > -1.5) & (phase_speeds > 0.05) & (phase_speeds < 1.1)
    return phase_speeds[mask], growth_rates[mask]

# =========================================================================
# Execution & Direct Overlay Visualization
# =========================================================================
if __name__ == "__main__":
    
    # Test Parameters (Unstable Regime)
    Test_Re = 20000.0  # Pe = Re when Pr = 1.0
    Test_k = 2.04112 
    
    print(f"Running Solvers for Re = Pe = {Test_Re}...")
    
    # Run both solvers
    c_std, g_std = run_standard_os(Test_Re, Test_k, N=128)
    c_cpld, g_cpld = run_coupled_evp(Test_Re, Test_k, N=128)
    
    # Identify the dominant TS mode for both
    max_idx_std = np.argmax(g_std)
    max_idx_cpld = np.argmax(g_cpld)
    
    print("\n--- Validation Results ---")
    print(f"Standard OS Dominant Mode : Growth Rate = {g_std[max_idx_std]:+.8e}")
    print(f"Coupled EVP Dominant Mode : Growth Rate = {g_cpld[max_idx_cpld]:+.8e}")
    print(f"Absolute Difference       : {abs(g_std[max_idx_std] - g_cpld[max_idx_cpld]):.2e}")

    # Plotting
    plt.figure(figsize=(10, 8))
    
    # Plot Standard OS (Large open circles)
    plt.scatter(c_std, g_std, marker='o', s=150, facecolors='none', edgecolors='dodgerblue', 
                linewidths=2, label='Standard Orr-Sommerfeld')
    
    # Plot Coupled EVP (Small solid dots)
    plt.scatter(c_cpld, g_cpld, marker='.', s=150, color='crimson', 
                label='Coupled Multiphysics Matrix')
    
    # Highlight the dominant unstable TS mode
    plt.scatter(c_std[max_idx_std], g_std[max_idx_std], marker='*', s=400, facecolors='none', 
                edgecolors='gold', linewidths=2.5, zorder=6, label='Unstable TS Mode')

    # Formatting
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5)
    plt.xlim(-0.05, 1.05)
    plt.ylim(-1.0, 0.05)
    
    plt.title('Direct Matrix Validation\nCoupled EVP vs. Standard Orr-Sommerfeld', fontsize=14)
    plt.xlabel('Phase Speed ($c_r$)', fontsize=12)
    plt.ylabel('Growth Rate ($\sigma_r$)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower left', framealpha=0.9, fontsize=11)
    plt.tight_layout()
    plt.show()