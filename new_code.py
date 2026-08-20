import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging

# Suppress Dedalus terminal spam
logging.getLogger('dedalus').setLevel(logging.WARNING)

def get_max_growth_rate_explicit(Pe_val, k_val, N=128):
    """
    Solves the manually transformed equation on the [-1, 1] domain.
    """
    j = 1j
    Pr, Ra, S, Lambda, d0 = 1.0, 0.0, 1e6, 1.0, 2.0 

    # 1. Classical Domain [-1, 1]
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis_l = d3.ChebyshevT(zcoord, size=N, bounds=(-1, 1))
    basis_s = d3.ChebyshevT(zcoord, size=N, bounds=(1, 1 + d0))
    zl_grid = dist.local_grid(basis_l)

    # 2. Base State for [-1, 1]
    U = dist.Field(name='U', bases=basis_l)
    U['g'] = 1.0 - zl_grid**2
    Uzz = dist.Field(name='Uzz', bases=basis_l)
    Uzz['g'] = -8.0 * np.ones_like(zl_grid) 
    # We DO NOT define Uzz here, because we are hardcoding the -8 
    # directly into the equation string below, just like your image!

    # 3. Fields
    w, wz, wzz, wzzz = [dist.Field(name=n, bases=basis_l) for n in ['w', 'wz', 'wzz', 'wzzz']]
    theta_l, theta_lz = [dist.Field(name=n, bases=basis_l) for n in ['theta_l', 'theta_lz']]
    theta_s, theta_sz = [dist.Field(name=n, bases=basis_s) for n in ['theta_s', 'theta_sz']]
    h, sigma = dist.Field(name='h'), dist.Field(name='sigma')

    tau_w1, tau_w2, tau_w3, tau_w4 = [dist.Field(name=n) for n in ['tau_w1', 'tau_w2', 'tau_w3', 'tau_w4']]
    tau_tl1, tau_tl2 = [dist.Field(name=n) for n in ['tau_tl1', 'tau_tl2']]
    tau_ts1, tau_ts2 = [dist.Field(name=n) for n in ['tau_ts1', 'tau_ts2']]

    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_l = lambda A: d3.Lift(A, basis_l.derivative_basis(1), -1)
    lift_s = lambda A: d3.Lift(A, basis_s.derivative_basis(1), -1)

    variables = [w, wz, wzz, wzzz, theta_l, theta_lz, theta_s, theta_sz, h,
                 tau_w1, tau_w2, tau_w3, tau_w4, tau_tl1, tau_tl2, tau_ts1, tau_ts2]
                 
    problem = d3.EVP(variables, eigenvalue=sigma, namespace=locals())

    problem.add_equation("dz(w) - wz + lift_l(tau_w1) = 0")
    problem.add_equation("dz(wz) - wzz + lift_l(tau_w2) = 0")
    problem.add_equation("dz(wzz) - wzzz + lift_l(tau_w3) = 0")
    
    # -------------------------------------------------------------------
    # 4. YOUR EXPLICITLY TRANSFORMED EQUATION (Matches Image Exactly)
    # Note the explicit 16, 4, and -8 inside the string!
    # -------------------------------------------------------------------
    problem.add_equation(
        "sigma*(4*wzz - k_val**2 * w) "
        "- Pr*(16*dz(wzzz) - 2*k_val**2 * (4*wzz) + k_val**4 * w) "
        "+ Pe_val*(j*k_val*U*(4*wzz - k_val**2 * w) - j*k_val*Uzz*w) "
        "+ (k_val**2 * Ra * Pr / Pe_val) * theta_l + lift_l(tau_w4) = 0"
    )
    
    # Thermal equations (also explicitly transformed with factor of 4)
    problem.add_equation("dz(theta_l) - theta_lz + lift_l(tau_tl1) = 0")
    problem.add_equation(
        "sigma*theta_l - (4*dz(theta_lz) - k_val**2 * theta_l) "
        "+ Pe_val*(j*k_val*U*theta_l - w) + lift_l(tau_tl2) = 0"
    )

    problem.add_equation("dz(theta_s) - theta_sz + lift_s(tau_ts1) = 0")
    problem.add_equation("sigma*theta_s - (4*dz(theta_sz) - k_val**2 * theta_s) + lift_s(tau_ts2) = 0")
    
    # Stefan Condition (transformed: dz_old = 2*dz_new)
    problem.add_equation("sigma*h - (1 / (Lambda * S)) * (2*theta_sz(z=1) - 2*theta_lz(z=1)) = 0")

    # 5. Boundary Conditions (Shifted to classical geometry)
    problem.add_equation("w(z=-1) = 0")
    problem.add_equation("wz(z=-1) = 0")
    problem.add_equation("theta_l(z=-1) = 0")
    problem.add_equation(f"theta_s(z={1+d0}) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("wz(z=1) + 2*j*k_val*h = 0")
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=1) - h = 0")

    # Solve
    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    finite_evals = evals[np.isfinite(evals)]
    
    # Mathematical Correction: 
    # Because we multiplied sigma by 4 in our derived equation (4*sigma*wzz),
    # the solver outputs an eigenvalue that is 4x too large. We divide by 4, 
    # and then scale back to the advective timescale.
    scaled_evals = (finite_evals / 4) / (Pe_val / 2)
    
    growth_rates = scaled_evals.real
    phase_speeds = -scaled_evals.imag / (k_val / 2)

    mask = (growth_rates > -1.5) & (phase_speeds > 0.05) & (phase_speeds < 1.1)
    
    return np.max(growth_rates[mask])

# =====================================================================
# Execution: Sweeping the Hardcoded Matrix
# =====================================================================
if __name__ == "__main__":
    
    # We MUST use the old full-width wavenumber because the equation expects it
    target_k = 1.0256
    
    # Sweeping across the inflated Peclet domain
    pe_sweep = list(np.linspace(4000, 7000, 100))
    
    pe_sweep.sort()           
    
    growth_results = []
    
    print("===============================================================")
    print("   SWEEPING EXPLICITLY SCALED EQUATION ON [-1, 1] DOMAIN       ")
    print("===============================================================")
    print(f"{'Input Peclet':<15} | {'Max Growth Rate':<25} | {'Status'}")
    print("-" * 65)
    
    for Pe in pe_sweep:
        max_gr = get_max_growth_rate_explicit(Pe_val=Pe, k_val=target_k)
        growth_results.append(max_gr)
        
        if max_gr > 1e-4:
            status = "UNSTABLE"
        elif max_gr < -1e-4:
            status = "STABLE"
        else:
            status = "<-- CRITICAL NEUTRAL POINT"
            
        print(f"{Pe:<15.2f} | {max_gr:<25.8e} | {status}")

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(pe_sweep, growth_results, 'r-', linewidth=2, label='TS Wave Growth Rate')
    plt.plot(pe_sweep, growth_results, 'ko', markersize=4)
    
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5)
    plt.axvline(11544.44, color='blue', linestyle=':', linewidth=1.5, label='Theoretical Critical Pe (11544.44)')
    plt.scatter([11544.44], [0], color='gold', marker='*', s=300, edgecolors='black', zorder=5)

    plt.title(f'Explicit Chain-Rule Validation\nDomain: [-1, 1] | Wavenumber: k_old = {target_k}', fontsize=14, pad=15)
    plt.xlabel('Input Peclet Number ($Pe_{old}$)', fontsize=12)
    plt.ylabel('Adjusted Growth Rate ($\sigma_{new}$)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()