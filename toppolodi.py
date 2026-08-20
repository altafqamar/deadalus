import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
from scipy.optimize import minimize_scalar
import logging

# Suppress verbose Dedalus output for cleaner execution
logging.getLogger('dedalus').setLevel(logging.ERROR)

# =====================================================================
# PART 1: EVP for Pe=0 (Figures 2 and 3)
# =====================================================================
def get_Ra(d0, k_val):
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    zbasis = d3.Chebyshev(zcoord, size=64, bounds=(0, 1))

    w = dist.Field(name='w', bases=zbasis)
    zeta = dist.Field(name='zeta', bases=zbasis)
    T = dist.Field(name='T', bases=zbasis)

    Ra = dist.Field(name='Ra') 

    tau_w1 = dist.Field(name='tau_w1')
    tau_w2 = dist.Field(name='tau_w2')
    tau_z1 = dist.Field(name='tau_z1')
    tau_z2 = dist.Field(name='tau_z2')
    tau_T1 = dist.Field(name='tau_T1')
    tau_T2 = dist.Field(name='tau_T2')

    k = k_val
    dz = lambda A: d3.Differentiate(A, zcoord)
    
    lift_basis = zbasis.derivative_basis(2)
    lift = lambda A, n: d3.Lift(A, lift_basis, n)

    if d0 == 0:
        coth = 0.0  
    else:
        coth = 1.0 / np.tanh(k * d0)

    problem = d3.EVP([w, zeta, T, tau_w1, tau_w2, tau_z1, tau_z2, tau_T1, tau_T2], 
                     eigenvalue=Ra, namespace=locals())

    problem.add_equation("dz(dz(w)) - (k**2)*w - zeta + lift(tau_w1, -1) + lift(tau_w2, -2) = 0")
    problem.add_equation("dz(dz(zeta)) - (k**2)*zeta - (k**2)*Ra*T + lift(tau_z1, -1) + lift(tau_z2, -2) = 0")
    problem.add_equation("dz(dz(T)) - (k**2)*T + w + lift(tau_T1, -1) + lift(tau_T2, -2) = 0")

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0") 
    problem.add_equation("T(z=0) = 0")

    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) = 0") 

    if d0 == 0:
        problem.add_equation("T(z=1) = 0")
    else:
        problem.add_equation("dz(T)(z=1) + k * coth * T(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    valid = (np.abs(evals.imag) < 1e-6) & (evals.real > 0)
    
    if np.any(valid):
        return np.min(evals.real[valid])
    else:
        return np.nan

# =====================================================================
# PART 2: LBVP for Shear Flow Pe=0.5 (Figures 4, 5, 6)
# =====================================================================
def solve_shear_perturbation(Ra_val, Pe_val, k_val, m_val, Pr_val=10.0):
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    zbasis = d3.Chebyshev(zcoord, size=64, bounds=(0, 1))

    # Primitive variables
    u = dist.Field(name='u', bases=zbasis)
    v = dist.Field(name='v', bases=zbasis)
    w = dist.Field(name='w', bases=zbasis)
    p = dist.Field(name='p', bases=zbasis)
    T = dist.Field(name='T', bases=zbasis)

    tau_u1, tau_u2 = dist.Field(name='tau_u1'), dist.Field(name='tau_u2')
    tau_v1, tau_v2 = dist.Field(name='tau_v1'), dist.Field(name='tau_v2')
    tau_w1, tau_w2 = dist.Field(name='tau_w1'), dist.Field(name='tau_w2')
    tau_T1, tau_T2 = dist.Field(name='tau_T1'), dist.Field(name='tau_T2')
    tau_p = dist.Field(name='tau_p')

    # Parameters
    k = k_val
    m = m_val
    gamma2 = k**2 + m**2
    Ra = Ra_val
    Pe = Pe_val
    Pr = Pr_val
    
    # Base state velocity U(z) = z (linear shear/Couette)
    U0 = dist.Field(name='U0', bases=zbasis)
    
    # FIX: Pass zbasis (the Basis object), not zcoord, to local_grid
    U0['g'] = dist.local_grid(zbasis)

    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_basis = zbasis.derivative_basis(2)
    lift = lambda A, n: d3.Lift(A, lift_basis, n)

    problem = d3.LBVP([u, v, w, p, T, tau_u1, tau_u2, tau_v1, tau_v2, tau_w1, tau_w2, tau_T1, tau_T2, tau_p], namespace=locals())

    problem.add_equation("1j*k*u + 1j*m*v + dz(w) + tau_p = 0")
    problem.add_equation("Pe*(1j*k*U0*u - w) + 1j*k*p - Pr*(dz(dz(u)) - gamma2*u) + lift(tau_u1, -1) + lift(tau_u2, -2) = 0")
    problem.add_equation("Pe*(1j*k*U0*v) + 1j*m*p - Pr*(dz(dz(v)) - gamma2*v) + lift(tau_v1, -1) + lift(tau_v2, -2) = 0")
    problem.add_equation("Pe*(1j*k*U0*w) + dz(p) - Pr*(dz(dz(w)) - gamma2*w) - (Ra*Pr/Pe)*T + lift(tau_w1, -1) + lift(tau_w2, -2) = 0")
    problem.add_equation("Pe*(1j*k*U0*T - w) - (dz(dz(T)) - gamma2*T) + lift(tau_T1, -1) + lift(tau_T2, -2) = 0")

    problem.add_equation("u(z=0) = 0")
    problem.add_equation("v(z=0) = 0")
    problem.add_equation("w(z=0) = 0")
    problem.add_equation("T(z=0) = 0")

    problem.add_equation("u(z=1) = 1") 
    problem.add_equation("v(z=1) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("T(z=1) = 1") 
    problem.add_equation("integ(p) = 0")

    solver = problem.build_solver()
    solver.solve()

    # FIX: Return the correctly extracted grid array using zbasis
    return T['g'].copy(), np.squeeze(dist.local_grid(zbasis))

# =====================================================================
# Main Execution
# =====================================================================
if __name__ == "__main__":
    # --- Part 1: EVP Optimization ---
    d0_values = np.linspace(0, 1.0, 11) 
    Ra_c_list = []
    gamma_c_list = []

    print("Calculating Critical Rayleigh Numbers (Pe=0). This will take a moment...")
    
    for d0 in d0_values:
        def objective(k_guess):
            return get_Ra(d0, k_guess)

        res = minimize_scalar(objective, bounds=(2.0, 3.5), method='bounded')
        k_crit = res.x
        Ra_crit = res.fun
        
        gamma_c_list.append(k_crit)
        Ra_c_list.append(Ra_crit)
        print(f"d0 = {d0:.1f} | Ra_c = {Ra_crit:.2f} | gamma_c = {k_crit:.3f}")

    # --- Part 2: LBVP Shear Perturbations ---
    print("\nCalculating Shear Flow Perturbations (Pe=0.5)...")
    Ra_val = 1700
    Pe_val = 0.5
    gamma = 3.021 # Using the exact value from the paper
    
    cases = [
        {'title': 'Fig 4: k = gamma, m = 0', 'k': gamma, 'm': 0.0},
        {'title': 'Fig 5: k = m = gamma/sqrt(2)', 'k': gamma/np.sqrt(2), 'm': gamma/np.sqrt(2)},
        {'title': 'Fig 6: k = 0, m = gamma', 'k': 0.0, 'm': gamma}
    ]

    results = []
    for case in cases:
        T_z, z_arr = solve_shear_perturbation(Ra_val, Pe_val, case['k'], case['m'])
        results.append((T_z, z_arr, case))

    # ==========================================
    # Plotting
    # ==========================================
    figA, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))
    ax1.plot(d0_values, Ra_c_list, 'o-', color='#d95f02', markerfacecolor='white', markeredgecolor='#377eb8', markersize=6)
    ax1.set_xlabel('$d_0$', fontsize=12)
    ax1.set_ylabel('$Ra_c$', fontsize=12, rotation=0, labelpad=20)
    ax1.set_title('Figure 2: Comparison of $Ra_c(d_0)$', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2.plot(d0_values, gamma_c_list, 'o-', color='#d95f02', markerfacecolor='white', markeredgecolor='#377eb8', markersize=6)
    ax2.set_xlabel('$d_0$', fontsize=12)
    ax2.set_ylabel(r'$\gamma_c$', fontsize=12, rotation=0, labelpad=20)
    ax2.set_title(r'Figure 3: Comparison of $\gamma_c(d_0)$', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    figA.tight_layout()

    # Contour Plots
    figB, axes = plt.subplots(3, 2, figsize=(10, 12))
    x_grid = np.linspace(0, 2.1, 100)
    y_grid = np.linspace(0, 2.1, 100)

    for i, (T_z, z_arr, case) in enumerate(results):
        k, m = case['k'], case['m']
        
        X, Zx = np.meshgrid(x_grid, z_arr)
        field_xz = np.real(T_z[:, np.newaxis] * np.exp(1j * k * X))
        
        Y, Zy = np.meshgrid(y_grid, z_arr)
        field_yz = np.real(T_z[:, np.newaxis] * np.exp(1j * m * Y))

        ax_xz = axes[i, 0]
        cntr1 = ax_xz.contour(X, Zx, field_xz, levels=30, cmap='jet', alpha=0.6)
        ax_xz.axhline(1.0, color='r', linestyle='--', linewidth=2)
        ax_xz.set_title(f"{case['title']} (x-z plane)")
        ax_xz.set_xlabel('x')
        ax_xz.set_ylabel('z', rotation=0, labelpad=15)
        
        ax_yz = axes[i, 1]
        cntr2 = ax_yz.contour(Y, Zy, field_yz, levels=30, cmap='jet', alpha=0.6)
        ax_yz.axhline(1.0, color='r', linestyle='--', linewidth=2)
        ax_yz.set_title(f"{case['title']} (y-z plane)")
        ax_yz.set_xlabel('y')

    figB.suptitle(r'Perturbed Temperature Fields ($Ra=1700, Pe=0.5, \gamma=3.021$)', fontsize=14)
    figB.tight_layout()
    
    plt.show()