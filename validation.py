import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1. SOLVER FUNCTIONS
# ==========================================
def solve_phase_change(Nz, Pe=40000.0, Pr=7.0, Ra=0.0, k=1.0, Lambda=1.0, S=0.1):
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
        "Pr*( dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w ) "
        "- 1j*k*Pe*( U_base*(dz(dz(w)) - gamma2*w) ) "
        "- gamma2 * (Ra*Pr/Pe) * theta_l "
        "+ 1j*sigma*( dz(dz(w)) - gamma2*w ) "
        "+ lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) = 0"
    )
    problem.add_equation(
        "-Pe*w + (dz(dz(theta_l)) - gamma2*theta_l) - 1j*k*Pe*U_base*theta_l "
        "+ 1j*sigma*theta_l + lift(tau_tl1,-1) + lift(tau_tl2,-2) = 0"
    )
    problem.add_equation(
        "(1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s + 1j*sigma*theta_s "
        "+ lift(tau_ts1,-1) + lift(tau_ts2,-2) = 0"
    )
    problem.add_equation(
        "-(1/(Lambda*S))*dz(theta_l)(z=1) + (1/(Lambda*S))*(1/d0)*dz(theta_s)(z=0) + 1j*sigma*h = 0"
    )

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) + 1j*k*h = 0") 
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=0) - h = 0")
    problem.add_equation("theta_s(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    evals = solver.eigenvalues
    evals = evals[np.isfinite(evals)]
    return evals / (k * Pe)


def solve_basic_couette(Nz, Re=5714.28, k=1.0):
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis = d3.Chebyshev(zcoord, size=Nz, bounds=(0, 1))
    z = dist.local_grid(basis)
    
    U = dist.Field(name='U', bases=basis)
    U['g'] = 1 - z
    Uzz = dist.Field(name='Uzz', bases=basis)
    Uzz['g'] = 0.0  
    
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_basis = basis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, lift_basis, n)

    w = dist.Field(name='w', bases=basis)
    h = dist.Field(name='h')
    sigma = dist.Field(name='sigma')

    tau_1, tau_2, tau_3, tau_4 = (dist.Field(name=f'tau_{i}') for i in range(1, 5))
    problem = d3.EVP([w, h, tau_1, tau_2, tau_3, tau_4], eigenvalue=sigma, namespace=locals())

    problem.add_equation(
        "(1/Re) * ( dz(dz(dz(dz(w)))) - 2*k**2*dz(dz(w)) + (k**2)**2 * w ) "
        "- 1j*k*U*( dz(dz(w)) - k**2*w ) "
        "+ 1j*k*Uzz*w "
        "+ 1j*sigma*( dz(dz(w)) - k**2*w ) "
        "+ lift(tau_1,-1) + lift(tau_2,-2) + lift(tau_3,-3) + lift(tau_4,-4) = 0"
    )

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) + 1j*k*h = 0") 
    problem.add_equation("1j*sigma*h - w(z=1) = 0") 

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    evals = evals[np.isfinite(evals)]
    return evals / k  

# ==========================================
# 2. RUN FILTERING FOR BOTH MODELS
# ==========================================
def filter_modes(c1, c2, tol=1e-5):
    c_clean = []
    for val in c1:
        if np.min(np.abs(c2 - val)) < tol:
            c_clean.append(val)
    return np.array(c_clean)

print("Solving and filtering Phase-Change Matrix...")
c1_pc = solve_phase_change(256)
c2_pc = solve_phase_change(300)
c_clean_pc = filter_modes(c1_pc, c2_pc)

print("Solving and filtering Pure Couette Matrix...")
c1_couette = solve_basic_couette(256)
c2_couette = solve_basic_couette(300)
c_clean_couette = filter_modes(c1_couette, c2_couette)

# UNMASKING THE THERMAL NODES
# We allow np.real(c) to go down to -0.5 to capture the c_r = 0 modes perfectly.
# We also extend the imaginary cutoff to -20.0 to see how deep they plunge.
mask_pc = (np.real(c_clean_pc) > -0.5) & (np.real(c_clean_pc) < 1.5) & (np.imag(c_clean_pc) > -20.0)
c_plot_pc = c_clean_pc[mask_pc]

mask_couette = (np.real(c_clean_couette) > -0.5) & (np.real(c_clean_couette) < 1.5) & (np.imag(c_clean_couette) > -20.0)
c_plot_couette = c_clean_couette[mask_couette]

# ==========================================
# 3. DIRECT OVERLAY PLOTTING
# ==========================================
plt.figure(figsize=(10, 9))

# Plot the classical pure fluid modes
plt.plot(np.real(c_plot_couette), np.imag(c_plot_couette), 'o', 
         markeredgecolor='red', markerfacecolor='none', markersize=8, markeredgewidth=1.5,
         label='Pure Couette Theory (Baseline)')

# Plot the full phase-change modes (including thermal)
plt.plot(np.real(c_plot_pc), np.imag(c_plot_pc), 'o', 
         color='black', markersize=4, 
         label='Full Phase-Change Matrix (Hydro + Thermal)')

plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, zorder=1)
plt.axhspan(0, 0.5, color='lightgray', alpha=0.3, zorder=0)

# Mark the specific physical wave speeds
plt.axvline(0.5, color='blue', linestyle=':', alpha=0.5, label='Mean Flow Speed ($c_r = 0.5$)')
plt.axvline(0.0, color='orange', linestyle=':', alpha=0.5, label='Stationary Ice Modes ($c_r = 0.0$)')

# Expanded limits to reveal the deep thermal modes
plt.xlim(-0.2, 1.2)
plt.ylim(-20.0, 0.5)
plt.xlabel('Phase Speed ($c_r$)', fontsize=14)
plt.ylabel('Growth Rate ($c_i$)', fontsize=14)
plt.title('Validation Overlay Unmasked: Hydrodynamic vs. Thermal Modes\n$U(z) = 1-z, Pe=40000, Re=5714, k=1.0$', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='lower left', fontsize=11)
plt.tight_layout()

plt.show()