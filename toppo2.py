import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1. SOLVER FUNCTION (Can be run at any Nz)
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

    m = 0.0
    gamma2 = k**2 + m**2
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
    
    # Scale strictly to phase speed c
    return evals / (k * Pe)

# ==========================================
# 2. THE TWO-GRID FILTER EXECUTION
# ==========================================
print("Solving Grid 1 (Nz=256)...")
c1 = solve_phase_change(Nz=256)

print("Solving Grid 2 (Nz=300)...")
c2 = solve_phase_change(Nz=300)

print("Filtering spurious modes...")
tol = 1e-5  # Maximum allowed drift
c_clean = []

for val in c1:
    dist = np.min(np.abs(c2 - val))
    if dist < tol:
        c_clean.append(val)

c_clean = np.array(c_clean)
print(f"Kept {len(c_clean)} true physical eigenvalues out of {len(c1)}.")

# Hiding the stationary ice modes for graphing clarity
mask = (np.real(c_clean) > 0.05) & (np.real(c_clean) < 1.5) & (np.imag(c_clean) > -10.0)
c_plot = c_clean[mask]

# ==========================================
# 3. PLOTTING
# ==========================================
plt.figure(figsize=(8, 8))
plt.plot(np.real(c_plot), np.imag(c_plot), 'o', color='0.2', markersize=5, markeredgecolor='none')
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5, zorder=1)
plt.axhspan(0, 0.5, color='lightgray', alpha=0.3, zorder=0)
plt.axvline(0.5, color='red', linestyle=':', alpha=0.5, label='Mean Flow Speed ($c_r = 0.5$)')

plt.xlim(-0.2, 1.2)
plt.ylim(-5.0, 0.2)
plt.xlabel('Phase Speed ($c_r$)', fontsize=14)
plt.ylabel('Growth Rate ($c_i$)', fontsize=14)
plt.title('Phase-Change Spectrum (Dual-Grid Filtered)\n$Pe=40000, Pr=7, Ra=0, k=1.0$', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()