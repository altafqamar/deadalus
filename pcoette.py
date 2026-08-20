import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1. SOLVER FUNCTION (Can be run at any Nz)
# ==========================================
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
    problem.add_equation("1j*sigma*h - w(z=1) = 0") # Syntax corrected!

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    evals = solver.eigenvalues
    evals = evals[np.isfinite(evals)]
    
    return evals / k  

# ==========================================
# 2. THE TWO-GRID FILTER EXECUTION
# ==========================================
print("Solving Validation Grid 1 (Nz=256)...")
c1 = solve_basic_couette(Nz=256)

print("Solving Validation Grid 2 (Nz=300)...")
c2 = solve_basic_couette(Nz=300)

print("Filtering spurious modes...")
tol = 1e-5  
c_clean = []

for val in c1:
    dist = np.min(np.abs(c2 - val))
    if dist < tol:
        c_clean.append(val)

c_clean = np.array(c_clean)
print(f"Kept {len(c_clean)} true physical eigenvalues out of {len(c1)}.")

mask = (np.real(c_clean) > -0.5) & (np.real(c_clean) < 1.5) & (np.imag(c_clean) > -10.0)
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
plt.title('Validation: Orr-Sommerfeld (Dual-Grid Filtered)\n$U(z) = 1-z, Re=5714, k=1.0$', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()