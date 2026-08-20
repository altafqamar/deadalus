import numpy as np
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging

# Suppress excessive Dedalus logging
logging.getLogger('dedalus').setLevel(logging.WARNING)

print("--- Running Standard Orr-Sommerfeld EVP ---")

# -------------------------------------------------------------------------
# 1. Physical Parameters (Full-Width Scaling)
# -------------------------------------------------------------------------
# Scaled for a domain of z in [0, 1] instead of y in [-1, 1]
Re = 11544.44   # 2 * 5772.22 (Critical Reynolds Number)
k = 2.04112     # 2 * 1.02056 (Critical Wavenumber)
N = 128         # Chebyshev resolution
j = 1j          # Complex operator

# -------------------------------------------------------------------------
# 2. Domain & Basis Setup
# -------------------------------------------------------------------------
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=np.complex128)

# Single domain for the fluid: z in [0, 1]
zbasis = d3.ChebyshevT(zcoord, size=N, bounds=(0, 1))
z = dist.local_grid(zbasis)

# -------------------------------------------------------------------------
# 3. Base State (Plane Poiseuille Flow)
# -------------------------------------------------------------------------
U = dist.Field(name='U', bases=zbasis)
U['g'] = 4 * z * (1 - z)

Uzz = dist.Field(name='Uzz', bases=zbasis)
Uzz['g'] = -8 * np.ones_like(z)

# -------------------------------------------------------------------------
# 4. Fields Setup
# -------------------------------------------------------------------------
w = dist.Field(name='w', bases=zbasis)
wz = dist.Field(name='wz', bases=zbasis)
wzz = dist.Field(name='wzz', bases=zbasis)
wzzz = dist.Field(name='wzzz', bases=zbasis)

# Eigenvalue
sigma = dist.Field(name='sigma')

# Tau polynomials for the 4 boundary conditions
tau_1 = dist.Field(name='tau_1')
tau_2 = dist.Field(name='tau_2')
tau_3 = dist.Field(name='tau_3')
tau_4 = dist.Field(name='tau_4')

# -------------------------------------------------------------------------
# 5. Problem Formulation
# -------------------------------------------------------------------------
# Define operators FIRST to capture in locals()
dz = lambda A: d3.Differentiate(A, zcoord)
lift = lambda A: d3.Lift(A, zbasis.derivative_basis(1), -1)

variables = [w, wz, wzz, wzzz, tau_1, tau_2, tau_3, tau_4]
problem = d3.EVP(variables, eigenvalue=sigma, namespace=locals())

# First-order substitutions
problem.add_equation("dz(w) - wz + lift(tau_1) = 0")
problem.add_equation("dz(wz) - wzz + lift(tau_2) = 0")
problem.add_equation("dz(wzz) - wzzz + lift(tau_3) = 0")

# Standard Orr-Sommerfeld Equation (Advective Timescale)
# (sigma + i*k*U)*nabla^2(w) - i*k*U''*w = (1/Re)*nabla^4(w)
problem.add_equation(
    "sigma*(wzz - k**2 * w) "
    "- (1/Re) * (dz(wzzz) - 2*k**2 * wzz + k**4 * w) "
    "+ j*k*U*(wzz - k**2 * w) - j*k*Uzz*w + lift(tau_4) = 0"
)

# Boundary Conditions (Rigid, impermeable walls at z=0 and z=1)
problem.add_equation("w(z=0) = 0")
problem.add_equation("wz(z=0) = 0")
problem.add_equation("w(z=1) = 0")
problem.add_equation("wz(z=1) = 0")

# -------------------------------------------------------------------------
# 6. Solver Execution
# -------------------------------------------------------------------------
solver = problem.build_solver()
solver.solve_dense(solver.subproblems[0])

# -------------------------------------------------------------------------
# 7. Post-Processing (Phase Speed Convention)
# -------------------------------------------------------------------------
evals = solver.eigenvalues
finite_evals = evals[np.isfinite(evals)]

# Because we formulated directly in the advective timescale (1/Re), 
# we DO NOT need to divide by Pe here.
growth_rates = finite_evals.real

# Extract phase speed: sigma_i = -k * c_r  =>  c_r = -sigma_i / k
phase_speeds = -finite_evals.imag / k

# Filter spurious numerical modes (Keep Phase Speed between 0 and 1)
mask = (growth_rates > -1.5) & (phase_speeds > 0.0) & (phase_speeds < 1.1)

clean_growth = growth_rates[mask]
clean_phase = phase_speeds[mask]

# Identify the dominant TS mode
max_idx = np.argmax(clean_growth)
max_growth_val = clean_growth[max_idx]
max_phase_val = clean_phase[max_idx]

print(f"Critical TS Mode: Growth Rate = {max_growth_val:.6e}, Phase Speed = {max_phase_val:.4f}")

# -------------------------------------------------------------------------
# 8. Visualization
# -------------------------------------------------------------------------
plt.figure(figsize=(9, 7))

# Plot full spectrum
plt.scatter(clean_phase, clean_growth, marker='o', color='dodgerblue', 
            alpha=0.6, edgecolors='k', label='Stable / Damped Modes')

# Highlight dominant mode
plt.scatter(max_phase_val, max_growth_val, marker='*', s=350, color='crimson', 
            edgecolors='black', linewidths=1.5, zorder=5,
            label=f'Dominant Mode (Re={max_growth_val:.2e})')

plt.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Neutral Stability')

# Lock axes to physical bounds
plt.xlim(-0.05, 1.05)
plt.ylim(-1.0, 0.05)

plt.title(f'Standard Orr-Sommerfeld Eigenspectrum\nRe={Re}, k={k}', fontsize=14, pad=15)
plt.xlabel('Phase Speed ($c_r$)', fontsize=12)
plt.ylabel('Growth Rate ($\sigma_r$)', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='lower left', framealpha=0.9, fontsize=10)
plt.tight_layout()
plt.show()