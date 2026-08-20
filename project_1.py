import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# ==========================================
# 1. Parameters & Nondimensionalization
# ==========================================
# Geometry and Grid
Nz = 128
Lz = 2.0          # Domain from z = -1 to z = 1

# Dimensionless Parameters (Classical Hydrodynamic Scaling)
Re = 5772.22      # Critical Reynolds number for plane Poiseuille flow
Pr = 7.0          # Prandtl number for water
alpha = 1.02056   # Critical streamwise wavenumber
Ra_nl = 0.0       # Nonlinear Rayleigh number (Set to 0 to validate T-S waves)

# Base state temperature parameters
T_max_scaled = 0.4 

# ==========================================
# 2. Domain & Bases
# ==========================================
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=np.complex128)
zbasis = d3.ChebyshevT(zcoord, size=Nz, bounds=(-1, 1))

# ==========================================
# 3. Fields & Variables
# ==========================================
p = dist.Field(name='p', bases=zbasis)
u = dist.Field(name='u', bases=zbasis)
w = dist.Field(name='w', bases=zbasis)
theta = dist.Field(name='theta', bases=zbasis)
eta = dist.Field(name='eta') # 0D Interface perturbation

# Tau polynomials for enforcing boundary conditions
tau_p   = dist.Field(name='tau_p')
tau_u1  = dist.Field(name='tau_u1')
tau_u2  = dist.Field(name='tau_u2')
tau_w1  = dist.Field(name='tau_w1')
tau_w2  = dist.Field(name='tau_w2')
tau_t1  = dist.Field(name='tau_t1')
tau_t2  = dist.Field(name='tau_t2')

# Eigenvalue
sigma = dist.Field(name='sigma')

# ==========================================
# 4. Base State Profiles
# ==========================================
z = dist.local_grid(zbasis)

# Base flow: Plane Poiseuille
U_base = dist.Field(bases=zbasis)
U_base['g'] = 1.0 - z**2

U_dz = dist.Field(bases=zbasis)
U_dz['g'] = -2.0 * z

# Base temperature (Linear conductive profile in fluid: 1 at bottom, 0 at top)
T_base = dist.Field(bases=zbasis)
T_base['g'] = 0.5 * (1.0 - z)

T_dz = dist.Field(bases=zbasis)
T_dz['g'] = -0.5

# ==========================================
# 5. Differential Operators
# ==========================================
dz = lambda A: d3.Differentiate(A, zcoord)
dx = lambda A: 1j * alpha * A

lift_basis = zbasis.derivative_basis(1)
lift = lambda A: d3.Lift(A, lift_basis, -1)
lift2 = lambda A: d3.Lift(A, lift_basis, -2)

# ==========================================
# 6. Problem Formulation (Classical Scaling)
# ==========================================
problem = d3.EVP([p, u, w, theta, eta, 
                  tau_p, tau_u1, tau_u2, tau_w1, tau_w2, tau_t1, tau_t2],
                 eigenvalue=sigma, namespace=locals())

# Continuity
problem.add_equation("dx(u) + dz(w) + tau_p = 0")

# X-Momentum (Viscous term divided by Re)
problem.add_equation("sigma*u + U_base*dx(u) + w*U_dz + dx(p) - (1/Re)*(dx(dx(u)) + dz(dz(u))) + lift(tau_u1) + lift2(tau_u2) = 0")

# Z-Momentum (Viscous term divided by Re)
problem.add_equation("sigma*w + U_base*dx(w) + dz(p) - (1/Re)*(dx(dx(w)) + dz(dz(w))) - Ra_nl*(T_base - T_max_scaled)*theta + lift(tau_w1) + lift2(tau_w2) = 0")

# Energy Equation (Thermal diffusion divided by Re*Pr)
problem.add_equation("sigma*theta + U_base*dx(theta) + w*T_dz - (1/(Re*Pr))*(dx(dx(theta)) + dz(dz(theta))) + lift(tau_t1) + lift2(tau_t2) = 0")

# ==========================================
# 7. Boundary Conditions
# ==========================================
# Bottom Wall (z = -1): Rigid, Isothermal
problem.add_equation("u(z='left') = 0")
problem.add_equation("w(z='left') = 0")
problem.add_equation("theta(z='left') = 0")

# Top Interface (z = 1): Phase Change
problem.add_equation("u(z='right') + eta*U_dz(z='right') = 0")
problem.add_equation("w(z='right') - sigma*eta - U_base(z='right')*dx(eta) = 0")
problem.add_equation("theta(z='right') + eta*T_dz(z='right') = 0")
problem.add_equation("eta = 0") 
problem.add_equation("integ(p) = 0")

# ==========================================
# 8. Solver 
# ==========================================
logger.info("Building Solver...")
solver = problem.build_solver()

logger.info("Solving EVP dense...")
solver.solve_dense(solver.subproblems[0])

# ==========================================
# 9. Extract and Filter Eigenvalues
# ==========================================
evals = solver.eigenvalues
valid_evals = evals[np.isfinite(evals)]
# Reverted threshold back to O(1) magnitude expectations
valid_evals = valid_evals[np.abs(valid_evals) < 1e2] 

# Sort by real part (growth rate)
sorted_indices = np.argsort(valid_evals.real)[::-1]
sorted_evals = valid_evals[sorted_indices]

# Safety check to prevent IndexError
if len(sorted_evals) > 0:
    leading_eval = sorted_evals[0]
    max_growth_rate = leading_eval.real
    critical_freq = leading_eval.imag
    
    # --- ENHANCED TERMINAL OUTPUT ---
    logger.info("==================================================")
    logger.info("              CRITICAL NODE IDENTIFIED            ")
    logger.info("==================================================")
    logger.info(f"Complex Eigenvalue : {leading_eval:.8f}")
    logger.info(f"Max Growth Rate (Re): {max_growth_rate:.8e}")
    logger.info(f"Wave Frequency  (Im): {critical_freq:.8e}")
    logger.info("==================================================")

    # --- ENHANCED PLOTTING ---
    plt.figure(figsize=(10, 7))
    plt.scatter(sorted_evals.imag, sorted_evals.real, marker='o', alpha=0.6, label='Stable Modes')
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5)
    
    # Highlight the leading eigenvalue in red
    plt.scatter(critical_freq, max_growth_rate, color='red', s=120, edgecolor='black', label='Critical / Most Unstable Mode', zorder=5)
    
    # Add floating text box annotation pointing to the critical node
    annotation_text = f"$\\sigma_{{max}} = {max_growth_rate:.2e}$\n$\\omega = {critical_freq:.2e}$"
    plt.annotate(annotation_text,
                 xy=(critical_freq, max_growth_rate),
                 xytext=(30, -40), textcoords='offset points',
                 bbox=dict(boxstyle="round,pad=0.5", fc="lightyellow", ec="red", lw=1.5, alpha=0.9),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.2", color='red', lw=1.5),
                 fontsize=12, fontweight='bold', zorder=10)
    
    plt.xlabel(r'Frequency ($\Im(\sigma)$)', fontsize=12)
    plt.ylabel(r'Growth Rate ($\Re(\sigma)$)', fontsize=12)
    plt.title(f'Linear Stability Spectrum (Re={Re}, $\\alpha$={alpha})', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    plt.show()
else:
    logger.error("No valid eigenvalues found! Check your filtering criteria or matrix formulation.")