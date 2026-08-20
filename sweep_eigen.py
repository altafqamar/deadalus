import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Suppress Dedalus solver logs during the loop to keep output clean
logging.getLogger('dedalus').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ==========================================
# 1. Fixed Parameters & Setup
# ==========================================
Nz = 128
Lz = 2.0          

Re = 100   
Pr = 7.0          
alpha = 1.02056   
S = 1.0           # Dynamic phase-change interface enabled
T_max_scaled = 0.4 

# The array of Rayleigh numbers to loop over
# We scale up to 5e6 to ensure the buoyancy forces (which are scaled 
# down by Re^2 in the momentum equation) visibly compete with the shear.
Ra_values = [0, 1e5, 5e5, 1e6, 2.5e6, 5e6]

# Data storage for plotting
spectra_data = []
leading_modes_r = []
leading_modes_i = []

# ==========================================
# 2. Spectral Domain
# ==========================================
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=np.complex128)
zbasis = d3.ChebyshevT(zcoord, size=Nz, bounds=(-1, 1))
z = dist.local_grid(zbasis)

dz = lambda A: d3.Differentiate(A, zcoord)
dx = lambda A: 1j * alpha * A
lift_basis = zbasis.derivative_basis(1)
lift = lambda A: d3.Lift(A, lift_basis, -1)
lift2 = lambda A: d3.Lift(A, lift_basis, -2)

logger.info(f"Starting Ra sweep for {len(Ra_values)} values...")

# ==========================================
# 3. The Parameter Sweep Loop
# ==========================================
for Ra_val in Ra_values:
    
    # Define Fields
    p = dist.Field(name='p', bases=zbasis)
    u = dist.Field(name='u', bases=zbasis)
    w = dist.Field(name='w', bases=zbasis)
    theta = dist.Field(name='theta', bases=zbasis)
    eta = dist.Field(name='eta') 
    
    tau_p   = dist.Field(name='tau_p')
    tau_u1  = dist.Field(name='tau_u1')
    tau_u2  = dist.Field(name='tau_u2')
    tau_w1  = dist.Field(name='tau_w1')
    tau_w2  = dist.Field(name='tau_w2')
    tau_t1  = dist.Field(name='tau_t1')
    tau_t2  = dist.Field(name='tau_t2')
    c       = dist.Field(name='c')

    # Base State Profiles
    U_base = dist.Field(bases=zbasis)
    U_base['g'] = 1.0 - z**2
    U_dz = dist.Field(bases=zbasis)
    U_dz['g'] = -2.0 * z

    T_base = dist.Field(bases=zbasis)
    T_base['g'] = 0.5 * (1.0 - z)
    T_dz = dist.Field(bases=zbasis)
    T_dz['g'] = -0.5

    # Formulate Problem
    ns = globals().copy()
    ns.update(locals())
    
    problem = d3.EVP([p, u, w, theta, eta, 
                      tau_p, tau_u1, tau_u2, tau_w1, tau_w2, tau_t1, tau_t2],
                     eigenvalue=c, namespace=ns)

    problem.add_equation("dx(u) + dz(w) + tau_p = 0")
    problem.add_equation("-1j*alpha*c*u + U_base*dx(u) + w*U_dz + dx(p) - (1/Re)*(dx(dx(u)) + dz(dz(u))) + lift(tau_u1) + lift2(tau_u2) = 0")
    
    # Z-Momentum with active Ra_val
    problem.add_equation("-1j*alpha*c*w + U_base*dx(w) + dz(p) - (1/Re)*(dx(dx(w)) + dz(dz(w))) - (2*Ra_val/(Re**2 * Pr))*(T_base - T_max_scaled)*theta + lift(tau_w1) + lift2(tau_w2) = 0")
    
    problem.add_equation("-1j*alpha*c*theta + U_base*dx(theta) + w*T_dz - (1/(Re*Pr))*(dx(dx(theta)) + dz(dz(theta))) + lift(tau_t1) + lift2(tau_t2) = 0")

    # Boundary Conditions
    problem.add_equation("u(z='left') = 0")
    problem.add_equation("w(z='left') = 0")
    problem.add_equation("theta(z='left') = 0")

    problem.add_equation("u(z='right') + eta*U_dz(z='right') = 0")
    problem.add_equation("w(z='right') + 1j*alpha*c*eta - U_base(z='right')*dx(eta) = 0")
    problem.add_equation("theta(z='right') + eta*T_dz(z='right') = 0")
    
    # Active Stefan Condition
    problem.add_equation("-1j*alpha*c*eta + (1/(Re*Pr*S)) * dz(theta)(z='right') = 0") 
    
    problem.add_equation("integ(p) = 0")

    # Solve
    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])

    # Extract and filter
    evals = solver.eigenvalues
    valid_c = evals[np.isfinite(evals)]
    
    # Isolate relevant physical modes
    valid_mask = (np.abs(valid_c.imag) < 50.0) & (valid_c.real > -0.5) & (valid_c.real < 1.5)
    valid_c = valid_c[valid_mask]
    
    c_r = valid_c.real
    c_i = valid_c.imag
    growth = alpha * c_i
    
    # Sort by growth rate
    sorted_indices = np.argsort(growth)[::-1]
    c_r_sorted = c_r[sorted_indices]
    growth_sorted = growth[sorted_indices]
    
    # Store data
    spectra_data.append((c_r_sorted, growth_sorted))
    leading_modes_r.append(c_r_sorted[0])
    leading_modes_i.append(growth_sorted[0])
    
    logger.info(f"Solved Ra = {Ra_val:.1e} | Max Growth: {growth_sorted[0]:.4e} | Phase Speed: {c_r_sorted[0]:.4f}")

logger.info("Sweep complete. Generating plot...")

# ==========================================
## ==========================================
# 4. Visualization (Subplots Grid)
# ==========================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True)
axes = axes.flatten()

for idx, Ra_val in enumerate(Ra_values):
    cr, ci = spectra_data[idx]
    ax = axes[idx]
    
    # Plot stable modes
    ax.scatter(cr, ci, marker='o', alpha=0.5, color='royalblue', s=20, label='Stable')
    
    # Highlight the leading mode
    ax.scatter(cr[0], ci[0], color='red', s=80, edgecolor='black', label='Leading')
    
    # Formatting
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.set_title(f'Ra = {Ra_val:.1e}', fontsize=12, fontweight='bold')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-1.5, 0.2)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    if idx >= 3:
        ax.set_xlabel(r'Phase Speed ($c_r$)', fontsize=10)
    if idx % 3 == 0:
        ax.set_ylabel(r'Growth Rate ($\alpha c_i$)', fontsize=10)

plt.suptitle(f'Evolution of Eigenspectrum with Buoyancy (Re={Re}, $\\alpha$={alpha}, S={S})', fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()