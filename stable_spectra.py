import numpy as np
import dedalus.public as d3
import logging
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# ==========================================
# 1. Parameters & Nondimensionalization
# ==========================================
Nz = 128
Lz = 2.0          

# Choosing a highly stable point from the blue region
Re = 4000.0       
Pr = 7.0          
alpha = 1.0   
Ra_nl = 0.0       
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
eta = dist.Field(name='eta') 

tau_p   = dist.Field(name='tau_p')
tau_u1  = dist.Field(name='tau_u1')
tau_u2  = dist.Field(name='tau_u2')
tau_w1  = dist.Field(name='tau_w1')
tau_w2  = dist.Field(name='tau_w2')
tau_t1  = dist.Field(name='tau_t1')
tau_t2  = dist.Field(name='tau_t2')
sigma = dist.Field(name='sigma')

# ==========================================
# 4. Base State Profiles
# ==========================================
z = dist.local_grid(zbasis)

U_base = dist.Field(bases=zbasis)
U_base['g'] = 1.0 - z**2
U_dz = dist.Field(bases=zbasis)
U_dz['g'] = -2.0 * z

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

problem.add_equation("dx(u) + dz(w) + tau_p = 0")
problem.add_equation("sigma*u + U_base*dx(u) + w*U_dz + dx(p) - (1/Re)*(dx(dx(u)) + dz(dz(u))) + lift(tau_u1) + lift2(tau_u2) = 0")
problem.add_equation("sigma*w + U_base*dx(w) + dz(p) - (1/Re)*(dx(dx(w)) + dz(dz(w))) - Ra_nl*(T_base - T_max_scaled)*theta + lift(tau_w1) + lift2(tau_w2) = 0")
problem.add_equation("sigma*theta + U_base*dx(theta) + w*T_dz - (1/(Re*Pr))*(dx(dx(theta)) + dz(dz(theta))) + lift(tau_t1) + lift2(tau_t2) = 0")

problem.add_equation("u(z='left') = 0")
problem.add_equation("w(z='left') = 0")
problem.add_equation("theta(z='left') = 0")
problem.add_equation("u(z='right') + eta*U_dz(z='right') = 0")
problem.add_equation("w(z='right') - sigma*eta - U_base(z='right')*dx(eta) = 0")
problem.add_equation("theta(z='right') + eta*T_dz(z='right') = 0")
problem.add_equation("eta = 0") 
problem.add_equation("integ(p) = 0")

# ==========================================
# 7. Solver 
# ==========================================
logger.info("Building Solver...")
solver = problem.build_solver()

logger.info("Solving EVP dense...")
solver.solve_dense(solver.subproblems[0])

# ==========================================
# 8. Extract and Filter Eigenvalues
# ==========================================
evals = solver.eigenvalues
valid_evals = evals[np.isfinite(evals)]

# Expanded threshold to capture the highly damped tails of the Y-shape
valid_evals = valid_evals[np.abs(valid_evals) < 200] 
# Additional filter to catch and remove runaway spurious numerical modes
valid_evals = valid_evals[valid_evals.real < 5.0]

sorted_indices = np.argsort(valid_evals.real)[::-1]
sorted_evals = valid_evals[sorted_indices]

if len(sorted_evals) > 0:
    leading_eval = sorted_evals[0]
    
    logger.info(f"Leading Eigenvalue: {leading_eval:.8f}")

    plt.figure(figsize=(10, 8))
    
    # Plot all valid modes
    plt.scatter(sorted_evals.imag, sorted_evals.real, marker='o', alpha=0.5, color='royalblue', label='Highly Damped / Stable Modes')
    
    # Highlight the least stable (leading) mode
    plt.scatter(leading_eval.imag, leading_eval.real, color='red', s=100, edgecolor='black', label='Leading Mode (Most Dangerous)', zorder=5)
    
    # Draw axes
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Neutral Stability Line')
    
    plt.xlabel(r'Frequency ($\Im(\sigma)$)', fontsize=14)
    plt.ylabel(r'Growth Rate ($\Re(\sigma)$)', fontsize=14)
    plt.title(f'Zoomed-Out Eigenspectrum in Stable Region\n(Re={Re}, $\\alpha$={alpha})', fontsize=16)
    
    # Let matplotlib auto-scale the zoomed-out view, but ensure grid is clear
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
else:
    logger.error("No valid eigenvalues found!")