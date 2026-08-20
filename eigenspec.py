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

# Classical Critical Point
Re = 5772.22       
Pr = 7.0          
alpha = 1.02056   
Ra_nl = 0.0       
T_max_scaled = 0.4 

# --- STEFAN NUMBER ---
S = 1e6 # Rigid wall limit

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

# EIGENVALUE IS NOW COMPLEX PHASE SPEED (c)
c = dist.Field(name='c')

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
# 6. Problem Formulation 
# ==========================================
ns = globals().copy()
ns.update(locals())

problem = d3.EVP([p, u, w, theta, eta, 
                  tau_p, tau_u1, tau_u2, tau_w1, tau_w2, tau_t1, tau_t2],
                 eigenvalue=c, namespace=ns)

problem.add_equation("dx(u) + dz(w) + tau_p = 0")

problem.add_equation("-1j*alpha*c*u + U_base*dx(u) + w*U_dz + dx(p) - (1/Re)*(dx(dx(u)) + dz(dz(u))) + lift(tau_u1) + lift2(tau_u2) = 0")
problem.add_equation("-1j*alpha*c*w + U_base*dx(w) + dz(p) - (1/Re)*(dx(dx(w)) + dz(dz(w))) - Ra_nl*(T_base - T_max_scaled)*theta + lift(tau_w1) + lift2(tau_w2) = 0")
problem.add_equation("-1j*alpha*c*theta + U_base*dx(theta) + w*T_dz - (1/(Re*Pr))*(dx(dx(theta)) + dz(dz(theta))) + lift(tau_t1) + lift2(tau_t2) = 0")

# Boundary Conditions (Bottom Wall)
problem.add_equation("u(z='left') = 0")
problem.add_equation("w(z='left') = 0")
problem.add_equation("theta(z='left') = 0")

# Boundary Conditions (Top Interface)
problem.add_equation("u(z='right') + eta*U_dz(z='right') = 0")
problem.add_equation("w(z='right') + 1j*alpha*c*eta - U_base(z='right')*dx(eta) = 0")
problem.add_equation("theta(z='right') + eta*T_dz(z='right') = 0")

# Coupled Stefan Condition 
problem.add_equation("-1j*alpha*c*eta + (1/(Re*Pr*S)) * dz(theta)(z='right') = 0") 

# Pressure Gauge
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
valid_c = evals[np.isfinite(evals)]

# Separate into purely real and imaginary parts
c_r = valid_c.real
c_i = valid_c.imag

# Filter out extreme runaway numerical modes to keep sorting clean
valid_mask = np.abs(c_i) < 50.0
c_r = c_r[valid_mask]
c_i = c_i[valid_mask]
valid_c = valid_c[valid_mask]

# Sort by the imaginary part (since c_i dictates stability)
sorted_indices = np.argsort(c_i)[::-1]
sorted_c_r = c_r[sorted_indices]
sorted_c_i = c_i[sorted_indices]
sorted_c_complex = valid_c[sorted_indices]

if len(sorted_c_complex) > 0:
    leading_c = sorted_c_complex[0]
    critical_c_r = sorted_c_r[0]
    critical_c_i = sorted_c_i[0]
    
    logger.info("==================================================")
    logger.info("              CRITICAL NODE IDENTIFIED            ")
    logger.info("==================================================")
    logger.info(f"Complex Phase Speed (c) : {leading_c:.8f}")
    logger.info(f"Real Phase Speed (c_r)  : {critical_c_r:.8f}")
    logger.info(f"Imag Phase Speed (c_i)  : {critical_c_i:.8e}")
    logger.info("==================================================")

    # Squeezed aspect ratio for the plot
    plt.figure(figsize=(8, 8))
    
    plt.scatter(sorted_c_r, sorted_c_i, marker='o', alpha=0.6, color='royalblue', label='Stable Modes')
    plt.scatter(critical_c_r, critical_c_i, color='red', s=120, edgecolor='black', label='Leading Mode', zorder=5)
    
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5)
    
    annotation_text = f"$c_r$ = {critical_c_r:.4f}\n$c_i$ = {critical_c_i:.2e}"
    plt.annotate(annotation_text,
                 xy=(critical_c_r, critical_c_i),
                 xytext=(30, -30), textcoords='offset points',
                 bbox=dict(boxstyle="round,pad=0.5", fc="lightyellow", ec="red", lw=1.5, alpha=0.9),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color='red', lw=1.5),
                 fontsize=11, fontweight='bold', zorder=10)
    
    plt.xlabel(r'Real Phase Speed ($c_r$)', fontsize=14)
    plt.ylabel(r'Imaginary Phase Speed ($c_i$)', fontsize=14)
    plt.title(f'Phase Speed Spectrum (Re={Re}, $\\alpha$={alpha}, S={S})', fontsize=16)
    
    # ZOOM LIMITS: Focus tightly on the physical wave spectrum
    plt.xlim(-0.05, 1.05)
    plt.ylim(-1.0, 0.05)
    
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.show()
else:
    logger.error("No valid eigenvalues found!")