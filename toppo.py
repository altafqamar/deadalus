import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging

# Suppress overly verbose Dedalus output during loops
logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1. PHYSICAL PARAMETERS
# ==========================================
Pe = 100.0       # Peclet Number
Pr = 7.0         # Prandtl Number (e.g., water)
Ra = 5000.0      # Rayleigh Number
Lambda = 1.0     # Temperature ratio (and initial ice thickness d0)
S = 1.0          # Stefan Number
d0 = Lambda      # Base state ice thickness

m = 0.0          # Spanwise wavenumber (2D roll assumption)
k_vals = np.linspace(0.1, 5.0, 40)  # Array of k values to track the TS branch

# ==========================================
# 2. GRID & BASIS SETUP (The Domain Scaling Trick)
# ==========================================
# Both domains are computationally mapped to z in [0, 1]
Nz = 64
zcoord = d3.Coordinate('z')
dist = d3.Distributor(zcoord, dtype=np.complex128)
basis = d3.Chebyshev(zcoord, size=Nz, bounds=(0, 1))

# Base flow profiles evaluated on the grid
z = dist.local_grid(zcoord)
U_base = dist.Field(name='U_base', bases=basis)
U_base['g'] = 1 - z

# ==========================================
# 3. FIELDS & VARIABLES
# ==========================================
# Primary State Variables (X)
w = dist.Field(name='w', bases=basis)
theta_l = dist.Field(name='theta_l', bases=basis)
theta_s = dist.Field(name='theta_s', bases=basis) # Lives in scaled zeta space
h = dist.Field(name='h')                          # 0D Scalar for interface amplitude
sigma = dist.Field(name='sigma')                  # The complex eigenvalue

# Tau polynomials for boundary conditions
tau_w1 = dist.Field(name='tau_w1')
tau_w2 = dist.Field(name='tau_w2')
tau_w3 = dist.Field(name='tau_w3')
tau_w4 = dist.Field(name='tau_w4')
tau_tl1 = dist.Field(name='tau_tl1')
tau_tl2 = dist.Field(name='tau_tl2')
tau_ts1 = dist.Field(name='tau_ts1')
tau_ts2 = dist.Field(name='tau_ts2')

# Helper operators
dz = lambda A: d3.D(A, zcoord)
lift_basis = basis.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, lift_basis, n)

# ==========================================
# 4. SOLVER LOOP (Tracking the Branch)
# ==========================================
max_growth_rates = []
phase_speeds = []

print("Starting Eigenvalue Sweep...")
for k in k_vals:
    gamma2 = k**2 + m**2
    
    # ------------------------------------------
    # THE MASTER MATRICES (A * X = sigma * B * X)
    # ------------------------------------------
    problem = d3.EVP([w, theta_l, theta_s, h, 
                      tau_w1, tau_w2, tau_w3, tau_w4, 
                      tau_tl1, tau_tl2, tau_ts1, tau_ts2], 
                      eigenvalue=sigma, namespace=locals())

    # ROW 1: Fluid Vertical Velocity (w)
    # A11, A12 = sigma * B11
    problem.add_equation("""
        Pr*( dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w ) 
        - 1j*k*Pe*( U_base*(dz(dz(w)) - gamma2*w) ) 
        - gamma2 * (Ra*Pr/Pe) * theta_l 
        + lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) 
        = -1j*sigma*( dz(dz(w)) - gamma2*w )
    """)

    # ROW 2: Liquid Temperature (theta_l)
    # A21, A22 = sigma * B22
    # Note: Base gradient Dz(T_L) = -1, so Pe*(DzT_L)*w = -Pe*w
    problem.add_equation("""
        -Pe*w 
        + (dz(dz(theta_l)) - gamma2*theta_l) - 1j*k*Pe*U_base*theta_l 
        + lift(tau_tl1,-1) + lift(tau_tl2,-2) 
        = -1j*sigma*theta_l
    """)

    # ROW 3: Solid Temperature (theta_s) -> Scaled by 1/d0
    # A33 = sigma * B33
    problem.add_equation("""
        (1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s 
        + lift(tau_ts1,-1) + lift(tau_ts2,-2) 
        = -1j*sigma*theta_s
    """)

    # ROW 4: The Stefan Condition (Evaluated at Interface)
    # A42, A43 = sigma * B44
    # Liquid interface is at z=1. Solid interface (zeta=0) is at z=0 in shared grid.
    problem.add_equation("""
        -(1/(Lambda*S))*dz(theta_l)(z=1) 
        + (1/(Lambda*S))*(1/d0)*dz(theta_s)(z=0) 
        = -1j*sigma*h
    """)

    # ------------------------------------------
    # 8 SPATIAL BOUNDARY CONDITIONS
    # ------------------------------------------
    # Bottom of Liquid Wall (z = 0)
    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")

    # The Moving Interface (Liquid at z=1, Solid at z=0 in shared grid)
    # Base shear Du = -1. Base temp gradients D_Tl = -1, D_Ts = -1.
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) - 1j*k*(-1)*h = 0")
    problem.add_equation("theta_l(z=1) + (-1)*h = 0")
    problem.add_equation("theta_s(z=0) + (-1)*h = 0")

    # Top of Solid Ice (zeta=1, which is z=1 in shared grid)
    problem.add_equation("theta_s(z=1) = 0")

    # ------------------------------------------
    # SOLVE THE EVP
    # ------------------------------------------
    solver = problem.build_solver()
    
    # Target eigenvalues near the origin to find the dominant physical modes
    solver.solve_sparse(solver.subproblems[0], N=30, target=0.0 + 0.0j)
    
    # Filter out spurious numerical modes (eigenvalues going to infinity)
    evals = solver.eigenvalues
    evals = evals[np.isfinite(evals)]
    evals = evals[np.abs(evals) < 1e4]

    # Find the most unstable mode (Maximum imaginary part because time ~ exp(-i*sigma*t) -> exp(sigma_i * t))
    if len(evals) > 0:
        max_idx = np.argmax(np.imag(evals))
        most_unstable = evals[max_idx]
        max_growth_rates.append(np.imag(most_unstable))
        phase_speeds.append(np.real(most_unstable))
    else:
        max_growth_rates.append(np.nan)
        phase_speeds.append(np.nan)

    print(f"k = {k:.2f} | Max Growth Rate (sigma_i) = {np.imag(most_unstable):.5f}")

# ==========================================
# 5. PLOT THE TOLLMIEN-SCHLICHTING BRANCH
# ==========================================
plt.figure(figsize=(10, 5))

# Plot Growth Rate Curve
plt.subplot(1, 2, 1)
plt.plot(k_vals, max_growth_rates, 'b.-', linewidth=2)
plt.axhline(0, color='k', linestyle='--', alpha=0.5)
plt.xlabel('Wavenumber (k)')
plt.ylabel('Growth Rate ($\sigma_i$)')
plt.title('Stability Branch (Dispersion Relation)')
plt.grid(True)

# Plot Phase Speed
plt.subplot(1, 2, 2)
plt.plot(k_vals, phase_speeds, 'r.-', linewidth=2)
plt.xlabel('Wavenumber (k)')
plt.ylabel('Phase Frequency ($\sigma_r$)')
plt.title('Wave Speed vs. Wavenumber')
plt.grid(True)

plt.tight_layout()
plt.show()