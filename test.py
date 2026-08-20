import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging

# Suppress excessive Dedalus logging
logging.getLogger('dedalus').setLevel(logging.WARNING)

# ==========================================
# 1. THE OS + SQUIRE SOLVER (v3)
# ==========================================
def build_os_squire_solver(alpha, beta, Re, N=128):
    """Solves the coupled Orr-Sommerfeld and Squire equations."""
    
    # 1. Domain and Basis
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    zbasis = d3.ChebyshevT(zcoord, size=N, bounds=(-1, 1))

    # 2. Eigenvalue Field
    omega = dist.Field(name='omega')

    # 3. Variables (v = normal velocity, eta = normal vorticity)
    v     = dist.Field(name='v', bases=zbasis)
    v_z   = dist.Field(name='v_z', bases=zbasis)
    v_zz  = dist.Field(name='v_zz', bases=zbasis)
    v_zzz = dist.Field(name='v_zzz', bases=zbasis)
    
    eta   = dist.Field(name='eta', bases=zbasis)
    eta_z = dist.Field(name='eta_z', bases=zbasis)

    # 4. Tau Polynomials (4 for OS, 2 for Squire)
    tau_1 = dist.Field(name='tau_1')
    tau_2 = dist.Field(name='tau_2')
    tau_3 = dist.Field(name='tau_3')
    tau_4 = dist.Field(name='tau_4')
    tau_5 = dist.Field(name='tau_5')
    tau_6 = dist.Field(name='tau_6')

    # 5. Background Flow
    z = dist.local_grid(zbasis)
    U = dist.Field(name='U', bases=zbasis)
    U['g'] = 1 - z**2
    U_z = dist.Field(name='U_z', bases=zbasis)
    U_z['g'] = -2.0 * z
    U_zz = dist.Field(name='U_zz', bases=zbasis)
    U_zz['g'] = -2.0

    k2 = alpha**2 + beta**2

    # 6. Operators
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift = lambda A: d3.Lift(A, zbasis, -1)

    # 7. Setup EVP
    problem = d3.EVP(
        [v, v_z, v_zz, v_zzz, eta, eta_z, tau_1, tau_2, tau_3, tau_4, tau_5, tau_6], 
        eigenvalue=omega, 
        namespace=locals()
    )

    # 8. Equations (Reductions)
    problem.add_equation("dz(v) - v_z + lift(tau_1) = 0")
    problem.add_equation("dz(v_z) - v_zz + lift(tau_2) = 0")
    problem.add_equation("dz(v_zz) - v_zzz + lift(tau_3) = 0")
    problem.add_equation("dz(eta) - eta_z + lift(tau_5) = 0")

    # 9. Equations (Physics)
    os_eq = (
        "-1j*omega*(v_zz - k2*v) + 1j*alpha*U*(v_zz - k2*v) - 1j*alpha*U_zz*v "
        "- (1/Re)*(dz(v_zzz) - 2*k2*v_zz + (k2**2)*v) + lift(tau_4) = 0"
    )
    squire_eq = (
        "-1j*omega*eta + 1j*alpha*U*eta - (1/Re)*(dz(eta_z) - k2*eta) "
        "+ 1j*beta*U_z*v + lift(tau_6) = 0"
    )
    problem.add_equation(os_eq)
    problem.add_equation(squire_eq)

    # 10. Boundary Conditions
    problem.add_equation("v(z='left') = 0")
    problem.add_equation("v_z(z='left') = 0")
    problem.add_equation("eta(z='left') = 0")
    
    problem.add_equation("v(z='right') = 0")
    problem.add_equation("v_z(z='right') = 0")
    problem.add_equation("eta(z='right') = 0")

    # 11. Solve
    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    return solver, z

# ==========================================
# 2. COMPUTE THE DATA
# ==========================================
print("Solving Case 1 (Spectrum A)...")
solver_1, _ = build_os_squire_solver(alpha=1.0, beta=0.0, Re=10000.0)
evals_1 = solver_1.eigenvalues[np.isfinite(solver_1.eigenvalues)]
c_1 = evals_1 / 1.0  # Phase speed c = omega/alpha

print("Solving Case 2 (Spectrum B)...")
solver_2, _ = build_os_squire_solver(alpha=0.0, beta=1.0, Re=10000.0)
evals_2 = solver_2.eigenvalues[np.isfinite(solver_2.eigenvalues)]

print("Solving Case 3 (Eigenfunctions)...")
solver_3, z_grid = build_os_squire_solver(alpha=1.0, beta=1.0, Re=5000.0)
evals_3 = solver_3.eigenvalues

# Find the specific mathematical branches for Case 3 (Re=5000, a=1, b=1)
# 1. A-Branch (Wall Mode): The most unstable/least stable mode (Max Imaginary part)
idx_A = np.nanargmax(evals_3.imag)

# 2. P-Branch (Center Mode): Phase speed closest to centerline velocity (c_r = 1.0)
c_r_3 = evals_3.real
idx_P = np.nanargmin(np.abs(c_r_3 - 1.0))

# 3. S-Branch (Squire Mode): Characteristic vertical line at c_r approx 0.66 with deep damping
s_branch_mask = (c_r_3 > 0.6) & (c_r_3 < 0.7)
s_evals = evals_3[s_branch_mask]
# Pick a deeply damped one to show the rapid oscillations (e.g., c_i closest to -1.5)
target_s_val = s_evals[np.nanargmin(np.abs(s_evals.imag - (-1.5)))]
idx_S = np.where(evals_3 == target_s_val)[0][0]

branch_indices = {'A': idx_A, 'P': idx_P, 'S': idx_S}

# ==========================================
# 3. PLOT 1: THE SPECTRUMS (Fig 3.1)
# ==========================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

# Plot (a)
ax1.plot(c_1.real, c_1.imag, 'ko', markersize=4)
ax1.axhline(0, color='gray', linestyle='--', linewidth=1)
ax1.text(0.35, -0.3, 'A', fontsize=14)
ax1.text(0.85, -0.2, 'P', fontsize=14)
ax1.text(0.62, -0.65, 'S', fontsize=14)
ax1.set(xlabel=r'$c_r$', ylabel=r'$c_i$', xlim=(0, 1), ylim=(-1, 0.05), title='(a) Spectrum a=1, b=0')
ax1.fill_between([0, 1], 0, 0.05, color='lightgray', alpha=0.5)

# Plot (b)
ax2.plot(evals_2.real, evals_2.imag, 'ko', markersize=4)
ax2.axhline(0, color='gray', linestyle='--', linewidth=1)
ax2.set(xlabel=r'$\omega_r$', ylabel=r'$\omega_i$', xlim=(-0.5, 0.5), ylim=(-1, 0.05), title='(b) Spectrum a=0, b=1')
ax2.set_xticks([-0.5, 0, 0.5])
ax2.fill_between([-0.5, 0.5], 0, 0.05, color='lightgray', alpha=0.5)

plt.tight_layout()

# ==========================================
# 4. PLOT 2: THE EIGENFUNCTIONS (Fig 3.2)
# ==========================================
fig2, axes = plt.subplots(3, 2, figsize=(10, 12))
y = z_grid.flatten()

# Helper function to plot eigenvectors
def plot_eigenfunction(ax, y, field_data, title):
    # Normalize the field to a peak absolute value of 1 for visual comparison
    norm_field = field_data / np.max(np.abs(field_data))
    
    ax.plot(y, np.abs(norm_field), 'k-', linewidth=2.5, label='Magnitude')
    ax.plot(y, np.real(norm_field), 'k-', linewidth=0.8, label='Real')
    ax.plot(y, np.imag(norm_field), 'gray', linewidth=0.8, label='Imaginary')
    
    ax.set_xlim(-1, 1)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.set_xlabel('y')
    ax.set_title(title, loc='left', fontsize=12)

# Loop through the branches and plot
row = 0
for branch_name, idx in branch_indices.items():
    # Load the specific eigenvalue state into the solver
    solver_3.set_state(idx, solver_3.subproblems[0])
    
    # Extract fields
    v_field = solver_3.state['v']['g']
    eta_field = solver_3.state['eta']['g']
    
    # Left column: Normal Velocity (v)
    title_v = f"({chr(97 + row*2)}) {branch_name}-branch (v)"
    plot_eigenfunction(axes[row, 0], y, v_field, title_v)
    axes[row, 0].set_ylabel('v', rotation=0, labelpad=15)
    
    # Right column: Normal Vorticity (eta)
    title_eta = f"({chr(98 + row*2)}) {branch_name}-branch ($\eta$)"
    plot_eigenfunction(axes[row, 1], y, eta_field, title_eta)
    axes[row, 1].set_ylabel('$\eta$', rotation=0, labelpad=15)
    
    row += 1

plt.tight_layout()
plt.show()