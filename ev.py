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
    """
    Solves the coupled 3D Orr-Sommerfeld and Squire equations.
    Returns: solver, z_grid, v_field_object, eta_field_object
    """
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    zbasis = d3.ChebyshevT(zcoord, size=N, bounds=(-1, 1))

    omega = dist.Field(name='omega')

    v     = dist.Field(name='v', bases=zbasis)
    v_z   = dist.Field(name='v_z', bases=zbasis)
    v_zz  = dist.Field(name='v_zz', bases=zbasis)
    v_zzz = dist.Field(name='v_zzz', bases=zbasis)
    
    eta   = dist.Field(name='eta', bases=zbasis)
    eta_z = dist.Field(name='eta_z', bases=zbasis)

    tau_1 = dist.Field(name='tau_1')
    tau_2 = dist.Field(name='tau_2')
    tau_3 = dist.Field(name='tau_3')
    tau_4 = dist.Field(name='tau_4')
    tau_5 = dist.Field(name='tau_5')
    tau_6 = dist.Field(name='tau_6')

    z = dist.local_grid(zbasis)
    U = dist.Field(name='U', bases=zbasis)
    U['g'] = 1 - z**2
    U_z = dist.Field(name='U_z', bases=zbasis)
    U_z['g'] = -2.0 * z
    U_zz = dist.Field(name='U_zz', bases=zbasis)
    U_zz['g'] = -2.0

    k2 = alpha**2 + beta**2

    dz = lambda A: d3.Differentiate(A, zcoord)
    lift = lambda A: d3.Lift(A, zbasis, -1)

    problem = d3.EVP(
        [v, v_z, v_zz, v_zzz, eta, eta_z, tau_1, tau_2, tau_3, tau_4, tau_5, tau_6], 
        eigenvalue=omega, 
        namespace=locals()
    )

    problem.add_equation("dz(v) - v_z + lift(tau_1) = 0")
    problem.add_equation("dz(v_z) - v_zz + lift(tau_2) = 0")
    problem.add_equation("dz(v_zz) - v_zzz + lift(tau_3) = 0")
    problem.add_equation("dz(eta) - eta_z + lift(tau_5) = 0")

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

    problem.add_equation("v(z='left') = 0")
    problem.add_equation("v_z(z='left') = 0")
    problem.add_equation("eta(z='left') = 0")
    
    problem.add_equation("v(z='right') = 0")
    problem.add_equation("v_z(z='right') = 0")
    problem.add_equation("eta(z='right') = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    return solver, z, v, eta

# ==========================================
# 2. COMPUTE DATA & APPLY PHYSICAL FILTER
# ==========================================
print("Calculating Spectrum A (Re=10000, a=1, b=0)...")
solver_1, _, _, _ = build_os_squire_solver(alpha=1.0, beta=0.0, Re=10000.0)
evals_1 = solver_1.eigenvalues[np.isfinite(solver_1.eigenvalues)]
c_1 = evals_1 / 1.0  

print("Calculating Spectrum B (Re=10000, a=0, b=1)...")
solver_2, _, _, _ = build_os_squire_solver(alpha=0.0, beta=1.0, Re=10000.0)
evals_2 = solver_2.eigenvalues[np.isfinite(solver_2.eigenvalues)]

print("Calculating Eigenfunctions (Re=5000, a=1, b=1)...")
solver_3, z_grid, v_obj_3, eta_obj_3 = build_os_squire_solver(alpha=1.0, beta=1.0, Re=5000.0)
evals_3 = solver_3.eigenvalues

# --- THE PHYSICAL FILTER ---
# We will loop through every eigenvalue and check if it is a true Orr-Sommerfeld mode
# by ensuring the vertical velocity 'v' is physically present (not zero).
valid_os_indices = []
valid_os_evals = []

for idx, val in enumerate(evals_3):
    if not np.isfinite(val):
        continue
    
    # Load the wave state
    solver_3.set_state(idx, solver_3.subsystems[0])
    
    # If the maximum absolute velocity is greater than numerical noise, keep it!
    if np.max(np.abs(v_obj_3['g'])) > 1e-8:
        valid_os_indices.append(idx)
        valid_os_evals.append(val)

valid_os_evals = np.array(valid_os_evals)
c_r_valid = valid_os_evals.real / 1.0 

# --- FIND THE BRANCHES (Only from valid OS modes) ---
# 1. A-Branch: Max Imaginary part
local_idx_A = np.nanargmax(valid_os_evals.imag)
idx_A = valid_os_indices[local_idx_A]

# 2. P-Branch: Phase speed closest to 1.0
local_idx_P = np.nanargmin(np.abs(c_r_valid - 1.0))
idx_P = valid_os_indices[local_idx_P]

# 3. S-Branch: Deeply damped mode near c_r = 0.66
# Filter out modes between 0.5 and 0.8 to find the S-branch drop
s_mask = (c_r_valid > 0.5) & (c_r_valid < 0.8)
s_evals = valid_os_evals[s_mask]
s_local_indices = np.where(s_mask)[0]

# Pick a deeply damped one (imaginary part roughly around -1.0 to -1.5)
target_s_idx = np.nanargmin(np.abs(s_evals.imag - (-1.0)))
idx_S = valid_os_indices[s_local_indices[target_s_idx]]

branch_indices = {'A': idx_A, 'P': idx_P, 'S': idx_S}

# ==========================================
# 3. PLOT 1: THE SPECTRUMS (Fig 3.1)
# ==========================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

ax1.plot(c_1.real, c_1.imag, 'ko', markersize=4)
ax1.axhline(0, color='gray', linestyle='--', linewidth=1)
ax1.text(0.35, -0.3, 'A', fontsize=14)
ax1.text(0.85, -0.2, 'P', fontsize=14)
ax1.text(0.62, -0.65, 'S', fontsize=14)
ax1.set(xlabel=r'$c_r$', ylabel=r'$c_i$', xlim=(0, 1), ylim=(-1, 0.05), title='(a) Spectrum a=1, b=0')
ax1.fill_between([0, 1], 0, 0.05, color='lightgray', alpha=0.5)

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

def plot_eigenfunction(ax, y, field_data, title):
    # Safe normalization to perfectly match textbook proportions
    max_val = np.max(np.abs(field_data))
    norm_field = field_data / max_val if max_val > 0 else field_data
        
    ax.plot(y, np.abs(norm_field), 'k-', linewidth=2.5, label='Magnitude')
    ax.plot(y, np.real(norm_field), 'k-', linewidth=0.8, label='Real')
    ax.plot(y, np.imag(norm_field), 'gray', linewidth=0.8, label='Imaginary')
    
    ax.set_xlim(-1, 1)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.set_xlabel('y')
    ax.set_title(title, loc='left', fontsize=12)

row = 0
for branch_name, idx in branch_indices.items():
    
    solver_3.set_state(idx, solver_3.subsystems[0])
    
    v_field = v_obj_3['g']
    eta_field = eta_obj_3['g']
    
    title_v = f"({chr(97 + row*2)}) {branch_name}-branch (v)"
    plot_eigenfunction(axes[row, 0], y, v_field, title_v)
    axes[row, 0].set_ylabel('v', rotation=0, labelpad=15)
    
    title_eta = f"({chr(98 + row*2)}) {branch_name}-branch ($\eta$)"
    plot_eigenfunction(axes[row, 1], y, eta_field, title_eta)
    axes[row, 1].set_ylabel(r'$\eta$', rotation=0, labelpad=15)
    
    row += 1

plt.tight_layout()
print("Computations complete. Generating plots...")
plt.show()