import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging
import warnings

# Suppress excessive logging and warnings
logging.getLogger('dedalus').setLevel(logging.WARNING)
warnings.filterwarnings("ignore")

# ==========================================
# 1. THE 3D SOLVER (OS + SQUIRE)
# ==========================================
def build_3d_os_squire(alpha, beta, Re, N=128):
    """High-fidelity 3D solver to extract A, P, and S branch eigenfunctions."""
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

    tau_1, tau_2, tau_3, tau_4, tau_5, tau_6 = [dist.Field(name=f'tau_{i}') for i in range(1, 7)]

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

    problem = d3.EVP([v, v_z, v_zz, v_zzz, eta, eta_z, tau_1, tau_2, tau_3, tau_4, tau_5, tau_6], 
                     eigenvalue=omega, namespace=locals())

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

    for f in ['v', 'v_z', 'eta']:
        problem.add_equation(f"{f}(z='left') = 0")
        problem.add_equation(f"{f}(z='right') = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    return solver, z, v

# ==========================================
# 2. CALCULATE SPECTRUM & EXTRACT MODES
# ==========================================
Re_target = 5000.0
alpha_target = 1.0
beta_target = 1.0

print(f"Calculating 3D Spectrum (Re={Re_target}, alpha={alpha_target}, beta={beta_target})...")

solver_3d, z_grid, v_obj = build_3d_os_squire(alpha_target, beta_target, Re_target, N=128)
evals = solver_3d.eigenvalues

# Physical Filter: Remove ghosts and Pure Squire modes
valid_idx = []
valid_evals = []
for idx, val in enumerate(evals):
    if not np.isfinite(val): continue
    solver_3d.set_state(idx, solver_3d.subsystems[0])
    # Keep only modes where normal velocity (v) physically exists
    if np.max(np.abs(v_obj['g'])) > 1e-8:
        valid_idx.append(idx)
        valid_evals.append(val)

valid_evals = np.array(valid_evals)
c_r_valid = valid_evals.real / alpha_target 

# Locate the 3 specific branches
idx_A = valid_idx[np.nanargmax(valid_evals.imag)] # Least stable
idx_P = valid_idx[np.nanargmin(np.abs(c_r_valid - 1.0))] # Center mode

# S-Branch: Deeply damped mode around c_r = 0.6 to 0.7
s_mask = (c_r_valid > 0.5) & (c_r_valid < 0.8)
s_evals = valid_evals[s_mask]
s_indices_local = np.where(s_mask)[0]
idx_S = valid_idx[s_indices_local[np.nanargmin(np.abs(s_evals.imag - (-0.6)))]]

markers = {
    'A-Branch': {'idx': idx_A, 'color': 'red', 'marker': 'o'},
    'P-Branch': {'idx': idx_P, 'color': 'blue', 'marker': 's'},
    'S-Branch': {'idx': idx_S, 'color': 'green', 'marker': '^'}
}

# ==========================================
# 3. PLOTTING
# ==========================================
fig = plt.figure(figsize=(14, 8))

# --- Top Plot: The Spectrum ---
ax1 = plt.subplot2grid((2, 3), (0, 0), colspan=3)
c_all = valid_evals / alpha_target
ax1.plot(c_all.real, c_all.imag, 'k.', markersize=4, alpha=0.5, label='Stable Modes')
ax1.axhline(0, color='gray', linestyle='--', linewidth=1)

# Drop the colored markers on the spectrum
for name, data in markers.items():
    val = solver_3d.eigenvalues[data['idx']] / alpha_target
    ax1.plot(val.real, val.imag, marker=data['marker'], color=data['color'], 
             markersize=10, linestyle='None', label=name)

ax1.set(xlabel=r'Phase Speed ($c_r$)', ylabel=r'Growth Rate ($c_i$)', 
        title=f'3D Spectrum with Marked Branches ($Re={int(Re_target)}, \\alpha={alpha_target}, \\beta={beta_target}$)', 
        xlim=(0, 1), ylim=(-1, 0.05))
ax1.fill_between([0, 1], 0, 0.05, color='lightgray', alpha=0.3)
ax1.legend(loc='lower left')

# --- Bottom Plots: The Eigenfunctions (1x3 Grid) ---
y = z_grid.flatten()
plot_order = ['A-Branch', 'P-Branch', 'S-Branch']

for i, name in enumerate(plot_order):
    ax = plt.subplot2grid((2, 3), (1, i))
    data = markers[name]
    
    # Extract wave
    solver_3d.set_state(data['idx'], solver_3d.subsystems[0])
    omega_val = solver_3d.eigenvalues[data['idx']]
    c_val = omega_val / alpha_target
    v_field = v_obj['g']
    
    # Normalize to a maximum height of 1
    max_val = np.max(np.abs(v_field))
    norm_field = v_field / max_val if max_val > 0 else v_field
    
    ax.plot(y, np.abs(norm_field), color=data['color'], linewidth=2.5, label='Magnitude')
    ax.plot(y, np.real(norm_field), 'k-', linewidth=0.8, alpha=0.7, label='Real')
    ax.plot(y, np.imag(norm_field), 'gray', linewidth=0.8, alpha=0.7, label='Imaginary')
    
    ax.set_xlim(-1, 1)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.set_xlabel('y (Channel Height)')
    if i == 0: ax.set_ylabel('Normal Velocity ($v$)', rotation=90)
    
    ax.set_title(f"{name}\n$c = {c_val.real:.4f} + {c_val.imag:.4f}i$", 
                 color=data['color'], fontweight='bold', fontsize=11)
    
    if i == 0: ax.legend(loc='upper right', fontsize=9)

plt.tight_layout()
print("Computations complete. Generating plots...")
plt.show()