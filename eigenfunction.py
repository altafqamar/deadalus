import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging

# Suppress terminal clutter
logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

def get_1d_eigenvectors(Nz, Ra, Pe, k, Pr=7.0, Lambda=0.2, S=7.0, flow_type='couette'):
    """
    Builds the matrix, solves it, and extracts the 1D physical shapes 
    of the most unstable convection mode.
    """
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis = d3.Chebyshev(zcoord, size=Nz, bounds=(0, 1))
    z = dist.local_grid(basis)
    
    # Background Wind
    U_base = dist.Field(name='U_base', bases=basis)
    if flow_type == 'couette':
        U_base['g'] = 1 - z 
    elif flow_type == 'poiseuille':
        U_base['g'] = 4 * z * (1 - z)
    else:
        U_base['g'] = 0 * z
        
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_basis = basis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, lift_basis, n)
    
    gamma2 = k**2
    d0 = Lambda

    # Perturbation Variables
    w, theta_l, theta_s, h, sigma = (dist.Field(name=n, bases=basis if n!='h' and n!='sigma' else None) 
                                     for n in ['w', 'theta_l', 'theta_s', 'h', 'sigma'])
    tau_w1, tau_w2, tau_w3, tau_w4 = (dist.Field(name=f'tau_w{i}') for i in range(1,5))
    tau_tl1, tau_tl2 = (dist.Field(name=f'tau_tl{i}') for i in range(1,3))
    tau_ts1, tau_ts2 = (dist.Field(name=f'tau_ts1'), dist.Field(name=f'tau_ts2'))

    problem = d3.EVP([w, theta_l, theta_s, h, tau_w1, tau_w2, tau_w3, tau_w4, 
                      tau_tl1, tau_tl2, tau_ts1, tau_ts2], eigenvalue=sigma, namespace=locals())

    problem.add_equation("dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w - gamma2 * Ra * theta_l - (sigma/Pr)*( dz(dz(w)) - gamma2*w ) - (1j*k*Pe/Pr)*( U_base*(dz(dz(w)) - gamma2*w) - dz(dz(U_base))*w ) + lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) = 0")
    problem.add_equation("dz(dz(theta_l)) - gamma2*theta_l + w - sigma*theta_l - 1j*k*Pe*U_base*theta_l + lift(tau_tl1,-1) + lift(tau_tl2,-2) = 0")
    problem.add_equation("(1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s - sigma*theta_s + lift(tau_ts1,-1) + lift(tau_ts2,-2) = 0")
    
    problem.add_equation("-(1/S)*dz(theta_l)(z=1) + (1/(S*d0))*dz(theta_s)(z=0) - sigma*h = 0")
    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) + 1j*k*Pe*dz(U_base)(z=1)*h = 0") 
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=0) - h = 0")
    problem.add_equation("theta_s(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    
    # Find the most unstable mode
    c = solver.eigenvalues
    mask = (np.real(c) < 50.0) & (np.abs(np.imag(c)) < 10.0)
    valid_modes = c[mask]
    max_idx = np.where(c == valid_modes[np.argmax(np.real(valid_modes))])[0][0]
    
    # Command the matrix to populate the fields with THIS specific mode's shape
    solver.set_state(max_idx)
    
    return theta_l['g'], theta_s['g'], w['g'], z.flatten()

def plot_2d_rolls():
    # --- 1. PARAMETERS ---
    Ra = 1980
    Pe = 10.0
    k = 2.808
    d0 = 0.2
    flow_type = 'couette'
    
    # --- 2. GET 1D DATA ---
    theta_l, theta_s, w, z_arr = get_1d_eigenvectors(Nz=80, Ra=Ra, Pe=Pe, k=k, Lambda=d0, flow_type=flow_type)
    
    # Calculate Streamfunction (Psi) from vertical velocity (w)
    psi = w / (1j * k)
    
    # Normalize the visual data
    theta_max = np.max(np.abs(theta_l))
    theta_l = theta_l / theta_max
    theta_s = theta_s / theta_max
    psi = psi / np.max(np.abs(psi))

    # --- 3. RECONSTRUCT THE 2D DOMAIN ---
    wavelength = 2 * np.pi / k
    x = np.linspace(0, wavelength, 100)
    y_liq = z_arr
    y_sol = 1.0 + (z_arr * d0) 
    
    # Mathematical Expansion: Real[ 1D_Eigenvector * e^(i*k*x) ]
    T_l_2d = np.real(theta_l[:, None] * np.exp(1j * k * x[None, :]))
    T_s_2d = np.real(theta_s[:, None] * np.exp(1j * k * x[None, :]))
    Psi_2d = np.real(psi[:, None] * np.exp(1j * k * x[None, :]))

    # --- 4. DRAW PLOTS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # Isotherms
    ax1.contour(x / wavelength, y_liq, T_l_2d, levels=15, linewidths=1.5, cmap='viridis', alpha=0.8)
    ax1.contour(x / wavelength, y_sol, T_s_2d, levels=15, linewidths=1.5, cmap='viridis', alpha=0.3)
    ax1.axhline(1.0, color='red', linestyle='--', linewidth=2, label='Solid-Liquid Interface')
    ax1.set_title(r'Isotherms $\theta(x,y)$', fontsize=16)
    ax1.set_xlabel(r'$x / \lambda$', fontsize=14)
    ax1.set_ylabel(r'$y$', fontsize=14)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1 + d0)
    
    # Streamlines
    ax2.contour(x / wavelength, y_liq, Psi_2d, levels=15, linewidths=1.5, cmap='plasma', alpha=0.8)
    ax2.axhline(1.0, color='red', linestyle='--', linewidth=2)
    ax2.set_title(r'Streamlines $\psi(x,y)$ (Convection Rolls)', fontsize=16)
    ax2.set_xlabel(r'$x / \lambda$', fontsize=14)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1 + d0)
    
    plt.suptitle(f'Eigenstructures ({flow_type.capitalize()} Shear)\n$\\Lambda={d0}, Pe={Pe}, Ra={Ra}, \gamma={k}$', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    plot_2d_rolls()