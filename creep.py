import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import logging

logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1A. SOLVER FOR Pe = 0 (THERMAL SCALING)
# ==========================================
def solve_pe_zero(Nz, Ra, Pr=7.0, k=3.117, Lambda=1.0, S=10.0):
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis = d3.Chebyshev(zcoord, size=Nz, bounds=(0, 1))
    
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift = lambda A, n: d3.Lift(A, basis.derivative_basis(1), n)
    
    gamma2 = k**2
    d0 = Lambda

    w = dist.Field(name='w', bases=basis)
    theta_l = dist.Field(name='theta_l', bases=basis)
    theta_s = dist.Field(name='theta_s', bases=basis) 
    h = dist.Field(name='h')                          
    sigma = dist.Field(name='sigma')                  

    tau_w1, tau_w2, tau_w3, tau_w4 = (dist.Field(name=f'tau_w{i}') for i in range(1,5))
    tau_tl1, tau_tl2 = (dist.Field(name=f'tau_tl{i}') for i in range(1,3))
    tau_ts1, tau_ts2 = (dist.Field(name=f'tau_ts1'), dist.Field(name=f'tau_ts2'))

    problem = d3.EVP([w, theta_l, theta_s, h, tau_w1, tau_w2, tau_w3, tau_w4, 
                      tau_tl1, tau_tl2, tau_ts1, tau_ts2], eigenvalue=sigma, namespace=locals())

    problem.add_equation("dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w - gamma2 * Ra * theta_l - (sigma/Pr)*( dz(dz(w)) - gamma2*w ) + lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) = 0")
    problem.add_equation("dz(dz(theta_l)) - gamma2*theta_l + w - sigma*theta_l + lift(tau_tl1,-1) + lift(tau_tl2,-2) = 0")
    problem.add_equation("(1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s - sigma*theta_s + lift(tau_ts1,-1) + lift(tau_ts2,-2) = 0")
    problem.add_equation("-(1/S)*dz(theta_l)(z=1) + (1/(S*d0))*dz(theta_s)(z=0) - sigma*h = 0")

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) = 0") 
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=0) - h = 0")
    problem.add_equation("theta_s(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    evals = solver.eigenvalues
    return evals[np.isfinite(evals)]

# ==========================================
# 1B. SOLVER FOR Pe > 0 (ADVECTIVE SCALING)
# ==========================================
def solve_pe_positive(Nz, Ra, Pe, Pr=7.0, k=3.117, Lambda=1.0, S=10.0):
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis = d3.Chebyshev(zcoord, size=Nz, bounds=(0, 1))
    z = dist.local_grid(basis)
    
    U_base = dist.Field(name='U_base', bases=basis)
    U_base['g'] = 1 - z
    
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift = lambda A, n: d3.Lift(A, basis.derivative_basis(1), n)
    
    gamma2 = k**2
    d0 = Lambda

    w = dist.Field(name='w', bases=basis)
    theta_l = dist.Field(name='theta_l', bases=basis)
    theta_s = dist.Field(name='theta_s', bases=basis) 
    h = dist.Field(name='h')                          
    sigma = dist.Field(name='sigma')                  

    tau_w1, tau_w2, tau_w3, tau_w4 = (dist.Field(name=f'tau_w{i}') for i in range(1,5))
    tau_tl1, tau_tl2 = (dist.Field(name=f'tau_tl{i}') for i in range(1,3))
    tau_ts1, tau_ts2 = (dist.Field(name=f'tau_ts1'), dist.Field(name=f'tau_ts2'))

    problem = d3.EVP([w, theta_l, theta_s, h, tau_w1, tau_w2, tau_w3, tau_w4, 
                      tau_tl1, tau_tl2, tau_ts1, tau_ts2], eigenvalue=sigma, namespace=locals())

    problem.add_equation("Pr*( dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w ) - 1j*k*Pe*( U_base*(dz(dz(w)) - gamma2*w) ) - gamma2 * (Ra*Pr/Pe) * theta_l + 1j*sigma*( dz(dz(w)) - gamma2*w ) + lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) = 0")
    problem.add_equation("-Pe*w + (dz(dz(theta_l)) - gamma2*theta_l) - 1j*k*Pe*U_base*theta_l + 1j*sigma*theta_l + lift(tau_tl1,-1) + lift(tau_tl2,-2) = 0")
    problem.add_equation("(1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s + 1j*sigma*theta_s + lift(tau_ts1,-1) + lift(tau_ts2,-2) = 0")
    problem.add_equation("-(1/(Lambda*S))*dz(theta_l)(z=1) + (1/(Lambda*S))*(1/d0)*dz(theta_s)(z=0) + 1j*sigma*h = 0")

    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    problem.add_equation("w(z=1) = 0")
    problem.add_equation("dz(w)(z=1) + 1j*k*h = 0") 
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=0) - h = 0")
    problem.add_equation("theta_s(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    evals = solver.eigenvalues
    evals = evals[np.isfinite(evals)]
    return evals / (k * Pe) 

# ==========================================
# 2. FILTER & SETUP
# ==========================================
def filter_modes(c1, c2, tol=1e-5):
    c_clean = []
    for val in c1:
        if np.min(np.abs(c2 - val)) < tol:
            c_clean.append(val)
    return np.array(c_clean)

k_val = 3.117 
S_val = 10.0

Pe_list = [0.15, 0.5]
# Expanded Ra list to reach 100,000 at clean intervals
Ra_list = [0, 20000, 40000, 60000, 80000, 100000]

# ==========================================
# 3. THE SEQUENTIAL PLOTTING LOOP
# ==========================================
for Pe in Pe_list:
    print(f"\n==========================================")
    print(f"Generating Plot for Flow Speed: Pe = {Pe}")
    print(f"==========================================")
    
    fig, axes = plt.subplots(1, len(Ra_list), figsize=(28, 6))
    colors = cm.plasma(np.linspace(0, 1, len(Ra_list)))

    for j, Ra in enumerate(Ra_list):
        print(f"  -> Solving for Ra = {Ra}")
        ax = axes[j]
        
        if Pe == 0:
            c1 = solve_pe_zero(Nz=100, Ra=Ra, k=k_val, S=S_val)
            c2 = solve_pe_zero(Nz=120, Ra=Ra, k=k_val, S=S_val)
            c_clean = filter_modes(c1, c2)
            
            x_plot = np.imag(c_clean) 
            y_plot = np.real(c_clean) 
            
            # Expanded mask for extreme growth rates
            mask = (y_plot > -50.0) & (y_plot < 200.0) & (np.abs(x_plot) < 5.0)
            x_plot, y_plot = x_plot[mask], y_plot[mask]
            
            # Dynamic Y-scaling
            top_lim = max(10.0, np.max(y_plot) + 10.0) if len(y_plot) > 0 else 10.0
            ax.set_xlim(-2.0, 2.0)
            ax.set_ylim(-40.0, top_lim)
            ax.axhspan(0, top_lim, color='red', alpha=0.1)
            ax.set_xlabel('Oscillation Freq', fontsize=12)

        else:
            c1 = solve_pe_positive(Nz=128, Ra=Ra, Pe=Pe, k=k_val, S=S_val)
            c2 = solve_pe_positive(Nz=150, Ra=Ra, Pe=Pe, k=k_val, S=S_val)
            c_clean = filter_modes(c1, c2)
            
            x_plot = np.real(c_clean) 
            y_plot = np.imag(c_clean) 
            
            # Widened mask for massive growth rates
            mask = (x_plot > -5.0) & (x_plot < 5.0) & (y_plot > -50.0) & (y_plot < 200.0)
            x_plot, y_plot = x_plot[mask], y_plot[mask]
            
            # Dynamic Y-scaling to fit the highest peak automatically
            top_lim = max(5.0, np.max(y_plot) + 5.0) if len(y_plot) > 0 else 5.0
            ax.set_xlim(-2.0, 2.0)
            ax.set_ylim(-20.0, top_lim)
            ax.axvline(0.5, color='gray', linestyle=':', alpha=0.5)
            ax.axhspan(0, top_lim, color='red', alpha=0.1)
            ax.set_xlabel('Phase Speed ($c_r$)', fontsize=12)

        # Plot Data
        ax.plot(x_plot, y_plot, 'o', color=colors[j], markersize=6, markeredgecolor='black', markeredgewidth=0.8)
        
        if len(y_plot) > 0:
            max_idx = np.argmax(y_plot)
            max_x, max_y = x_plot[max_idx], y_plot[max_idx]
            
            ax.plot(max_x, max_y, '*', color='gold', markersize=14, markeredgecolor='black')
            text_color = 'darkred' if max_y > 0 else 'black'
            ax.annotate(f"{max_y:.4f}", xy=(max_x, max_y), xytext=(10, -5), 
                        textcoords='offset points', fontsize=11, fontweight='bold', color=text_color)

        ax.axhline(0, color='black', linewidth=1.5)
        ax.grid(True, linestyle=':', alpha=0.6)
        
        ax.set_title(f'Ra = {Ra:,}', fontsize=16, fontweight='bold')
        if j == 0: 
            ax.set_ylabel(f'Growth Rate\n(Pe = {Pe})', fontsize=14, fontweight='bold')

    fig.suptitle(f'Extreme Thermal Loading Analysis\nAdvective Scaling | $Pr=7, k={k_val}, S={S_val}, Pe={Pe}$', fontsize=20, fontweight='bold')
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    
    print(f">>> Displaying plot for Pe = {Pe}. Close the figure window to calculate the next Pe...")
    plt.show()