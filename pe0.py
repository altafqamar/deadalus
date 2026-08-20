import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)
logging.getLogger('d3').setLevel(logging.WARNING)

# ==========================================
# 1. CORE UNIFIED SOLVER (THERMAL SCALING)
# ==========================================
def solve_unified_spectrum(Nz, Ra, Pe, k, Pr=7.0, Lambda=0.1, S=10.0):
    zcoord = d3.Coordinate('z')
    dist = d3.Distributor(zcoord, dtype=np.complex128)
    basis = d3.Chebyshev(zcoord, size=Nz, bounds=(0, 1))
    z = dist.local_grid(basis)
    
    U_base = dist.Field(name='U_base', bases=basis)
    U_base['g'] = 1 - z
    
    dz = lambda A: d3.Differentiate(A, zcoord)
    lift_basis = basis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, lift_basis, n)
    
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
                      tau_tl1, tau_tl2, tau_ts1, tau_ts2], 
                      eigenvalue=sigma, namespace=locals())

    # 1. Unified Momentum
    problem.add_equation(
        "dz(dz(dz(dz(w)))) - 2*gamma2*dz(dz(w)) + gamma2**2 * w "
        "- gamma2 * Ra * theta_l "
        "- (sigma/Pr)*( dz(dz(w)) - gamma2*w ) "
        "- (1j*k*Pe/Pr)*U_base*( dz(dz(w)) - gamma2*w ) "
        "+ lift(tau_w1,-1) + lift(tau_w2,-2) + lift(tau_w3,-3) + lift(tau_w4,-4) = 0"
    )
    # 2. Unified Liquid Energy
    problem.add_equation(
        "dz(dz(theta_l)) - gamma2*theta_l + w - sigma*theta_l "
        "- 1j*k*Pe*U_base*theta_l "
        "+ lift(tau_tl1,-1) + lift(tau_tl2,-2) = 0"
    )
    # 3. Unified Solid Energy
    problem.add_equation(
        "(1/d0**2)*dz(dz(theta_s)) - gamma2*theta_s - sigma*theta_s "
        "+ lift(tau_ts1,-1) + lift(tau_ts2,-2) = 0"
    )
    # 4. Phase Boundary Stefan Condition
    problem.add_equation(
        "-(1/S)*dz(theta_l)(z=1) + (1/(S*d0))*dz(theta_s)(z=0) - sigma*h = 0"
    )

    # Boundary Conditions
    problem.add_equation("w(z=0) = 0")
    problem.add_equation("dz(w)(z=0) = 0")
    problem.add_equation("theta_l(z=0) = 0")
    
    problem.add_equation("w(z=1) = 0")
    # Kinematic Boundary natively scales with Pe
    problem.add_equation("dz(w)(z=1) + 1j*k*Pe*h = 0") 
    problem.add_equation("theta_l(z=1) - h = 0")
    problem.add_equation("theta_s(z=0) - h = 0")
    problem.add_equation("theta_s(z=1) = 0")

    solver = problem.build_solver()
    solver.solve_dense(solver.subproblems[0])
    return solver.eigenvalues

def filter_modes(c1, c2, tol=1e-5):
    c_clean = []
    for val in c1:
        if np.min(np.abs(c2 - val)) < tol:
            c_clean.append(val)
    return np.array(c_clean)

# ==========================================
# 2. DYNAMIC STANDARD FORMAT PLOTTING
# ==========================================
if __name__ == '__main__':
    # Validated Paper Parameters
    k_val = 3.021  
    S_val = 10.0
    Lambda_val = 0.1 
    
    # Adding the critical threshold Pe = 0.22
    Pe_list = [0.15, 0.22, 0.5]
    
    # Adjusted Ra_list to directly observe the Ra=1700 benchmark point
    Ra_list = [0, 1000, 1500, 1700, 2000, 2500]

    for Pe in Pe_list:
        print(f"\n==========================================")
        print(f"Generating Plot for Flow Speed: Pe = {Pe}")
        print(f"==========================================")
        
        fig, axes = plt.subplots(1, 6, figsize=(26, 7))
        plt.subplots_adjust(wspace=0.15, top=0.85)

        for j, Ra in enumerate(Ra_list):
            print(f"  -> Solving for Ra = {Ra}")
            ax = axes[j]
            
            c1 = solve_unified_spectrum(Nz=100, Ra=Ra, Pe=Pe, k=k_val, Lambda=Lambda_val, S=S_val)
            c2 = solve_unified_spectrum(Nz=120, Ra=Ra, Pe=Pe, k=k_val, Lambda=Lambda_val, S=S_val)
            c_clean = filter_modes(c1, c2)
            
            sigma_r = np.real(c_clean)
            sigma_i = np.imag(c_clean)
            
            # Map thermal modes to Advective variables
            c_r = -sigma_i / (k_val * Pe)
            c_i =  sigma_r / (k_val * Pe)
            
            # MASSIVELY expanded viewing mask to catch extreme positive instabilities
            mask = (c_r > -5.0) & (c_r < 5.0) & (c_i > -50.0) & (c_i < 2000.0)
            x_plot, y_plot = c_r[mask], c_i[mask]
            
            ax.plot(x_plot, y_plot, 'o', color='lightblue', markeredgecolor='black', markersize=4, alpha=0.6, zorder=2)
            
            top_lim = 5.0 # Default upper boundary
            
            if len(y_plot) > 0:
                max_idx = np.argmax(y_plot)
                max_x, max_y = x_plot[max_idx], y_plot[max_idx]
                
                # Dynamic Y-Axis Scaling: If the node blows past 5.0, stretch the graph up to fit it
                if max_y > 0:
                    top_lim = max(5.0, max_y * 1.2) 
                
                ax.plot(max_x, max_y, '*', markerfacecolor='gold', markeredgecolor='black', markersize=18, zorder=4)
                
                text_color = 'darkred' if max_y > 0 else 'black'
                ax.annotate(f"{max_y:.2f}", xy=(max_x, max_y), xytext=(12, 2), 
                            textcoords='offset points', fontsize=11, fontweight='bold', color=text_color, zorder=5)

            # Apply limits dynamically
            ax.set_ylim(-20, top_lim)
            ax.set_xlim(-2, 2)
            
            ax.axhline(0, color='black', linewidth=1.5, zorder=1)
            ax.axhspan(0, top_lim, color='#ffe6e6', zorder=0) 
            
            ax.grid(True, linestyle=':', alpha=0.6)
            
            ax.set_title(f'Ra = {Ra}', fontsize=16, fontweight='bold')
            ax.set_xlabel('Phase Speed ($c_r$)', fontsize=12)
            
            if j == 0:
                ax.set_ylabel(f'Growth Rate ($c_i$)\n(Pe = {Pe})', fontsize=14, fontweight='bold')
                
        fig.suptitle(f'Thermo-Hydrodynamic Stability Mapping (Creeping Flow)\nAdvective Scaling | $Pr=7, k={k_val}, S={S_val}, d_0={Lambda_val}, Pe={Pe}$', 
                     fontsize=20, fontweight='bold')
        
        print(f">>> Displaying plot for Pe = {Pe}. Close the window to continue...")
        plt.show()