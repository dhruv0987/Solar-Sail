import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import odeint
import math

# Figure 1: Log-log plot of a_eff(r) vs. r for different beam quality factors
def plot_figure1():
    # Parameters
    r_au = np.logspace(0, 2, 100)  # r from 1 to 100 AU
    r_m = r_au * 1.496e11  # Convert to meters
    
    # Nominal a_eff = K / r^2, where initial a=0.0082 m/s^2 at r=1 AU
    K = 0.0082 * (1.496e11)**2
    a_nom = K / r_m**2
    
    # ±20% phasing error: scale K by 0.8 and 1.2
    a_low = 0.8 * K / r_m**2
    a_high = 1.2 * K / r_m**2
    
    # 1/r^2 envelope (dashed)
    plt.figure(figsize=(8, 6))
    plt.loglog(r_au, a_nom, 'b-', label='Nominal')
    plt.loglog(r_au, a_low, 'r--', label='-20% Phasing Error')
    plt.loglog(r_au, a_high, 'g--', label='+20% Phasing Error')
    plt.loglog(r_au, K / r_m**2, 'k:', label='1/r² Decay Envelope')
    
    plt.xlabel('r (AU)')
    plt.ylabel('a_eff (m/s²)')
    plt.title('Log-log plot of a_eff(r) vs. r for different beam quality factors')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('figure1.png')
    plt.show()

# Figure 2: 3D Trajectory plot in orbital frame, spiral to Mars, color-coded by |a|
def plot_figure2():
    # Simplified spiral trajectory: parametric equations for heliocentric spiral
    theta = np.linspace(0, 10*np.pi, 1000)  # Spiral out over angle
    r_spiral = 1 + 0.75 * (theta / (10*np.pi))  # From 1 to 1.75 AU (Earth to Mars approx)
    
    # Convert to Cartesian (ecliptic plane, ignore inclination for simplicity)
    x = r_spiral * np.cos(theta)
    y = r_spiral * np.sin(theta)
    z = np.zeros_like(x)  # Planar for demo
    
    # Acceleration magnitude |a| ~ 1/r^2 decay
    a_mag = 0.0082 / r_spiral**2
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(x, y, z, c=a_mag, cmap='viridis', s=10)
    
    # Mars position approx at end
    ax.scatter(1.52, 0, 0, color='red', s=100, label='Mars')
    ax.scatter(1, 0, 0, color='blue', s=100, label='Earth Start')
    
    ax.set_xlabel('X (AU)')
    ax.set_ylabel('Y (AU)')
    ax.set_zlabel('Z (AU)')
    ax.set_title('3D Spiral Trajectory to Mars (color-coded by |a|)')
    plt.colorbar(scatter, label='|a| (m/s²)')
    ax.legend()
    plt.savefig('figure2.png')
    plt.show()

# Figure 3: Temperature vs. time for baseline CP1 and Ag/ZnS
def plot_figure3():
    # Time array (days to seconds)
    t_days = np.linspace(0, 300, 1000)
    t_sec = t_days * 86400
    
    # Approximate T(t): initial rise then decay with flux ~1/r^2, r~t^{2/3} for low thrust
    # Simplified: T_eq ~ (flux)^{1/4} ~ (1/r^2)^{1/4} ~ t^{-1/6}
    # Baseline CP1: eta=0.9, eps=0.8, initial T~741K
    T_baseline = 741 * (1 + 0.1 * np.exp(-t_sec/3600)) * (1 + t_sec/(300*86400))**(-1/6)
    T_baseline = np.clip(T_baseline, 300, 741)
    
    # Ag/ZnS: eta=0.95, eps=0.9, lower absorptance -> T~605K
    T_agzns = 605 * (1 + 0.05 * np.exp(-t_sec/3600)) * (1 + t_sec/(300*86400))**(-1/6)
    T_agzns = np.clip(T_agzns, 300, 605)
    
    plt.figure(figsize=(8, 6))
    plt.plot(t_days, T_baseline, 'r-', label='Baseline CP1')
    plt.plot(t_days, T_agzns, 'g-', label='Ag/ZnS Coating')
    plt.xlabel('Time (days)')
    plt.ylabel('Temperature (K)')
    plt.title('Temperature vs. Time from Thermal Simulation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('figure3.png')
    plt.show()

# Appendix: Full 3D Python Integrator Example
def optimal_tilt(r, v, target_pos):
    # r, v are vectors; target_pos is Mars position vector
    r_mag = np.linalg.norm(r)
    v_r = np.dot(v, r) / r_mag  # Radial velocity
    v_theta_mag = np.linalg.norm(np.cross(r, v)) / r_mag  # Tangential speed
    
    # Simplified in-plane tilt for Hohmann-like spiral
    alpha = np.arctan2(v_theta_mag, v_r) - np.pi / 2
    
    # Out-of-plane gamma for plane change (Mars i=1.85 deg)
    i_target = 1.85 * np.pi / 180
    # Simplified: assume omega alignment
    omega = np.arctan2(r[1], r[0])  # Argument of periapsis approx
    omega_target = np.arctan2(target_pos[1], target_pos[0])
    sin_gamma = np.sin(i_target) * np.sin(omega - omega_target)
    gamma = np.arcsin(np.clip(sin_gamma, -1, 1))
    
    return alpha, gamma

def dynamics(state, t, mu=1.327e20, a0=0.0082, beta=1.38):
    # state = [x,y,z,vx,vy,vz]
    pos = state[:3]
    vel = state[3:]
    r = np.linalg.norm(pos)
    
    # Solar gravity
    grav = -mu * pos / r**3
    
    # Sail acceleration direction: radial with tilt
    r_hat = pos / r
    # Simplified: assume planar, compute theta components
    # For full 3D, need full basis; here approx radial for demo
    a_sail_mag = a0 * (1 / r**2) * beta  # Adjusted for lightness
    a_sail = a_sail_mag * r_hat  # Pure radial for simplicity
    
    # Total accel
    accel = grav + a_sail
    
    return np.concatenate((vel, accel))

def integrate_trajectory():
    # Initial conditions: Earth at 1 AU, circular orbit
    r0 = np.array([1.496e11, 0, 0])
    v0 = np.array([0, np.sqrt(1.327e20 / 1.496e11), 0])  # Circular vel ~29.78 km/s
    state0 = np.concatenate((r0, v0))
    
    # Time span: 300 days
    t_span = np.linspace(0, 300*86400, 10000)
    

# Run plots
plot_figure1()
plot_figure2()
plot_figure3()
