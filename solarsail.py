import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import minimize_scalar  # For simple optimal control approximation

# Constants (from paper)
MU_SUN = 1.327e20  # m^3/s^2 (solar gravitational parameter)
AU = 1.496e11      # meters per AU
I0 = 1366          # W/m^2 (solar constant at 1 AU)
C_LIGHT = 3e8      # m/s
ETA = 0.95         # reflectivity (Ag/ZnS)
A_SAIL = 1000      # m^2
M_TOTAL = 200      # kg
K_CONC = 4.2e22    # m^2 (from beam derivation, K = Ac / (pi * theta^2))
D0 = 0.1 * AU      # initial distance (m)
A0 = 0.0082        # initial acceleration (m/s^2)
BETA = 1.38        # lightness number

def concentration_ratio(d):
    """k(d) = K / d^2, with decay"""
    return K_CONC / d**2

def sail_acceleration_mag(r):
    """a(r) = (2 * ETA * k(r) * I0 * A_SAIL) / (C_LIGHT * M_TOTAL), scaled for 1/r^2 to keep beta constant"""
    d = r - AU + D0  # approximate distance from focuser
    k = concentration_ratio(d)
    return (2 * ETA * k * I0 * A_SAIL) / (C_LIGHT * M_TOTAL)

def optimal_tilt_alpha(t, r, v, target_r=1.52 * AU):
    """
    Approximate optimal in-plane tilt alpha(t) using a simple heuristic for minimum-time transfer.
    For full Pontryagin, this would solve the primer vector equation; here, use constant ~25° for demo,
    adjusted slightly by current r to target (reduced from 35° to slow radial growth).
    """
    # Simple constant for Hohmann-like spiral (efficient for low-thrust)
    alpha_base = np.deg2rad(25)  # radians, ~25° from radial (balanced tangential)
    
    # Minor time-dependence: decrease tilt as approaching target to circularize
    progress = (r - AU) / (target_r - AU)
    alpha = alpha_base * (1 - 0.3 * progress)  # Taper to ~17.5° near end
    
    return np.clip(alpha, 0, np.pi/2)

def optimal_tilt_gamma(t, r_vec, v_vec, target_inc=1.85 * np.pi / 180):
    """
    Out-of-plane tilt gamma(t) for plane change (Mars inclination 1.85°).
    Simplified: proportional to remaining inclination error.
    """
    # Current inclination from angular momentum
    h_vec = np.cross(r_vec, v_vec)
    h_mag = np.linalg.norm(h_vec)
    if h_mag == 0:
        return 0
    inc_current = np.arccos(np.dot(h_vec, np.array([0, 0, 1])) / h_mag)  # Assume z-normal ecliptic
    
    # Linear interpolation to target inc over time (heuristic)
    total_time = 300 * 86400  # 300 days in seconds
    remaining_inc = target_inc - inc_current
    gamma = np.arcsin(remaining_inc * (total_time - t) / total_time * 0.5)  # Scaled for small angle
    
    return np.clip(gamma, -np.pi/4, np.pi/4)

def dynamics(state, t):
    """
    Full 3D equations of motion:
    d²r/dt² = -μ/r³ * r + a_sail * (cosα r_hat + sinα cosγ θ_hat + sinα sinγ φ_hat)
    State: [x, y, z, vx, vy, vz]
    """
    pos = state[:3]
    vel = state[3:]
    r = np.linalg.norm(pos)
    r_hat = pos / r
    
    # Solar gravity
    grav = -MU_SUN * r_hat / r**2
    
    # Sail acceleration magnitude (with decay for constant beta)
    a_mag = sail_acceleration_mag(r)
    
    # Optimal tilts
    alpha = optimal_tilt_alpha(t, r, vel)
    gamma = optimal_tilt_gamma(t, pos, vel)
    
    # Unit vectors: θ_hat (tangential in orbital plane), φ_hat (normal)
    if np.linalg.norm(vel) > 1e-6:  # Avoid div by zero
        h_vec = np.cross(pos, vel)
        h_hat = h_vec / np.linalg.norm(h_vec)
        theta_hat = np.cross(h_hat, r_hat)
        phi_hat = np.cross(r_hat, theta_hat)
    else:
        # Fallback: assume xy-plane
        theta_hat = np.array([-pos[1], pos[0], 0.0]) / r
        phi_hat = np.array([0.0, 0.0, 1.0])
    
    # Normalize
    theta_hat /= np.linalg.norm(theta_hat)
    phi_hat /= np.linalg.norm(phi_hat)
    
    # Sail thrust vector
    a_sail = a_mag * (np.cos(alpha) * r_hat +
                      np.sin(alpha) * np.cos(gamma) * theta_hat +
                      np.sin(alpha) * np.sin(gamma) * phi_hat)
    
    # Total acceleration
    accel = grav + a_sail
    
    # Derivatives: dr/dt = v, dv/dt = accel
    return np.hstack((vel, accel))

def run_simulation():
    """Run the full 3D integration for Earth-to-Mars transfer."""
    # Initial conditions: Earth in circular orbit at 1 AU (equatorial, x-axis)
    r0 = np.array([AU, 0, 0])
    v_circ = np.sqrt(MU_SUN / AU)  # ~29.78 km/s in y-direction
    v0 = np.array([0, v_circ, 0])
    state0 = np.hstack((r0, v0))
    
    # Time span: 300 days (paper estimate)
    t_span = np.linspace(0, 300 * 86400, 10000)  # seconds
    
    # Integrate ODE
    print("Integrating trajectory...")
    sol = odeint(dynamics, state0, t_span, rtol=1e-8, atol=1e-8)
    
    # Extract positions
    pos = sol[:, :3]
    r_mag = np.linalg.norm(pos, axis=1)
    
    # Convert to AU for plotting
    pos_au = pos / AU
    
    # Plot 2D projection (xy-plane; z minor)
    plt.figure(figsize=(10, 8))
    plt.plot(pos_au[:, 0], pos_au[:, 1], 'b-', linewidth=1, label='Trajectory')
    plt.plot(1.0, 0, 'bo', markersize=10, label='Earth (Start)')
    plt.plot(pos_au[-1, 0], pos_au[-1, 1], 'ro', markersize=10, label='Arrival (~Mars)')
    plt.xlabel('X (AU)')
    plt.ylabel('Y (AU)')
    plt.title('3D Spiral Trajectory: Earth to Mars (Projection)')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()
    
    # 3D plot
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(pos_au[:, 0], pos_au[:, 1], pos_au[:, 2], 'g-', linewidth=1)
    ax.scatter(1.0, 0, 0, color='blue', s=50, label='Earth')
    ax.scatter(pos_au[-1, 0], pos_au[-1, 1], pos_au[-1, 2], color='red', s=50, label='Mars Approx')
    ax.set_xlabel('X (AU)')
    ax.set_ylabel('Y (AU)')
    ax.set_zlabel('Z (AU)')
    ax.set_title('Full 3D Trajectory')
    plt.legend()
    plt.show()
    
    # Summary stats
    final_r_au = r_mag[-1] / AU
    transfer_time_days = t_span[-1] / 86400
    print(f"Transfer time: {transfer_time_days:.0f} days")
    print(f"Final heliocentric distance: {final_r_au:.3f} AU (target ~1.52 AU)")
    
    # Acceleration magnitude over time (for color-coding in viz)
    a_mag = np.zeros_like(t_span)
    for i, tt in enumerate(t_span):
        dummy_state = np.hstack((pos[i], np.zeros(3)))  # Approx for a_sail
        a_mag[i] = np.linalg.norm(dynamics(dummy_state, tt)[3:])
    
    # Plot |a| vs time (color-code example)
    plt.figure(figsize=(10, 5))
    plt.plot(t_span / 86400, a_mag)
    plt.xlabel('Time (days)')
    plt.ylabel('|a_net| (m/s²)')
    plt.title('Net Acceleration Magnitude Over Transfer')
    plt.grid(True)
    plt.show()
    
    return sol, t_span, a_mag

# Run the simulation
if __name__ == "__main__":
    solution, times, accel_mag = run_simulation()