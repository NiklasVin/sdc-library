from sdc.utils import preconditioners
from sdc.utils import interpolation_nodes

import numpy as np
import matplotlib.pyplot as plt
import os

def plot_stability_region(stability_dict):
    """
    Plots the absolute stability region from a dictionary.
    
    Parameters:
    stability_dict (dict): A dictionary where keys are complex numbers (z) 
                           and values are the magnitudes of the stability function (|R(z)|).
    """
    # 1. Extract real parts, imaginary parts, and magnitudes
    z_values = list(stability_dict.keys())
    r_magnitudes = list(stability_dict.values())
    
    X = np.array([z.real for z in z_values])
    Y = np.array([z.imag for z in z_values])
    Z = np.array(r_magnitudes)
    
    # 2. Set up the figure
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 3. Plot the filled region where |R(z)| <= 1
    # levels=[0, 1] ensures only the stable region is shaded
    ax.tricontourf(X, Y, Z, levels=[0.0, 1.0], colors=['lightblue'], alpha=0.8)
    
    # 4. Draw the strict boundary line exactly at |R(z)| = 1
    ax.tricontour(X, Y, Z, levels=[1.0], colors=['black'], linewidths=2)
    
    # 5. Formatting the plot for readability
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--') # Real axis
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--') # Imaginary axis
    
    ax.set_title("Absolute Stability Region ", fontsize=14, pad=15)
    ax.set_xlabel("Re(z)", fontsize=12)
    ax.set_ylabel("Im(z)", fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.7)
    
    # Ensure axes are scaled equally so the shape isn't distorted
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.show()

def save_stability_boundary(stability_dict, filename="stability_boundary.txt"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    z_values = list(stability_dict.keys())
    r_magnitudes = list(stability_dict.values())
    
    X = np.array([z.real for z in z_values])
    Y = np.array([z.imag for z in z_values])
    Z = np.array(r_magnitudes)
    
    fig, ax = plt.subplots()
    contour = ax.tricontour(X, Y, Z, levels=[1.0])
    
    with open(filename, "w") as f:
        f.write("x y\n")
        
        # Loop through each disconnected piece/island found by Matplotlib
        for i, path in enumerate(contour.get_paths()):
            # If it's not the first piece, write a blank line to signify a break
            if i > 0:
                f.write("\n")
                
            vertices = path.vertices
            for vertex in vertices:
                f.write(f"{vertex[0]:.6f} {vertex[1]:.6f}\n")
                
    plt.close(fig)


def compute_R_abs(z, max_num_corrects, Q_delta, B):
    #iv
    x_0 = np.ones((len(Q_delta),), dtype=complex)

    #compute A and invert it once
    A = np.eye(len(Q_delta), dtype=complex)-z*Q_delta
    A_inv = np.linalg.inv(A)

    B_times_A_inv = B @ A_inv
    B_times_A_inv_k = np.eye(len(Q_delta), dtype=complex)
    z_k = complex(1, 0)
    r_z = np.zeros_like(x_0, dtype=complex)
    for k in range(max_num_corrects): # first iteration does not count
        r_z += z_k * (A_inv @ B_times_A_inv_k) @ x_0
        B_times_A_inv_k = B_times_A_inv_k @ B_times_A_inv # (BA^-1)^k
        z_k *= z # z^k
    
    tmp_a_b = A_inv @ B
    r_z += z_k * np.linalg.matrix_power(tmp_a_b, max_num_corrects) @ x_0
    
        
    # compute |R(z)|
    # in this case , we are only interested in the last entry of x_0, because this points to the end of the time step
    r_abs = np.abs(r_z[-1])
    return r_abs



num_stages = 3
max_num_corrects = 7


butcher = interpolation_nodes.RadauIIA(num_stages)
pdt = preconditioners.Positive_Dt(num_stages)
pdt.find_optimal_diagonal_entry(butcher.A)
Q_delta = pdt.get_optimal_matrix(butcher.A)

#pdt = preconditioners.Zero_F_Minus(num_stages)
#pdt.find_optimal_values_F(butcher.A)
#Q_delta = pdt.get_optimal_matrix(butcher.A)

#Q_delta = preconditioners.lu_predonditioner(butcher.A)
#Q_delta = preconditioners.ie_preconditioner(num_stages, butcher.c)


Q = butcher.A
B = Q-Q_delta



values = {}

# grid where the stability is evaluated
x_coords = np.linspace(-10, 10, 200)
y_coords = np.linspace(-10, 10, 200)


for i in range(1, max_num_corrects):
    for x in x_coords:
        for y in y_coords:
            z = complex(x, y)
            r_abs = compute_R_abs(z, i, Q_delta, B)
            values[z] = r_abs
        
    # now plot it
    save_stability_boundary(values, f"stability_regs/posdt___iters{i}.txt")
    plot_stability_region(values)