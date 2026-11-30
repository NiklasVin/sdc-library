import sympy as sp
import argparse
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl
import numpy as np


class ExactSolution:
    def __init__(self, t, expr):
        self.t = t
        self.expr = expr

    def __call__(self, x):
        result = self.expr(x[0], x[1], self.t)
        if np.isscalar(result):
            return np.full(x.shape[1], result)
        else:
            return result
        
    
    
def get_u_and_f(kappa):
    x_sp, y_sp, t_sp = sp.symbols(['x[0]', 'x[1]', 't'])
    
    u_exact_sp = sp.sin(2*sp.pi* x_sp) * sp.sin(2*sp.pi*y_sp) * sp.exp(-8*sp.pi*sp.pi*t_sp*kappa)
    u_exact_f = sp.lambdify((x_sp, y_sp, t_sp), u_exact_sp, "numpy")
    f_exact_sp = sp.diff(u_exact_sp, t_sp) - kappa* sp.diff(u_exact_sp, x_sp).diff(x_sp) - kappa*sp.diff(u_exact_sp, y_sp).diff(y_sp)
    f_exact_f = sp.lambdify((x_sp, y_sp, t_sp), f_exact_sp, "numpy")
    return u_exact_f, f_exact_f


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', type=int, required=True)
    args = parser.parse_args()
    return args


def compute_energy(u):
    E_curr_ufl = 0.5*ufl.inner(u, u) * ufl.dx
    E_curr_form = fem.form(E_curr_ufl)
    E_curr = fem.assemble_scalar(E_curr_form)
    return E_curr

def compute_energy_residual(E_prev, curr_predicts, butcher_b, curr_dt):
    # compute current energy
    new_u = curr_predicts[-1]
    E_curr = compute_energy(new_u)
    
    # estimate rhs
    def form_rhs(u):
        rhs_ufl = -ufl.inner(ufl.grad(u), ufl.grad(u)) * ufl.dx
        return fem.form(rhs_ufl)
    residual = 0
    # apply runge kutta
    for idx, b_i in enumerate(butcher_b):
        u = curr_predicts[idx]
        rhs_form = form_rhs(u)
        eval_rhs = fem.assemble_scalar(rhs_form)
        residual += b_i*eval_rhs
    
    residual *= curr_dt
    residual += (E_prev - E_curr) # inverse sign because subtracted
    
    return E_curr, residual


def setup_heat_problem(n: int, nx: int = 120, ny: int = 120, kappa: float = 0.0625):
    """Initializes the shared FEnICSx mesh, function spaces, and time steps."""
    t = 0.0
    T = 1.0
    num_steps = 1 << n
    dt = (T - t) / num_steps
    
    comm = MPI.COMM_WORLD
    domain = mesh.create_unit_square(comm, nx, ny, mesh.CellType.triangle)
    V = fem.functionspace(domain, ("Lagrange", 2))
    
    u_exact_f, f_exact_f = get_u_and_f(kappa)
    u_exact = ExactSolution(t, u_exact_f)
    f_exact = ExactSolution(t, f_exact_f)
    
    return domain, V, t, T, num_steps, dt, u_exact, f_exact, kappa, comm

def compute_errors(uh, u_exact, domain, curr_t):
    """Computes and prints L2 and max errors."""
    
    V_ex = uh.function_space
    u_ex = fem.Function(V_ex)
    
    # Update exact solution to current time
    u_exact.t = curr_t
    u_ex.interpolate(u_exact)
    u_ex.x.scatter_forward()
    uh.x.scatter_forward()
    
    # L2 Error
    error_L2 = np.sqrt(
        domain.comm.allreduce(
            fem.assemble_scalar(fem.form((uh - u_ex) ** 2 * ufl.dx)), op=MPI.SUM
        )
    )
    
    # Max Error
    error_max = domain.comm.allreduce(
        np.max(np.abs(uh.x.array - u_ex.x.array)), op=MPI.MAX
    )
    
    if domain.comm.rank == 0:
        print(f"L2-error: {error_L2:.2e}")
        print(f"Error_max: {error_max:.2e}")
        
    return error_L2, error_max