import argparse
from dolfinx.fem import petsc
import numpy as np
from sdc.utils import Plotter
import ufl
from dolfinx import fem
from mpi4py import MPI
from sdc.utils.differential_equation import DifferentialEquation
from dolfinx import mesh, fem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, create_vector
from basix import ufl as basixufl
import sympy as sp
from dolfinx.fem.petsc import LinearProblem

def get_arguments():
    # add arguments to automate runs
    parser = argparse.ArgumentParser()
    parser.add_argument('-n_corr', type=int, required=False, default=2)
    parser.add_argument('-nxny', type=int, required=False, default=15)
    parser.add_argument('-t_end', type=float, required=False, default=0.5)
    parser.add_argument('-max_dt', type=float, required=False, default=0.01)
    parser.add_argument('-initial_dt', type=float, required=False, default=0.01)
    parser.add_argument('-min_dt', type=float, required=False, default=1e-9)
    # parser.add_argument('-adaptive_dt', type=bool, required=False, default=True)
    parser.add_argument('--adaptive_dt', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('-n_stages', type=int, required=False, default=2)
    parser.add_argument('-elem_degree', type=int, required=False, default=1)
    args = parser.parse_args()
    
    assert args.t_end >= args.max_dt, "max_dt is greater than t_end"
    return args


class ExactSolution: #callable for sympy
    def __init__(self, expr):
        self.expr = expr

    def __call__(self, x):
        result = self.expr(x[0], x[1])
        if np.isscalar(result):
            return np.full(x.shape[1], result)
        else:
            return result


def initial_values_c_mu(kappa):
    x_sp, y_sp = sp.symbols(['x[0]', 'x[1]'])
    c_exact_sp = sp.cos(4*sp.pi* x_sp) * sp.cos(4*sp.pi*y_sp)
    c_exact_f = sp.lambdify((x_sp, y_sp), c_exact_sp, "numpy")

    # mu = (c^3-c) - kappa*laplace(c)
    mu_exact_sp = c_exact_sp * c_exact_sp * c_exact_sp - c_exact_sp - kappa * (sp.diff(c_exact_sp, x_sp, 2) + sp.diff(c_exact_sp, y_sp, 2))
    mu_exact_f = sp.lambdify((x_sp, y_sp), mu_exact_sp, "numpy")
    # source term is always zero for this example
    return c_exact_f, mu_exact_f


def setup_problem():
    comm = MPI.COMM_WORLD
    comm_rank = comm.Get_rank()

    # arguments
    args = get_arguments()

    
    # use first order fspace
    nx, ny = args.nxny, args.nxny
    domain = mesh.create_unit_square(comm, nx, ny, mesh.CellType.triangle)
    element = basixufl.element("Lagrange", domain.basix_cell(), 1)
    V_mixed = fem.functionspace(domain, basixufl.mixed_element([element,element]))


    # constants
    kappa = 0.01 # epsilon ** 2 (see D. Lee et al.: Phys., mathm., and num. derivations of the CH equation)
    M = 1 # constant mobility
    dt = args.initial_dt # initial time step size (some arbitrary value in the beginning since this will change anyways (for time adaptivity)
    # initial values
    iv_c, iv_mu = initial_values_c_mu(kappa)
    iv_c = ExactSolution(iv_c)

    #rng = np.random.default_rng(42)
    #iv = lambda x: 0.125*rng.random(x.shape[1])-0.06125

    # current solution
    u_n = fem.Function(V_mixed)
    c_n, mu_n = ufl.split(u_n)
    u_n.sub(0).interpolate(iv_c) # directly apply iv
    
    # initialize mu correspondingly
    from petsc4py import PETSc
    V_mu, map_V = V_mixed.sub(1).collapse()
    mu_res = fem.Function(V_mu)
    mu_trial = ufl.TrialFunction(V_mu)
    mu_test = ufl.TestFunction(V_mu)
    mu_expr = mu_trial * mu_test * ufl.dx - (c_n**3 - c_n) * mu_test * ufl.dx - kappa * ufl.dot(ufl.grad(c_n), ufl.grad(mu_test)) * ufl.dx
    a = fem.form(ufl.lhs(mu_expr))
    L = fem.form(ufl.rhs(mu_expr))
    A = assemble_matrix(a)
    A.assemble()
    b = create_vector(fem.extract_function_spaces(L))
    
    solver = PETSc.KSP().create(domain.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)
    pc = solver.getPC()
    pc.setType(PETSc.PC.Type.LU)
    with b.localForm() as loc_b:
            loc_b.set(0)
    assemble_vector(b, L)
    solver.solve(b, mu_res.x.petsc_vec)
    u_n.x.array[map_V] = mu_res.x.array[:]

    # for current time step:
    # for new time step
    V_sub, _ = V_mixed.sub(0).collapse()
    new_approx_c = fem.Function(V_sub)
    old_approx_c = fem.Function(V_sub)
    E_form_c_n = get_energy_form(c_n, kappa) # ufl expression for energy of old time step
    E_form_new = get_energy_form(new_approx_c, kappa) # ufl expression for energy of new time step


    # dc/dt = M * Laplace(F'(c) - kappa * Laplace(c))
    def dc_dt(us, vs, u_ns=None):
        return -M * ufl.dot(ufl.grad(us[1]), ufl.grad(vs[0])) * ufl.dx

    #def f_mu(us, vs, u_ns):
    #    return us[1] * vs[1] * ufl.dx - u_ns[0] * u_ns[0] * u_ns[0]  * vs[1] * ufl.dx + 3 * u_ns[0] * vs[1] * ufl.dx - 2 * us[0] * vs[1] * ufl.dx - kappa * ufl.dot(ufl.grad(us[0]), ufl.grad(vs[1])) * ufl.dx
    def f_mu(us, vs, u_ns):
        return us[1] * vs[1] * ufl.dx - us[0] ** 3 * vs[1] * ufl.dx + us[0] * vs[1] * ufl.dx - kappa * ufl.dot(ufl.grad(us[0]), ufl.grad(vs[1])) * ufl.dx


    diff_eq = DifferentialEquation(f_mu, None, {0: dc_dt}, None)
    
    
    # create plotters
    timestep_plotter, energy_plotter, rejection_plotter, timestep_restriction_plotter, energy_residual_plotter = create_plotters()
    
    return diff_eq, V_mixed, u_n, E_form_c_n, old_approx_c, new_approx_c, E_form_new, iv_c, dt, [timestep_plotter, energy_plotter, rejection_plotter, timestep_restriction_plotter, energy_residual_plotter], comm, comm_rank, args


def create_plotters():
    timestep_plotter = Plotter("output", "cahn_hilliard", "dt")
    rejection_plotter = Plotter("output", "cahn_hilliard", "rejections")
    energy_plotter = Plotter("output", "cahn_hilliard", "energy")
    timestep_restriction_plotter = Plotter("output", "cahn_hilliard", "dt_res")
    energy_residual_plotter = Plotter("output", "cahn_hilliard", "e_res")
    return timestep_plotter, energy_plotter, rejection_plotter, timestep_restriction_plotter, energy_residual_plotter

# compute free energy
def get_energy_form(c_n, kappa):
    E = 0.5*kappa* ufl.inner(ufl.grad(c_n), ufl.grad(c_n)) * ufl.dx + 0.25*(c_n**2 - 1)**2 * ufl.dx
    E_form = fem.form(E)
    return E_form

def compute_free_energy(E_form_c_n, comm, comm_rank):
    E_t_local = fem.assemble_scalar(E_form_c_n)
    E_t_global = comm.reduce(E_t_local, MPI.SUM, 0)
    return E_t_global


def estimate_residual_energy_high_order(prev_energy, curr_energy_form, curr_dt, butcher_b, predicts, comm, mobility_param=1):
    # cf. Physical, mathematical, and numerical derivations of the Cahn–Hilliard equation by Dongsun Lee et al: 
    # equation 17: dE/dt = -int M*|grad(mu)|^2 dx
    # integrate and get: E(t_n+1)-E(t_n)= dt*sum(b_i * rhs(t_n + c_i*dt))
    
    def form_mu(mu):
        _mu = -mobility_param * ufl.inner(ufl.grad(mu), ufl.grad(mu)) * ufl.dx
        return fem.form(_mu)
    
    # compute current energy
    curr_energy = fem.assemble_scalar(curr_energy_form)
    residual = 0
    # apply runge kutta
    for idx, b_i in enumerate(butcher_b):
        _, mu = ufl.split(predicts[idx])
        _mu_form = form_mu(mu)
        eval_mu = fem.assemble_scalar(_mu_form)
        eval_mu_glob = comm.allreduce(eval_mu, MPI.SUM)
        residual += b_i*eval_mu_glob
    
    residual *= curr_dt
    residual += (prev_energy - curr_energy) # inverse sign because subtracted
    return residual

# time step restriction if energy stability property is violated
def condition_fun(prev, curr, comm=MPI.COMM_WORLD):
    # this is to check the difference of the energy of subsequent time steps
    E_curr = fem.assemble_scalar(curr)
    E_curr_glob = comm.allreduce(E_curr, MPI.SUM)
    return not (E_curr_glob < prev or np.isclose(E_curr_glob, prev, atol=1e-13))
policy_fun = lambda dt, cond: dt if not cond else dt/2

# time step restriction for energy residual approx.
def compute_new_dt_residual(residual, curr_dt, res_min=1e-8, res_max=1e-4):
    abs_res = abs(residual)
    theta = 1.1
    new_dt =curr_dt
    if abs_res > res_max:
        new_dt = curr_dt/theta
        return True, new_dt
    if abs_res < res_min:
        new_dt = curr_dt * theta
    return False, new_dt


def eval_condition(a, b, c, condition, policy, reduction_op, comm):
    """Evaluates the given condition and applies the policy to c based on the condition
    
    Args:
        a (_type_): First argument of condition
        b (_type_): Second argument of condition
        c (_type_): Variable the policy is applied to (optional)
        condition (_type_): Callable taking two parameters and returning a Bool
        policy (_type_): Callable taking c amd the return value of the condition 
        reduction_op (_type_): MPI reduction operator applied to the return value of the policy
        
    Returns:
        A pair (d,e), where d is the return value of condition, and e the return value of policy
    """
    cond_res = condition(a,b)
    pol_res = policy(c, cond_res)
    cond_res = comm.allreduce(cond_res, MPI.LOR)
    pol_res = comm.allreduce(pol_res, reduction_op)
    return cond_res, pol_res