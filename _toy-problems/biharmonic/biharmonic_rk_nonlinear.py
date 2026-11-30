from petsc4py import PETSc
import sympy as sp
from mpi4py import MPI
import ufl
from basix import ufl as bufl
from dolfinx import mesh, fem, default_real_type
from dolfinx.fem.petsc import (
    assemble_matrix,
    assemble_vector,
    apply_lifting,
    create_vector,
    set_bc,
)
from dolfinx.fem import petsc
import numpy
import sdc.utils.interpolation_nodes as tab
import time

from biharmonic_utils import get_exact_u_w, ExactSolution, get_argument_parser

_petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "bt",
    "snes_atol": 1e-13,
    "snes_rtol": 1e-13,
    "ksp_error_if_not_converged": True,
    "ksp_type": "preonly",
    "ksp_rtol": 1e-13,
    "ksp_atol": 1e-13,
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps"
}


def compute_energy(curr_sol):
    E = 0.5*ufl.inner(curr_sol, curr_sol)*ufl.dx
    E_form = fem.form(E)
    return fem.assemble_scalar(E_form)
    
def compute_energy_residual(E_prev, curr_predicts, butcher_b, curr_dt, kappa):
    # compute current energy
    new_u = curr_predicts[-1]
    E_curr = compute_energy(new_u)
    # estimate rhs
    def form_rhs(u):
        rhs_ufl = -kappa*ufl.inner(ufl.div(ufl.grad(u)), ufl.div(ufl.grad(u))) * ufl.dx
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


    
parser = get_argument_parser()
args = parser.parse_args()

# setup time stepping scheme
num_stages = 3
butcher = tab.RadauIIA(num_stages)
n = args.n

t = 0.0  # Start time
T = 1  # End time
num_steps = 1 << n  # Number of time steps
dt = (T - t) / num_steps  # Time step size
# TODO increase the number of elements the same way as decreasing dt (mimic n-th order in space and time!)
nx, ny = 100, 100
domain = mesh.create_unit_square(MPI.COMM_WORLD, nx, ny, mesh.CellType.triangle)
V = fem.functionspace(domain, ("Lagrange", 2))
P1 = bufl.element("Lagrange", domain.basix_cell(), 2, dtype=default_real_type)
Vbig = fem.functionspace(domain, bufl.mixed_element([P1 for i in range(2 * num_stages)]))
test_funs = ufl.TestFunctions(Vbig)
test_funs_u = test_funs[:num_stages]
test_funs_laplace_u = test_funs[num_stages:]
trial_funs = ufl.TrialFunctions(Vbig)
trial_funs_u = trial_funs[:num_stages]
trial_funs_laplace_u = trial_funs[num_stages:]
u_curr = fem.Function(V)
#u_curr_num_sol = fem.Function(Vbig)
k_curr_num_sol = fem.Function(Vbig)

# get exact solution
kappa = 1./1028.
u_exact_f, u_exact_w = get_exact_u_w(kappa)


u_exact = ExactSolution(t, u_exact_f)
u_curr.interpolate(u_exact)

# bcs
domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)
boundary_facets = mesh.exterior_facet_indices(domain.topology)
bcs = []
for i in range(2*num_stages):
    boundary_dofs = fem.locate_dofs_topological(Vbig.sub(i), domain.topology.dim - 1, boundary_facets)
    # Append the Dirichlet condition (k_i = 0.0)
    bcs.append(fem.dirichletbc(default_real_type(0.0), boundary_dofs, Vbig.sub(i)))

# build weak form
ks = ufl.split(k_curr_num_sol)[:num_stages]
laplace_curr_num_sol = ufl.split(k_curr_num_sol)[num_stages:]
vs = test_funs_u
us = num_stages * [None]
for i in range(num_stages):
    us[i] = u_curr
    for j in range(num_stages):
        us[i] += butcher.A[i][j] * dt * ks[j]
F = 0
for i in range(num_stages):
    F += ufl.inner(ks[i], vs[i]) * ufl.dx + kappa*ufl.inner(ufl.grad(laplace_curr_num_sol[i]), ufl.grad(vs[i])) * ufl.dx 
    
# for the second equation of the mixed formulation
for i in range(num_stages):
    F += laplace_curr_num_sol[i] * test_funs_laplace_u[i] * ufl.dx - ufl.inner(ufl.grad(us[i]), ufl.grad(test_funs_laplace_u[i])) * ufl.dx



problem = petsc.NonlinearProblem(F, u=k_curr_num_sol, bcs = bcs, petsc_options_prefix='biharmonicRK', petsc_options=_petsc_options)

uh = fem.Function(Vbig)
curr_t = 0
uh_split = ufl.split(uh)
u_np1 = u_curr
for i in range(num_stages):
    u_np1 += dt * butcher.b[i] * uh_split[i]
expr = fem.Expression(u_np1, V.element.interpolation_points)

u_curr.interpolate(expr)
E_curr = compute_energy(u_curr)

start_time = time.time()
for n in range(num_steps):
    # Update Diriclet boundary condition
    u_exact.t += dt

    problem.solve()
    uh.x.array[:] = k_curr_num_sol.x.array[:]
    uh.x.scatter_forward()

    # Update solution at previous time step (u_n)
    u_curr.interpolate(expr)
    
    curr_t += dt
    print(f"Step {n} of {num_steps}")
    
end_time = time.time()
print(f"Elapsed time: {end_time-start_time}")

# Compute L2 error and error at nodes
V_ex = fem.functionspace(domain, ("Lagrange", 2))
u_ex = fem.Function(V_ex)
u_ex.interpolate(u_exact)
error_L2 = numpy.sqrt(
    domain.comm.allreduce(
        fem.assemble_scalar(fem.form((u_curr - u_ex) ** 2 * ufl.dx)), op=MPI.SUM
    )
)
if domain.comm.rank == 0:
    print(f"L2-error: {error_L2:.2e}")


# Compute values at mesh vertices
error_max = domain.comm.allreduce(
    numpy.max(numpy.abs(u_curr.x.array - u_ex.x.array)), op=MPI.MAX
)
if domain.comm.rank == 0:
    print(f"Error_max: {error_max:.2e}")
