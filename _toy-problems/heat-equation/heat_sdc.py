import time
import ufl
from dolfinx import fem
from dolfinx import mesh

import sdc.sdc_solve_nonlinear as nlssolve
from sdc.predictor_schemes import PredictorScheme
from sdc.utils import preconditioners
from sdc.utils.interpolation_nodes import IntegrationType
from sdc.utils.differential_equation import DifferentialEquation
from sdc.utils.dirichlet_bc import Dirichlet_BC
from heat_utils import parse_args, setup_heat_problem, compute_errors, compute_energy_residual, compute_energy
from sdc.utils.plotter import Plotter

args = parse_args()

# setup problem
domain, V, curr_t, T, num_steps, dt, u_exact, f_exact, kappa, comm = setup_heat_problem(args.n)

# sdc setup
num_stages = 2
num_corrects = 2

u_n = fem.Function(V)
u_n.interpolate(u_exact)
u_n.x.scatter_forward()

tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)
boundary_facets = mesh.exterior_facet_indices(domain.topology)
dofs_bc = fem.locate_dofs_topological(V, fdim, boundary_facets)

def weak_rhs(u, v, un = None):
    return -kappa * ufl.dot(ufl.grad(u[0]), ufl.grad(v[0])) * ufl.dx

diff_eq = DifferentialEquation(None, None, {0:weak_rhs}, {0:f_exact})
dirichlet_bcs = Dirichlet_BC({0:[(dofs_bc, u_exact)]})

butcher = IntegrationType.RADAU_IIA.value(num_stages)
p = preconditioners.Zero_F_Minus(num_stages)
p.find_optimal_values_F(butcher.A)
Q_delta = p.get_optimal_matrix(butcher.A)
sdcsolver = nlssolve.Nonlinear_SDC_Solver(IntegrationType.RADAU_IIA, num_stages, PredictorScheme.IMPLICIT_EULER, Q_delta, V, diff_eq, mpi_comm=comm)

# create energy residual plotter
e_res_plotter = Plotter("output", "heat", "e_res/lu")

E_curr = compute_energy(u_n)
# solver Loop
start_time = time.time()
for i in range(num_steps):
    predicts = sdcsolver.predict(dt, u_n, curr_t, dirichlet_bcs)
    for p in predicts: p.x.scatter_forward()
        
    for _ in range(num_corrects):
        predicts = sdcsolver.correct(u_n, predicts, dt, curr_t, dirichlet_bcs)
        for p in predicts: p.x.scatter_forward()
        
    # track energy dissipation residual
    E_curr, residual = compute_energy_residual(E_curr, predicts, sdcsolver.butcher_tableau.b, dt)
    e_res_plotter.save_state(curr_t, residual, f"dt_{dt}_corrections_{num_corrects}", {'label':f"dt={dt}, corrects={num_corrects}"})
        
    u_n.x.array[:] = predicts[-1].x.array[:]
    u_n.x.scatter_forward()
    curr_t += dt
    
    if comm.rank == 0:
        print(f"Current time: {curr_t:<20}", end="\r", flush=True)

if comm.rank == 0:
    print(f"\nElapsed time: {time.time() - start_time}")

# error
compute_errors(predicts[-1], u_exact, domain, curr_t)