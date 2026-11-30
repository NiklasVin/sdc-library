import sdc.mlsdc_layer as mlsdc
from sdc.predictor_schemes import PredictorScheme
from sdc.utils.interpolation_nodes import RadauIIA, IntegrationType
from sdc.mlsdc.mlsdc_restriction_operation import L2_Projector
from sdc.utils import preconditioners
from sdc.sdc_type import SDC_Type
from petsc4py import PETSc
import sympy as sp
import time
import argparse
import ufl
from mpi4py import MPI
from dolfinx import fem
from dolfinx import mesh

import sdc.sdc_solve_linear as lssolve
from sdc.predictor_schemes import PredictorScheme
from sdc.utils import preconditioners
from sdc.utils.interpolation_nodes import IntegrationType
from sdc.utils.differential_equation import DifferentialEquation
from sdc.utils.dirichlet_bc import Dirichlet_BC
from heat_utils import parse_args, setup_heat_problem, compute_errors

args = parse_args()

# 1. Setup Shared Problem
domain, V, curr_t, T, num_steps, dt, u_exact, f_exact, kappa, comm = setup_heat_problem(args.n)
comm_rank = comm.Get_rank()

u_D = fem.Function(V)
u_D.interpolate(u_exact)
u_0 = fem.Function(V)
u_0.interpolate(u_exact)
u_n = fem.Function(V)
u_n.interpolate(u_exact)
f = fem.Function(V)
f.interpolate(f_exact)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
u_D.x.scatter_forward()
u_0.x.scatter_forward()
u_n.x.scatter_forward()
f.x.scatter_forward()

def weak_rhs(u, v, un = None):
    return - kappa * ufl.dot(ufl.grad(u[0]), ufl.grad(v[0])) * ufl.dx

num_stages = 4
Q_delta = preconditioners.lu_predonditioner(IntegrationType.RADAU_IIA.value(num_stages).A)

diff_eq = DifferentialEquation(None, None, {0:weak_rhs}, {0:f_exact})

sdcsolver = mlsdc.MLSDC_Solver(2, IntegrationType.RADAU_IIA, num_stages, PredictorScheme.IMPLICIT_EULER, Q_delta, V, diff_eq, SDC_Type.LINEAR_SDC, mpi_comm=comm)
sdcsolver.set_sweep_count_per_level([1, 2])
# for every level, boundary conditions must be created!
tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)
boundary_facets = mesh.exterior_facet_indices(domain.topology)
V_levels = sdcsolver.get_all_function_spaces()
dirichlet_bcs = []
for V_level in V_levels:
    dirichlet_bcs.append(Dirichlet_BC({0:[(fem.locate_dofs_topological(V_level, fdim, boundary_facets), u_exact)]}))
# set bcs
sdcsolver.set_dirichlet_bcs(dirichlet_bcs)  




num_cycles = 2

start_time = time.time()
for i in range(num_steps):
    u = sdcsolver.compute_mlsdc_step(dt, u_n, curr_t, num_cycles)
    u_n.x.array[:] = u[-1].x.array[:]
    u_n.x.scatter_forward()
    curr_t = curr_t + dt
    #print(f"Current time: {curr_t}")
    if comm_rank == 0:
        print(f"                           ", end="\r", flush=True)
        print(f"Current time: {curr_t}", end="\r", flush=True)

if comm_rank == 0:
    print()
    
    
end_time = time.time()
if comm_rank == 0:
    print(f"Elapsed time: {end_time-start_time}")
# 4. Error Computation
compute_errors(u_n, u_exact, domain, curr_t)