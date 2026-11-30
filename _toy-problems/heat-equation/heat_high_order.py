import time
import argparse
import ufl
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh, default_real_type
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, create_vector, set_bc
from basix import ufl as bufl

import sdc.utils.interpolation_nodes as tab
from heat_utils import parse_args, setup_heat_problem, compute_errors

args = parse_args()

# Setup Problem
domain, V, curr_t, T, num_steps, dt, u_exact, f_exact, kappa, comm = setup_heat_problem(args.n)

# IRK Specific Setup
num_stages = 2
butcher = tab.RadauIIA(num_stages)

P1 = bufl.element("Lagrange", domain.basix_cell(), 2, dtype=default_real_type)
Vbig = fem.functionspace(domain, bufl.mixed_element([P1 for _ in range(num_stages)]))

test_funs = ufl.TestFunctions(Vbig)
trial_funs = ufl.TrialFunctions(Vbig)
u_curr = fem.Function(V)
u_curr.interpolate(u_exact)

f_exacts = [type(u_exact)(curr_t, f_exact.expr) for _ in range(num_stages)] # duplicate exact funcs
Bigf = fem.Function(Vbig)

# Boundary Conditions
domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)
boundary_facets = mesh.exterior_facet_indices(domain.topology)
bcs = []
for i in range(num_stages):
    boundary_dofs = fem.locate_dofs_topological(Vbig.sub(i), domain.topology.dim - 1, boundary_facets)
    bcs.append(fem.dirichletbc(default_real_type(0.0), boundary_dofs, Vbig.sub(i)))

# Build Weak Form
us = [u_curr + dt * sum(butcher.A[i][j] * trial_funs[j] for j in range(num_stages)) for i in range(num_stages)]
fs = ufl.split(Bigf)

F = sum(
    ufl.inner(trial_funs[i], test_funs[i]) * ufl.dx 
    + kappa * ufl.inner(ufl.grad(us[i]), ufl.grad(test_funs[i])) * ufl.dx 
    - fs[i] * test_funs[i] * ufl.dx 
    for i in range(num_stages)
)

a = fem.form(ufl.lhs(F))
L = fem.form(ufl.rhs(F))
A = assemble_matrix(a, bcs=bcs)
A.assemble()
b = create_vector(fem.extract_function_spaces(L))

uh = fem.Function(Vbig)
solver = PETSc.KSP().create(comm)
solver.setOperators(A)
solver.setType(PETSc.KSP.Type.PREONLY)
solver.getPC().setType(PETSc.PC.Type.LU)

uh_split = ufl.split(uh)
u_np1 = u_curr + dt * sum(butcher.b[i] * uh_split[i] for i in range(num_stages))
expr = fem.Expression(u_np1, V.element.interpolation_points)

# 3. Solver Loop
start_time = time.time()
for n in range(num_steps):
    u_exact.t += dt
    for i in range(num_stages):
        f_exacts[i].t = curr_t + dt * float(butcher.c[i])
        Bigf.sub(i).interpolate(f_exacts[i])

    with b.localForm() as loc_b: loc_b.set(0)
    assemble_vector(b, L)
    apply_lifting(b, [a], [bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    set_bc(b, bcs)

    solver.solve(b, uh.x.petsc_vec)
    uh.x.scatter_forward()

    u_curr.interpolate(expr)
    curr_t += dt
    
    if comm.rank == 0:
        print(f"Step {n+1} of {num_steps}")

if comm.rank == 0:
    print(f"Elapsed time: {time.time() - start_time}")

A.destroy(); b.destroy(); solver.destroy()

# 4. Error Computation
compute_errors(u_curr, u_exact, domain, curr_t)