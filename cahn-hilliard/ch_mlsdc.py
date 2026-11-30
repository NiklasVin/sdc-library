from dolfinx import mesh, fem
from dolfinx.fem import petsc
from basix import ufl as basixufl
import ufl
from dolfinx.io import XDMFFile

from sdc import sdc_solve as ssolver, predictor_schemes as pscheme
from sdc.solvers.nonlinear_solver import ConvergenceError
from sdc import mlsdc_layer as mlsdc_solver
from sdc.utils.interpolation_nodes import IntegrationType as itype
from sdc.utils import Plotter
from sdc.utils.differential_equation import DifferentialEquation
import sdc.utils.preconditioners as prec
import sdc.sdc_type as sdc_type
import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI
from pathlib import Path
import time
import ch_utils as chu


start_time = time.time()
rejection_count = 0

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()
comm_size = comm.Get_size()

# arguments
args = chu.get_arguments()

# dc/dt = M * Laplace(F'(c) - kappa * Laplace(c))
# use second order fspace
nx, ny = args.nxny, args.nxny
domain = mesh.create_unit_square(comm, nx, ny, mesh.CellType.triangle)
element = basixufl.element("Lagrange", domain.basix_cell(), 4)
V_mixed = fem.functionspace(domain, basixufl.mixed_element([element,element]))

# create plotters
timestep_plotter, energy_plotter, rejection_plotter = chu.create_plotters()
# create time restriction plotter to check how each correction changes the time step
timestep_restriction_plotter = Plotter("output", "cahn_hilliard", "dt_res")
energy_residual_plotter = Plotter("output", "cahn_hilliard", "e_res")



# constants
kappa = 0.01 # epsilon ** 2 (see D. Lee et al.: Phys., mathm., and num. derivations of the CH equation)
M = 1 # constant mobility
# end time
T = args.t_end
max_dt = args.max_dt
dt = 1e-6 # initial time step size (some arbitrary value in the beginning since this will change anyways)
dt_fem = fem.Constant(domain, dt)


# current solution
u_n = fem.Function(V_mixed)
c_n, mu_n = ufl.split(u_n)
# solution of next time step
u = fem.Function(V_mixed)
# c... composition field
# mu... chemical potential
c, mu = ufl.split(u)

v, w = ufl.TestFunctions(V_mixed)

# use linearly stabilized splitting (cf Eyre p.12)
# use as the Helmholtz free energy F = alpha/4 * (c**2 - 1) ** 2
alpha = 10 # to change the gradients of F and therefore the rate of energy decay

# for current time step:
E_form_c_n = chu.get_energy_form(c_n, kappa, alpha)


# for the correction steps, the weak form of the RHS is required (without splitting?)
# first line: rhs from c equation
# second line: not really rhs but of type "F=0"
def dc_dt(us, vs, u_ns=None):
    return -M * ufl.dot(ufl.grad(us[1]), ufl.grad(vs[0])) * ufl.dx

def f_mu(us, vs, u_ns):
    return us[1] * vs[1] * ufl.dx - alpha * u_ns[0] ** 3 * vs[1] * ufl.dx + 3 * alpha * u_ns[0] * vs[1] * ufl.dx - 2 * alpha * us[0] * vs[1] * ufl.dx - kappa * ufl.dot(ufl.grad(us[0]), ufl.grad(vs[1])) * ufl.dx

diff_eq = DifferentialEquation(f_mu, None, {0: dc_dt}, None)


# setup writer
# Ensure only Rank 0 creates the folder, then sync ranks so no one writes to a missing folder
path_name = f"output/xdmf_output/T_{T}_numcorrs_{args.n_corr}"
out_folder = Path(path_name)
if comm_rank == 0:
    out_folder.mkdir(parents=True, exist_ok=True)
comm.Barrier() 
file = XDMFFile(comm, out_folder / "output.xdmf", "w")
file.write_mesh(domain)
c_out = u.sub(0)
c_out.x.scatter_forward()
V_out = fem.functionspace(domain, ("Lagrange", 1))
output_fun = fem.Function(V_out)
output_fun.name = "composition_field"


# setup sdc solver
sdc_corrects =  args.n_corr # number of sdc corrections
num_stages = args.n_stages
nodes = itype.RADAU_IIA.value(num_stages)
Q_delta = prec.ie_preconditioner(num_stages, nodes.c)

# init mlsdc solver
sdc_solver = mlsdc_solver.MLSDC_Solver(3, itype.RADAU_IIA, num_stages, pscheme.PredictorScheme.IMPLICIT_EULER, Q_delta, V_mixed, diff_eq, mpi_comm=comm, sdc_type=sdc_type.SDC_Type.NONLINEAR_SDC)
sdc_solver.set_sweep_count_per_level([2,2,1])

# initial value
iv = lambda x: np.cos(2*np.pi*x[0])*np.cos(2*np.pi*x[1])
rng = np.random.default_rng(42)
#iv = lambda x: 2*rng.random(x.shape[1])-1
u.sub(0).interpolate(iv)
u.x.scatter_forward()


# time
t = 0.0


# time stepping
u_n.x.array[:] = u.x.array
u_n.x.scatter_forward()
E_t_local = fem.assemble_scalar(E_form_c_n)
E_t_global = comm.reduce(E_t_local, MPI.SUM, 0)
E_t = []
if comm_rank == 0:
    E_t.append(E_t_global)
    energy_plotter.save_state(0, E_t_global, "glob_energy")
step = 0
V_sub, map_c = V_mixed.sub(0).collapse()
old_approx = fem.Function(V_sub)
new_approx = fem.Function(V_sub)
not_converged = True
# for time adaptivity
res_max = 1e-3
res_min = 1e-7
theta = 1.1
E_form_curr = chu.get_energy_form(new_approx, kappa, alpha)

# for energy residual plots
tmp_approx = fem.Function(V_sub)
E_residuals = []
timestep_restrictions = []
attempts = 0
max_attempts = 10

while t < T:
    
    if comm_rank == 0:
        print(f"Current t={t}")
    
        while not_converged:
            try:
                
                predicts = sdc_solver.compute_mlsdc_step(dt, u_n, t, num_cycles=2)
                new_approx.x.array[:] = predicts[-1].x.array[map_c]
                
                # compute new dt and whether the energy stability condition is met
                not_converged, dt_new = chu.eval_condition(E_t[-1], E_form_curr, dt, chu.condition_fun, chu.policy_fun, MPI.SUM, comm)
                if not_converged:
                    print(f"The energy stability property was violated in the inner loop at t={t} with dt={dt}.")
                # determine converged flag and the new dt_new that will be used either for the next time step or the current if it is flagged as not converged
                
                if comm_rank == 0:
                    print(not_converged, dt)
                
                if not_converged:
                    dt_fem.value = dt_new
                    dt = dt_new   
                    attempts += 1   

            except ConvergenceError as ce:
                #FIXME i dont know if that breaks FEniCSx's MPI
                print("Nonlinear solver did not converge")
                attempts += 1
                # reduce the time step size
                dt = dt / 2
                
            if max_attempts <= attempts:
                raise RuntimeError("The time step did not converge within the given number of maximal attempts")
        
        
        
    not_converged = True
    rejection_count += attempts
    attempts = 0
    
    # plot residuals
    #energy_residual_plotter.save_state(t, E_residuals[i], f"corr_{i}", {'label':f"correction {1+i}"})
    #timestep_restriction_plotter.save_state(t, timestep_restrictions[i], f"dts_{i}", {'label':f"correction {1+i}"})
        
    
    # update time
    t += dt
    # plot timestep
    if comm_rank == 0:
        timestep_plotter.save_state(t, dt,"test_timestep_save", {'label':"dt"})
        timestep_plotter.save_state(t, rejection_count/(1+step), "rej_count", {'label':"#rejections"})
    
    # update dt for next timestep
    dt = dt_new
    dt_fem.value = dt_new
    
    u_n.x.array[:] = u.x.array
    u_n.x.scatter_forward()
    output_fun.interpolate(c_out)
    
    
    file.write_function(output_fun, t)
    E_t_local = fem.assemble_scalar(E_form_c_n)
    E_t_global = comm.reduce(E_t_local, MPI.SUM, 0)
    if comm_rank == 0:
        E_t.append(E_t_global)
        energy_plotter.save_state(t, E_t_global, "glob_energy")
        print(f"Energy diff: {E_t[-2]-E_t[-1]}")
        #assert E_t[-2] >= E_t[-1]

    # Flushing the output ensures that the full output is written to the
    # disk.
    file.flush()
    step += 1

file.close()

end_time = time.time()
if comm_rank == 0:
    
    print(f"Elapsed time: {end_time-start_time}")
    
    plt.plot(E_t[1:])
    plt.title("Free Energy over Time")
    plt.savefig(path_name+"/energy.png")
    plt.show()
    