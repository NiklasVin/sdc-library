from dolfinx import fem
from dolfinx.io import XDMFFile
from pathlib import Path
from sdc import sdc_solve_nonlinear as nlssolver
from sdc import predictor_schemes as pscheme
from sdc.utils.interpolation_nodes import IntegrationType as itype
from sdc.utils.preconditioners import *

import numpy as np
from mpi4py import MPI
from pathlib import Path
import time
import ch_utils as chu


diff_eq, V_mixed, u_n, E_form_c_n, new_approx, E_form_curr, iv, dt, plotters, comm, comm_rank, args =chu.setup_problem()

use_time_adaptivity = args.adaptive_dt
min_dt = args.min_dt
max_dt = args.max_dt
T = args.t_end

# setup sdc solver
sdc_corrects =  args.n_corr # number of sdc corrections
num_stages = args.n_stages # number of stages
nodes = itype.RADAU_IIA.value(num_stages)
Q_delta = lu_predonditioner(nodes.A) # lu preconditioner
preconditioner_name = "lu2x2"

# init sdc solver
sdc_solver = nlssolver.Nonlinear_SDC_Solver(itype.RADAU_IIA, num_stages, pscheme.PredictorScheme.IMPLICIT_EULER, Q_delta, V_mixed, diff_eq)

# plotters
timestep_plotter = plotters[0]
energy_plotter = plotters[1]
rejection_plotter = plotters[2]
energy_residual_plotter = plotters[-1]

# total energy variables
E_t = fem.assemble_scalar(E_form_c_n)
energy_plotter.save_state(0, E_t, "glob_energy")
E_t_arr = []
E_t_arr.append(E_t)
    
V_sub, map_c = V_mixed.sub(0).collapse()
not_converged = True

# prepare output files
path_name = f"output/xdmf_output/T_{T}_dt_{dt}_numcorrs_{args.n_corr}_{preconditioner_name}"
out_folder = Path(path_name)
out_folder.mkdir(parents=True, exist_ok=True)
file = XDMFFile(comm, out_folder / "output.xdmf", "w")
file.write_mesh(V_mixed.mesh)
c_out = u_n.sub(0)
V_out = fem.functionspace(V_mixed.mesh, ("Lagrange", 1))
output_fun = fem.Function(V_out)
output_fun.name = "composition_field"


#rejection counters
rejections = 0
rejections_residual_based = 0
rejections_energy_based = 0
steps = 0
#for plotting
residual_estimate = None
t=0

start_time = time.time()

while t < T:
    
    if comm_rank == 0:
        print(f"Current t={t}")
    
    while not_converged:
        
        # prediction step
        predicts = sdc_solver.predict(dt, u_n, t)
        

        for i in range(sdc_corrects):
            # correction step
            correction = sdc_solver.correct(u_n, predicts, dt, t, None)
            predicts = correction
            
            # update new_approx to get correct energy residual
            new_approx.x.array[:] = predicts[-1].x.array[map_c]
        
        new_approx.x.array[:] = predicts[-1].x.array[map_c]
        
        residual_estimate = chu.estimate_residual_energy_high_order(E_t_arr[-1], E_form_curr, dt, nodes.b, predicts, comm)
        
        # compute new dt and whether it converged on numerical accuracy
        if use_time_adaptivity:
            not_converged, dt_new = chu.compute_new_dt_residual(residual_estimate, dt, 5e-7, 1e-5)
            not_converged1, dt_new1 = chu.eval_condition(E_t_arr[-1], E_form_curr, dt, chu.condition_fun, chu.policy_fun, MPI.SUM, comm)
        else:
            not_converged, dt_new = False, dt
            not_converged1, dt_new1 = False, dt
        
        if not_converged1:
            rejections_energy_based += 1
            print(f"The energy stability property was violated in the inner loop at t={t} with dt={dt}.")
        if not_converged:
            rejections_residual_based += 1
            print(f"Residual property was violated in the inner loop at t={t} with dt={dt}.")
            
        # determine converged flag and the new dt_new that will be used either for the next time step or the current if it is flagged as not converged
        if not_converged1:
            dt_new = min(dt_new1, dt_new)
        not_converged = not_converged or not_converged1
        
        if not_converged:
            dt = dt_new   
            rejections += 1   
        
    
    energy_residual_plotter.save_state(t, residual_estimate, f"corr_{sdc_corrects}_{preconditioner_name}_dt_{dt}", {'label':f"correction {sdc_corrects}"})
        
        
    not_converged = True
    steps += 1
    attempts = 0
    
    # update time
    t += dt
    
    # plot timestep
    denominator = rejections if rejections > 0 else 1
    timestep_plotter.save_state(t, dt,f"corr_{sdc_corrects}_{preconditioner_name}_test_timestep_save", {'label':"dt"})
    rejection_plotter.save_state(t, rejections/steps, f"corr_{sdc_corrects}_{preconditioner_name}_rej_count", {'label':"#rejections/#total steps"})
    rejection_plotter.save_state(t, rejections_energy_based/denominator, f"corr_{sdc_corrects}_{preconditioner_name}_rej_count_dissipation", {'label':"#rejections (energy dissipation)/#total rejections"})
    rejection_plotter.save_state(t, rejections_residual_based/denominator, f"corr_{sdc_corrects}_{preconditioner_name}_rej_count_residual", {'label':"#rejections (residual)/#total rejections"})
    
    # update new timestep size
    dt = dt_new
    # make sure every run ends at T(or >T-1e-11)
    if t + dt > T:
        dt = T - t
        if dt < 1e-11:
            t = T
            
    # update solution!
    u_n.x.array[:] = predicts[-1].x.array[:]
    
    # write xdmf file 
    output_fun.interpolate(c_out)
    file.write_function(output_fun, t)
    
    # plot energy
    E_t = chu.compute_free_energy(E_form_c_n, comm, comm_rank)
    energy_plotter.save_state(t, E_t, f"corr_{sdc_corrects}_{preconditioner_name}", {'label':f"correction {sdc_corrects}"})
    E_t_arr.append(E_t)
    print(f"Energy diff: {E_t_arr[-2]-E_t_arr[-1]}")
    
    # sanity check, if the energy actually decreased
    assert E_t_arr[-2] >= E_t_arr[-1] or np.isclose(E_t_arr[-2], E_t_arr[-1], atol=1e-13)

    # Flushing the output ensures that the full output is written to the disk.
    file.flush()

end_time = time.time()
print(f"\nElapsed time: {end_time-start_time}")

file.close()
