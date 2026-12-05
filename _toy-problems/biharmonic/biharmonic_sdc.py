import sdc.sdc_solve_nonlinear as nlssolve
from sdc.predictor_schemes import PredictorScheme
from sdc.utils.interpolation_nodes import IntegrationType
import sdc.utils.preconditioners as prec
from biharmonic_base import BiharmonicBase
from dolfinx import fem, mesh
from sdc.utils.dirichlet_bc import Dirichlet_BC
from sdc.utils.plotter import Plotter
from biharmonic_utils import compute_new_dt_residual
import numpy as np

class Biharmonic_SDC(BiharmonicBase):
    
    def __init__(self):
        super().__init__()
        self.num_stages = 2
        butcher = IntegrationType.RADAU_IIA.value(self.num_stages)
        self.Q_delta = prec.lu_predonditioner(butcher.A)
        
        name_q_delta = "lu2x2"
        self.e_res_plotter = Plotter("output", "biharmonic", f"e_res/{name_q_delta}")
        self.e_plotter = Plotter("output", "biharmonic", f"e_tot/{name_q_delta}")
        self.dt_plotter = Plotter("output", "biharmonic", f"dt/{name_q_delta}")
        self.rejection_plotter = Plotter("output", "biharmonic", f"rejections_residual/{name_q_delta}")
        
        self.E_curr = -1
        self.curr_dt = -1
        
    def setup_solver(self, V_mixed:fem.FunctionSpace, diff_eq, comm, u_exact, w_exact):
        # setup nonlinear sdc solver
        sdcsolver = nlssolve.Nonlinear_SDC_Solver(
            IntegrationType.RADAU_IIA, 
            self.num_stages, 
            PredictorScheme.IMPLICIT_EULER, 
            self.Q_delta, 
            V_mixed,
            diff_eq,
            mpi_comm=comm
        )
        domain = V_mixed.mesh
        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_connectivity(fdim, tdim)
        boundary_facets = mesh.exterior_facet_indices(domain.topology)
        
        # get dofs for each subspace
        dofs_bc_u = fem.locate_dofs_topological(V_mixed.sub(0), fdim, boundary_facets)
        dofs_bc_w = fem.locate_dofs_topological(V_mixed.sub(1), fdim, boundary_facets)
        # dirichlet bcs
        self.dirichlet_bcs = Dirichlet_BC({0: [(dofs_bc_u, u_exact)], 1: [(dofs_bc_w, w_exact)]})
        
        
        return sdcsolver
    
    def time_stepping(self, dt, u_n:fem.Function, curr_t, sdcsolver: nlssolve.Nonlinear_SDC_Solver, comm_rank):
        """Time loop
        """
        if self.curr_dt == -1:
            self.curr_dt = dt
        if self.E_curr < 0:
            self.E_curr = self.compute_energy(u_n)
        
        if curr_t + self.curr_dt > self.T:
            self.curr_dt = self.T - curr_t
        
        not_converged = True
        E_tmp = 0
        E_prev = 0
        rejections_per_time_step = 0
        new_dt = dt
        rollback = fem.Function(u_n.function_space)
        rollback.x.array[:] = u_n.x.array[:]
        while not_converged:
            # compute prediction sweeps
            predicts = sdcsolver.predict(self.curr_dt, u_n, curr_t, self.dirichlet_bcs)
            for p in predicts:
                p.x.scatter_forward()
                
            # compute correction sweeps
            for _ in range(self.num_corrects):
                correction = sdcsolver.correct(u_n, predicts, self.curr_dt, curr_t, self.dirichlet_bcs)
                predicts = correction
                for p in predicts:
                    p.x.scatter_forward()
            
            if self.adaptive_dt:
                # modify time step dependent on energy dissipation residual
                E_tmp = self.E_curr
                self.E_curr, residual = self.compute_energy_residual(self.E_curr, predicts, sdcsolver.butcher_tableau.b, self.curr_dt, self.kappa)
                not_converged, new_dt = compute_new_dt_residual(residual, self.curr_dt, 5e-7, 1e-5)
                if not_converged:
                    # residual too large --> reject time step
                    self.E_curr = E_tmp
                    self.curr_dt = new_dt
                    print(f"not converged; residual: {residual}, new_dt={new_dt}")
                    # roll back to initial state
                    u_n.x.array[:] = rollback.x.array[:]
                    rejections_per_time_step += 1
                else:
                    E_prev = E_tmp
            else:
                E_prev = self.E_curr
                self.E_curr, residual = self.compute_energy_residual(self.E_curr, predicts, sdcsolver.butcher_tableau.b, self.curr_dt, self.kappa)
                not_converged = False
                new_dt = dt
        
        # here, no fallback to Eyre's osm is implemented - however this was not necessary for the experiments
        if E_prev < self.E_curr and not np.isclose(E_prev, self.E_curr, atol = 1e-14):
            raise RuntimeError("Energy dissipation violated")
        self.e_res_plotter.save_state(curr_t, residual, f"corrections_{self.num_corrects}", {'label':f"corrects={self.num_corrects}"})
        self.e_plotter.save_state(curr_t, E_prev-self.E_curr, f"corrections_{self.num_corrects}", {'label':f"corrects={self.num_corrects}"})
        self.dt_plotter.save_state(curr_t, self.curr_dt, f"corrections_{self.num_corrects}")
        self.rejection_plotter.save_state(curr_t, rejections_per_time_step, f"corrections_{self.num_corrects}")
        
        #update solution and time
        u_n.x.array[:] = predicts[-1].x.array[:]
        u_n.x.scatter_forward()
        curr_t = curr_t + self.curr_dt
        if new_dt > dt:
            new_dt = dt
        self.curr_dt = new_dt
        
        
        print(f"                           ", end="\r", flush=True)
        print(f"Current time: {curr_t}", end="\r", flush=True)
        
        return curr_t, predicts

if __name__ == "__main__":
    bih = Biharmonic_SDC()
    bih.run_simulation()
