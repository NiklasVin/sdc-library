import sdc.sdc_solve as ssolve
import sdc.mlsdc_layer as ssolve
from sdc.utils.interpolation_nodes import RadauIIA, IntegrationType
from biharmonic_base import BiharmonicBase
from sdc.mlsdc_layer import MLSDC_Solver
from sdc.predictor_schemes import PredictorScheme
from sdc.utils.preconditioners import lu_predonditioner
from dolfinx import fem, mesh
from sdc.utils.dirichlet_bc import Dirichlet_BC

class Biharmonic_MLSDC(BiharmonicBase):
    
    def __init__(self):
        super().__init__()
        self.dirichlet_bcs = None
        self.num_cycles = 2
        
    def setup_solver(self, V_mixed, diff_eq, comm, u_exact, w_exact):
        num_levels = 2
        num_stages = 2
        num_corrects_per_level = [2,2]
        Q_delta = lu_predonditioner(IntegrationType.RADAU_IIA.value(num_stages).A)
        
        mlsdcsolver = MLSDC_Solver(num_levels, IntegrationType.RADAU_IIA, num_stages, PredictorScheme.IMPLICIT_EULER, Q_delta, V_mixed, diff_eq, mpi_comm=comm)
        
        V_levels = mlsdcsolver.get_all_function_spaces()
        
        domain = V_mixed.mesh
        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_connectivity(fdim, tdim)
        boundary_facets = mesh.exterior_facet_indices(domain.topology)
        
        
        self.dirichlet_bcs = []
        for V_level in V_levels:
            dofs_bc_u = fem.locate_dofs_topological(V_level.sub(0), fdim, boundary_facets)
            dofs_bc_w = fem.locate_dofs_topological(V_level.sub(1), fdim, boundary_facets)
            self.dirichlet_bcs.append(Dirichlet_BC({0:[(dofs_bc_u, u_exact)], 1: [(dofs_bc_w, w_exact)]}))
        
        mlsdcsolver.set_dirichlet_bcs(self.dirichlet_bcs)
        
        mlsdcsolver.set_sweep_count_per_level(num_corrects_per_level)

        return mlsdcsolver
    
    def time_stepping(self, dt, u_n, curr_t, sdcsolver:MLSDC_Solver, comm_rank):
        
        u = sdcsolver.compute_mlsdc_step(dt, u_n, curr_t, self.num_cycles)
        u_n.x.array[:] = u[-1].x.array[:]
        u_n.x.scatter_forward()
        curr_t = curr_t + dt
        if comm_rank == 0:
            print(f"                           ", end="\r", flush=True)
            print(f"Current time: {curr_t}", end="\r", flush=True)
            
        return curr_t, [u_n]


if __name__ == "__main__":
    bih = Biharmonic_MLSDC()
    bih.run_simulation()