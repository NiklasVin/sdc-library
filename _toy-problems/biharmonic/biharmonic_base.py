from abc import ABC, abstractmethod
import ufl
from mpi4py import MPI
import numpy as np
from dolfinx import mesh, fem, default_real_type
import basix.ufl as bufl
from sdc.utils.differential_equation import DifferentialEquation
import biharmonic_utils as biu
import time

class BiharmonicBase(ABC):
    
    def __init__(self):
        self.dirichlet_bcs = None
        self.num_corrects = 0
        self.adaptive_dt = False
        self.kappa = 1./1028.
    
    @abstractmethod
    def setup_solver(self, V_mixed, diff_eq, comm, u_exact, w_exact):
        pass
    
    @abstractmethod
    def time_stepping(self, dt, u_n, curr_t, sdcsolver, comm_rank):
        pass
    
    
    def compute_energy(self, curr_sol):
        u, v = ufl.split(curr_sol)
        E = 0.5*self.kappa*ufl.inner(ufl.grad(u), ufl.grad(u))*ufl.dx
        E_form = fem.form(E)
        return fem.assemble_scalar(E_form)
    
    def compute_energy_residual(self, E_prev, curr_predicts, butcher_b, curr_dt, kappa):
        # compute current energy
        new_u = curr_predicts[-1]
        E_curr = self.compute_energy(new_u)

        # estimate rhs
        def form_rhs(curr_sol):
            u, v = ufl.split(curr_sol)
            rhs_ufl = -(kappa**2) *ufl.inner(ufl.grad(v), ufl.grad(v)) * ufl.dx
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
    
    def run_simulation(self):
        comm = MPI.COMM_WORLD
        comm_rank = comm.Get_rank()

        args = biu.get_argument_parser().parse_args()
        n = args.n
        self.num_corrects = args.n_corrects
        self.adaptive_dt = args.adaptive_dt

        t = 0.0  # Start time
        self.T = 1    # End time
        num_steps = 1 << n  # Number of time steps
        dt = (self.T - t) / num_steps  # Time step size

        nx, ny = 100, 100
        domain = mesh.create_unit_square(comm, nx, ny, mesh.CellType.triangle)
        V = fem.functionspace(domain, ("Lagrange", 2))
        P1 = bufl.element("Lagrange", domain.basix_cell(), 2, dtype=default_real_type)
        V_mixed = fem.functionspace(domain, bufl.mixed_element([P1, P1]))
        
        # get initial values (and boundary conditions)
        u_exact_f, w_exact_f = biu.get_exact_u_w(self.kappa)
        u_exact = biu.ExactSolution(t, u_exact_f)
        w_exact = biu.ExactSolution(t, w_exact_f)
        
        
        # mixed variational formulation
        def g(u, v, un=None):
            return self.kappa * ufl.inner(ufl.grad(u[1]), ufl.grad(v[0])) * ufl.dx
        
        def f(u, v, un=None):
            return -ufl.inner(ufl.grad(u[0]), ufl.grad(v[1])) * ufl.dx - u[1]*v[1]*ufl.dx
        
        
        # set up Differential equation
        diff_eq = DifferentialEquation(f, None, {0: g}, None)
        
        # init sdc solver
        sdcsolver = self.setup_solver(V_mixed, diff_eq, comm, u_exact, w_exact)

        #initial values
        u_0 = fem.Function(V_mixed)
        u_0.sub(0).interpolate(u_exact)
        u_0.sub(1).interpolate(w_exact)

        # solution variable
        u_n = fem.Function(V_mixed)
        u_n.interpolate(u_0)
        u_0.x.scatter_forward()
        u_n.x.scatter_forward()
        
        curr_t = 0.0
        
        start_time = time.time()
        
        # time loop
        step = 0
        while step < num_steps or curr_t < self.T:
            curr_t, predicts = self.time_stepping(dt, u_n, curr_t, sdcsolver, comm_rank)
            step += 1

        end_time = time.time()
        
        if comm_rank == 0:
            print(f"\nElapsed time: {end_time-start_time}")

        # Compute L2 error and error at nodes
        V_ex = fem.functionspace(domain, ("Lagrange", 3))
        u_ex = fem.Function(V_ex)

        u_D = fem.Function(V)
        uh = predicts[-1]
        uh_sub = fem.Function(V)
        uh_sub.interpolate(uh.sub(0))
        u_exact.t = curr_t
        u_D.interpolate(u_exact)
        u_ex.interpolate(u_exact)
        u_D.x.scatter_forward()
        u_ex.x.scatter_forward()
        
        error_L2 = np.sqrt(
            domain.comm.allreduce(
                fem.assemble_scalar(fem.form((uh_sub - u_ex) ** 2 * ufl.dx)), op=MPI.SUM
            )
        )
        if domain.comm.rank == 0:
            print(f"L2-error: {error_L2:.2e}")
            
        # Compute values at mesh vertices
        error_max = domain.comm.allreduce(
            np.max(np.abs(uh_sub.x.array - u_D.x.array)), op=MPI.MAX
        )
        if domain.comm.rank == 0:
            print(f"Error_max: {error_max:.2e}")
