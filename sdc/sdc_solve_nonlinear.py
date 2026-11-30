from .utils.interpolation_nodes import *
from .predictor_schemes import PredictorScheme
from .utils.sdc_cache import Cache_Keys
from .solvers.nonlinear_solver import NonlinearSolver
from .sdc_solve import SDC_Solver
from .utils.differential_equation import DifferentialEquation
from .utils.dirichlet_bc import Dirichlet_BC
import ufl
from dolfinx import fem
from dolfinx.fem import petsc
from mpi4py import MPI

class Nonlinear_SDC_Solver(SDC_Solver):
    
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
    
    def __init__(self, integration_nodes:IntegrationType, num_stages:int, predictor_scheme:PredictorScheme, Q_delta, V:fem.FunctionSpace, diff_eq:DifferentialEquation, petsc_options=_petsc_options, mpi_comm:MPI.Comm=MPI.COMM_WORLD):
        """Initializes the Nonlinear SDC solver

        Args:
            integration_nodes (IntegrationType): What integration nodes to be used (i.e. the Runge-Kutta method)
            num_stages (int): Number of stages of the underlying Runge-Kutta method
            predictor_scheme (PredictorScheme): Predictor scheme that should be used
            Q_delta (list[list[float]]): Preconditioner matrix
            V (fem.FunctionSpace): Function space of the solution
            diff_eq (DifferentialEquation): Object of class Differential Equation that defines the problem to solve
            petsc_options (_type_, optional): Options for the petsc nonlinear solver. Defaults to _petsc_options.
            mpi_comm (MPI.Comm, optional): MPI communicator to be used. Defaults to MPI.COMM_WORLD.

        Raises:
            ValueError: If the parameters are not given as expected, the constructor throws an error
        """
        super().__init__(integration_nodes, num_stages, predictor_scheme, Q_delta, V, diff_eq, mpi_comm)
        self._petsc_options = petsc_options
        
    def predict(self, dt:float, x_0:fem.Function, t:float,  dirichlet_bcs:Dirichlet_BC = None):
        """
        Computes the predictor step of the SDC
        
        Parameters:
            dt (float): 
                current time step size
            x_0 (fem.Function):
                function holding the numerical solution of the last time step
            t (float):
                current simulation time
            dirichlet_bcs_fun:
                An object of type Dirichlet_BC. Can be None if none are imposed.<br>
        Returns:
            Array of predictions

        """
        
        if self._predictor_cache.initialized:
            return self._cached_predict(x_0, t, dt, dirichlet_bcs)
        
        u = fem.Function(self.V) # no TrialFunction since we have a nonlinear probelem in general (cf. https://jsdokken.com/dolfinx-tutorial/chapter2/nonlinpoisson_code.html)
        u.x.array[:] = x_0.x.array[:] # first guess
        u.x.scatter_forward()
        vs = ufl.TestFunctions(self.V)
            
        us = ufl.split(u)
        u_0 = fem.Function(self.V) # cache object!
        u_0.x.array[:] = x_0.x.array[:]
        u_0.x.scatter_forward()
        u_0s = ufl.split(u_0)
        
        
        source_terms_F, source_terms_G = self._init_source_terms()
        
        # we can assume that the part of the DifferentialEquation, dependent on the temporal derivative, we want to solve is of type: du/dt = f. We already have the weak form of f.
        # the predictor returns the full weak form
        sub_dt = fem.Constant(self.V.mesh, 0.0)
        weak_form = self.predictor(self.diff_eq, us, vs, source_terms_F, source_terms_G, sub_dt, u_0s)
        
        
        # prepare BCs
        u_D, dirichlet_bc = self._prepare_dirichlet_bc(dirichlet_bcs)
        # will be defined as the nonlinear problem
        problem = petsc.NonlinearProblem(weak_form, u=u, bcs = dirichlet_bc, petsc_options_prefix='predict', petsc_options=self._petsc_options)
        nls = NonlinearSolver(problem, u)
        
        # cache relevant variables
        self._predictor_cache.set_solver(None, nls)
        self._predictor_cache.add_cacheable(Cache_Keys.DT, sub_dt)
        self._predictor_cache.add_cacheable(Cache_Keys.U_D, u_D)
        self._predictor_cache.add_cacheable(Cache_Keys.U, u)
        self._predictor_cache.add_cacheable(Cache_Keys.SOURCE_TERM_F, source_terms_F)
        self._predictor_cache.add_cacheable(Cache_Keys.SOURCE_TERM_G, source_terms_G)
        self._predictor_cache.add_cacheable(Cache_Keys.U_0, u_0)
        self._predictor_cache.initialized = True
        
        # compute solution
        u_i = self._compute_substep_predicts(u_D, u, sub_dt, dt, t, nls, dirichlet_bcs, source_terms_F, source_terms_G)
            
        return u_i
           
    def correct(self, u_0 : fem.Function, u_k:list[fem.Function], dt:float, t:float, dirichlet_bcs:Dirichlet_BC):
        """Correction step

        Args:
            u_0 (fem.Function): initial value of current time step
            u_k (list[fem.Function]): current estimation of the numerical solution of all stages
            dt (float): Current dt
            t (float): Current t
            dirichlet_bcs (Dirichlet_BC): Dirichlet boundary conditions to be imposed
        """
        # prefer to use cached values
        if self._corrector_cache.initialized:
            return self._cached_correct(u_0, u_k, t, dt, dirichlet_bcs)
        
        # assuming delta_Q is a lower triangular matrix, it is possible to use forward substitution
        
        u = fem.Function(self.V)
        us = ufl.split(u)
        u_0s = ufl.split(u_0)
        vs = ufl.TestFunctions(self.V)
        u_ks = [ufl.split(u_ki) for u_ki in u_k]
        
        
        # ufl dt
        dt_ufl = fem.Constant(self.V.mesh, 0.0)
        dt_ufl.value = dt
        
        
        # prepare BCs
        u_D, dirichlet_bc = self._prepare_dirichlet_bc(dirichlet_bcs)
        
        # for every interpolation node, seperate source terms are necessary (due to different relative times)
        source_terms_F = []
        source_terms_G = []
        for _ in range(self.num_stages):
            src_F, src_G = self._init_source_terms()
            source_terms_F.append(src_F)
            source_terms_G.append(src_G)
        
        # cache variables for later
        self._corrector_cache.add_cacheable(Cache_Keys.U, u)
        self._corrector_cache.add_cacheable(Cache_Keys.U_0, u_0)
        self._corrector_cache.add_cacheable(Cache_Keys.U_K, u_k)
        self._corrector_cache.add_cacheable(Cache_Keys.SOURCE_TERM_F, source_terms_F)
        self._corrector_cache.add_cacheable(Cache_Keys.SOURCE_TERM_G, source_terms_G)
        self._corrector_cache.add_cacheable(Cache_Keys.U_D, u_D)
        self._corrector_cache.add_cacheable(Cache_Keys.DT, dt_ufl)
        
        
        # updated stages will be stored here
        u_kp1 = [None] * len(self.butcher_tableau.c)
        
        for idx, rel_dt in enumerate(self.butcher_tableau.c):
            # iterating over interpolation nodes
            F = self._build_correction_weak_form(idx, dt_ufl, u_0s, us, u_ks, u_kp1, source_terms_F, source_terms_G, vs)
            
            # nonlinear solve
            ## update boundary conditions and source term
            self._update_bc(dirichlet_bcs, u_D, t + rel_dt * dt)
            source_terms_F[idx].update_all_source_terms(t + rel_dt * dt)
            source_terms_G[idx].update_all_source_terms(t + rel_dt * dt)
            ## init nonlinear solver
            problem = petsc.NonlinearProblem(F, u=u, bcs = dirichlet_bc, petsc_options_prefix='correct', petsc_options=self._petsc_options)
            nls = NonlinearSolver(problem, u)
            nls.solve_problem(u)
            u.x.scatter_forward()
            ## store result
            u_kp1[idx] = fem.Function(self.V)
            u_kp1[idx].x.array[:] = u.x.array[:]
            
            # cache solver
            self._corrector_cache.set_solver(rel_dt, nls)
        
        # cache update
        self._corrector_cache.add_cacheable(Cache_Keys.U_KP1, u_kp1)
        self._corrector_cache.initialized = True
        
        return u_kp1