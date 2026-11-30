from .utils.interpolation_nodes import *
from .predictor_schemes import PredictorScheme
from .utils.sdc_cache import SDC_Cache, Cache_Keys
from .solvers.solver import Solver
from .utils.differential_equation import DifferentialEquation
from .utils.dirichlet_bc import Dirichlet_BC
from .utils.source_terms import Source_Terms
import ufl
from dolfinx import fem
from mpi4py import MPI
from abc import ABC, abstractmethod

class SDC_Solver(ABC):
    
    def __init__(self, integration_nodes:IntegrationType, num_stages:int, predictor_scheme:PredictorScheme, Q_delta, V:fem.FunctionSpace, diff_eq:DifferentialEquation, mpi_comm:MPI.Comm=MPI.COMM_WORLD):
        """Initializes the abstract SDC solver

        Args:
            integration_nodes (IntegrationType): What integration nodes to be used (i.e. the Runge-Kutta method)
            num_stages (int): Number of stages of the underlying Runge-Kutta method
            predictor_scheme (PredictorScheme): Predictor scheme that should be used
            Q_delta (list[list[float]]): Preconditioner matrix
            V (fem.FunctionSpace): Function space of the solution
            diff_eq (DifferentialEquation): Object of class Differential Equation that defines the problem to solve
            mpi_comm (MPI.Comm, optional): MPI communicator to be used. Defaults to MPI.COMM_WORLD.

        Raises:
            ValueError: If the parameters are not given as expected, the constructor throws an error
        """
        self.num_stages = num_stages
        self.butcher_tableau = integration_nodes.value(num_stages)
        self.predictor = predictor_scheme.value
        
        # check if the preconditioner matrix Q_delta is compatible with the integrator
        if Q_delta.shape[0] != self.butcher_tableau.A.shape[0] and Q_delta.shape[1] != self.butcher_tableau.A.shape[1]:
            raise ValueError("Q_delta does not match the shape of the matrix A of the given Butcher tableau")
        self.Q_delta = Q_delta
        self.dQ = self.butcher_tableau.A - self.Q_delta
        self.V = V
        self._comm = mpi_comm
        self._taus:list[fem.Function] = None # injectable later
        # cache to reduce recomputations
        self._corrector_cache = SDC_Cache()
        self._predictor_cache = SDC_Cache()
        self.diff_eq = diff_eq
        
        
    @abstractmethod
    def correct(self, u_0, u_k, dt, t:float, dirichlet_bcs:Dirichlet_BC):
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
        pass
        
    
    @abstractmethod
    def predict(self, dt:float, x_0:fem.Function, t:float, dirichlet_bcs:Dirichlet_BC = None):
        """Correction step

        Args:
            u_0 (fem.Function): initial value of current time step
            u_k (list[fem.Function]): current estimation of the numerical solution of all stages
            dt (float): Current dt
            t (float): Current t
            dirichlet_bcs (Dirichlet_BC): Dirichlet boundary conditions to be imposed
        """
        pass
    
        
    def _prepare_dirichlet_bc(self, dirichlet_bcs:Dirichlet_BC):
        """Prepares the dirichlet boundaries by defining the corresponding boundary functions (fem.Function)

        Args:
            dirichlet_bcs (Dirichlet_BC): Dirichlet Boundary values

        Returns:
            (list[fem.Function], list[fem.dirichletbc]): _description_
        """
        if dirichlet_bcs is None:
            return None, []
        else:                
            u_Ds = []
            bcs = []
            
            number_subspaces = self.V.num_sub_spaces
            
            if number_subspaces == 0:
                # 0 for non-mixed function space!
                for idx, (dofs, fun) in enumerate(dirichlet_bcs.get_bc(0)):
                    if not (dofs is None and fun is None):
                        u_D = fem.Function(self.V)
                        u_D.interpolate(fun)
                        u_D.x.scatter_forward()
                        bc = fem.dirichletbc(u_D, dofs)
                        u_Ds.append(u_D)
                        bcs.append(bc)
                        dirichlet_bcs.register_u_D(u_D, 0, idx)
            else:
                # mixed function space
                for idx in range(number_subspaces):
                    for idx_fun, (dofs, fun) in enumerate(dirichlet_bcs.get_bc(idx)):
                        if not (dofs is None and fun is None):
                            u_D = fem.Function(self.V)
                            u_D.sub(idx).interpolate(fun)
                            u_D.x.scatter_forward()
                            bc = fem.dirichletbc(u_D, dofs)
                            u_Ds.append(u_D)
                            bcs.append(bc)
                            dirichlet_bcs.register_u_D(u_D, idx, idx_fun)
                            
            return u_Ds, bcs
    
    def _update_bc(self, dirichlet_bcs:Dirichlet_BC, u_Ds:list[fem.Function], new_t:float):
        """Updates the dirichlet boundaries to the new time 

        Args:
            dirichlet_bcs (Dirichlet_BC): Dirichlet bcs that are imposed
            u_Ds (list[fem.Function]): List of dirichlet boundary functions
            new_t (float): current/new time
        """
        if dirichlet_bcs is None:
            return 
        else:
            if not isinstance(u_Ds, list):
                u_Ds = [u_Ds]
            
            # assume there are sufficient dirichlet_fun and dirichlet_bcs (for the general mixed case)
            for u_D in u_Ds:
                subspace, dirichlet_f = dirichlet_bcs.get_function_of_u_D(u_D)
                # update the dirichlet function to new t
                dirichlet_f.t = new_t
                if self.V.num_sub_spaces == 0:
                    u_D.interpolate(dirichlet_f)
                else:
                    u_D.sub(subspace).interpolate(dirichlet_f)
                u_D.x.scatter_forward()
            
    def _init_source_terms(self):
        """Initializes the source terms for all sub spaces that specified a source term in diff_eq

        Returns:
            tuple: Returns a tuple of type Source_Term: (source_terms_F, source_terms_G), where source_terms_F are the source terms for the algebraic part, and the second entry of the differential part
        """
        length_arrays = self.V.num_sub_spaces
        if length_arrays == 0:
            length_arrays = 1
            
        # for every stage, num_subspaces source terms are defined
        source_terms_F = Source_Terms()
        source_terms_G = Source_Terms()
        
        for subspace_idx in range(length_arrays):
            # for algebraic part
            source_term = self.diff_eq.get_source_term_F(subspace_idx)
            if source_term is not None:
                # create an actual function
                f = fem.Function(self.V)
                source_terms_F.add_source_term(f, source_term, subspace_idx) # directly wire the fem.Function to the callable
                
            # for differential part
            source_term = self.diff_eq.get_source_term_G(subspace_idx)
            if source_term is not None:
                # create an actual function
                f = fem.Function(self.V)
                source_terms_G.add_source_term(f, source_term, subspace_idx) # directly wire the fem.Function to the callable
            
                
        return source_terms_F, source_terms_G
    
    
    def _build_correction_weak_form(self, idx:int, dt_ufl:fem.Constant, u_0s, us, u_ks, u_kp1:list, source_functions_G:list[Source_Terms], source_functions_F:list[Source_Terms], vs):
        """Builds the full weak form of the correction step (i.e. add SDC time integration to the spatial discretization)

        Args:
            idx (int): Index of the stage for which the correction weak form is defined
            dt_ufl (fem.Constant): ufl_dt defining the relative time step size
            u_0s (_type_): the split fem.Function of the initial value of the current time step
            us (_type_): the split fem.Function to which the solution should be written to
            u_ks (_type_): the split fem.Function of the current approximation of stage idx
            u_kp1 (list): a list, where the weak forms of the new approximations are in
            source_functions_G (list[Source_Terms]): The source terms for the differential part
            source_functions_F (list[Source_Terms]): The source terms for the algebraic part
            vs (_type_): the test functions

        Returns:
            _type_: ufl expression of the weak form of the correction equation of stage idx
        """
        
        # weak form of rhs
        rhs = 0
        # weak form of lhs
        lhs = 0
        # differential part (G) of the DifferentialEquation
        for subspace_idx, G in self.diff_eq.get_G().items():
            # rhs only changed for the respective subspace
            rhs = rhs + ufl.inner(u_0s[subspace_idx], vs[subspace_idx]) * ufl.dx
            for dQ_ij, u_k_js, source_fun_Gj in zip(self.dQ[idx], u_ks, source_functions_G):
                #add source term manually
                f_j, _ = source_fun_Gj.get_source_term(subspace_idx)
                if f_j is None:
                    rhs = rhs + dt_ufl * dQ_ij * G(u_k_js, vs, u_k_js) # compare to caclovic representation
                else:
                    rhs = rhs + dt_ufl * dQ_ij * (G(u_k_js, vs, u_k_js) + ufl.inner(f_j, vs[subspace_idx]) * ufl.dx)
                

            lhs = lhs + ufl.inner(us[subspace_idx], vs[subspace_idx]) * ufl.dx
            for j in range(idx):
                u_kp1s = ufl.split(u_kp1[j])
                # add source term manually again
                f_j, _ = source_functions_G[j].get_source_term(subspace_idx)
                if f_j is None:
                    lhs = lhs - dt_ufl * self.Q_delta[idx][j] * G(u_kp1s, vs, u_ks[j]) # compare to caclovic paper
                else:
                    lhs = lhs - dt_ufl * self.Q_delta[idx][j] * (G(u_kp1s, vs, u_ks[j]) + ufl.inner(f_j, vs[subspace_idx]) * ufl.dx)
                    
            # add source term
            f_j, _ = source_functions_G[idx].get_source_term(subspace_idx)
            # introduce the unknown (i.e. the diagonal of the matrix vector multiplication)
            if f_j is None:
                lhs = lhs - dt_ufl * self.Q_delta[idx][idx] * G(us, vs, u_ks[idx])
            else:
                lhs = lhs - dt_ufl * self.Q_delta[idx][idx] * (G(us, vs, u_ks[idx]) + ufl.inner(f_j, vs[subspace_idx]) * ufl.dx)
            
        
        # inject tau if possible (mlsdc)
        if self._taus is not None:
            rhs = self._inject_tau(rhs, vs, self._taus[idx])
            
        
        # add algebraic part idx
        if self.diff_eq.get_F() is not None:
            lhs = lhs + (self.diff_eq.get_F())(us, vs, u_ks[idx])
            # add source terms from source_functions_f
            for subspace_idx in source_functions_F[idx].get_source_term_subspaces():
                f, _ = source_functions_F[idx].get_source_term(subspace_idx)
                lhs = lhs + ufl.inner(f, vs[subspace_idx]) * ufl.dx
        
        return rhs-lhs
        
        
    def _compute_substep_predicts(self, u_D:list[fem.Function], u:fem.Function, sub_dt:fem.Constant, dt:float, t:float, solver:Solver, dirichlet_bcs:Dirichlet_BC, source_terms_F:Source_Terms, source_terms_G:Source_Terms):
        """Computes the predicts for all substeps

        Args:
            u_D (list[fem.Function]): list of the fem.Function that define the dirichlet boundaries
            u (fem.Function): Function to which the solution is written to
            sub_dt (fem.Function): sub_dt describing the relative dt for each stage
            dt (float): current dt
            t (float): current t
            solver (Solver): Solver object
            dirichlet_bcs (Dirichlet_BC): Dirichlet_BC object
            source_terms_F (Source_Terms): _description_
            source_terms_G (Source_Terms): _description_

        Returns:
            list[fem.Function]: Returns a list of the predictions of all stages
        """
        u_i = [None] * len(self.butcher_tableau.c) # predictions will be stored in here
        for idx, rel_dt in enumerate(self.butcher_tableau.c):
            self._update_bc(dirichlet_bcs, u_D, t + rel_dt * dt)
            sub_dt.value = rel_dt * dt
            
            # update source terms
            source_terms_F.update_all_source_terms(t+rel_dt*dt)
            source_terms_G.update_all_source_terms(t+rel_dt*dt)
            
            solver.solve_problem(u)
            u.x.scatter_forward()
            u_i[idx] = fem.Function(self.V)
            u_i[idx].x.array[:] = u.x.array[:]
            u_i[idx].x.scatter_forward()
            
        return u_i
    
    def _cached_predict(self, u_0:fem.Function, t:float, dt:float, dirichlet_bcs:Dirichlet_BC):
        """Computes a cached predict

        Args:
            u_0 (fem.Function): Initial value of the current time step
            t (float): current t
            dt (float): current dt
            dirichlet_bcs (Dirichlet_BC): _description_

        Returns:
            list[fem.Function]: Returns a list of the predictions of all stages
        """
        sub_dt = self._predictor_cache.get_cacheable(Cache_Keys.DT)
        u_D = self._predictor_cache.get_cacheable(Cache_Keys.U_D)
        u = self._predictor_cache.get_cacheable(Cache_Keys.U)
        source_terms_F = self._predictor_cache.get_cacheable(Cache_Keys.SOURCE_TERM_F)
        source_terms_G = self._predictor_cache.get_cacheable(Cache_Keys.SOURCE_TERM_G)
        u_0_cached = self._predictor_cache.get_cacheable(Cache_Keys.U_0)
        if u_0_cached is not u_0:
            u_0_cached.x.array[:] = u_0.x.array[:]
        u.x.array[:] = u_0.x.array[:] # just to make sure after a failed iteration, it resets to a reasonable state (for nonlinear solver)
        u_0_cached.x.scatter_forward()
        u.x.scatter_forward()
        solver:Solver = self._predictor_cache.get_solver(None)
        u_i = self._compute_substep_predicts(u_D, u, sub_dt, dt, t, solver, dirichlet_bcs, source_terms_F, source_terms_G)
            
        return u_i

    def enable_mlsdc(self, tau):
        """If called, the solver adds the FAS term tau to the weak form

        Args:
            tau (list[fem.Function]): List of functions defining FAS terms for each stage
        """
        self._taus = tau

    def _inject_tau(self, rhs, vs, tau):
        """Injects tau (for the full approximation scheme)

        Args:
            rhs (_type_): current ufl expression of the rhs
            vs (_type_): Test functions
            tau (_type_): fas correction
        """
        taus = ufl.split(tau)
        for taui, vi in zip (taus, vs):
            rhs = rhs + ufl.inner(taui,vi)*ufl.dx
        return rhs
    
        
    def _cached_correct(self, u_0, u_k, t, dt, dirichlet_bcs:Dirichlet_BC):
        """Computes the cached correct

        Args:
            u_0 (fem.Function): Initial value of the current time step
            u_k (list[fem.Function]): Current approximation of all stages
            t (float): current t
            dt (float): current dt
            dirichlet_bcs (Dirichlet_BC): _description_

        Returns:
            _type_: _description_
        """
        u_0_cache = self._corrector_cache.get_cacheable(Cache_Keys.U_0)
        u_k_cache = self._corrector_cache.get_cacheable(Cache_Keys.U_K)
        source_terms_F:list[Source_Terms] = self._corrector_cache.get_cacheable(Cache_Keys.SOURCE_TERM_F)
        source_terms_G:list[Source_Terms] = self._corrector_cache.get_cacheable(Cache_Keys.SOURCE_TERM_G)
        u_D = self._corrector_cache.get_cacheable(Cache_Keys.U_D)
        u = self._corrector_cache.get_cacheable(Cache_Keys.U)
        u_kp1 = self._corrector_cache.get_cacheable(Cache_Keys.U_KP1)
        dt_ufl = self._corrector_cache.get_cacheable(Cache_Keys.DT)
        dt_ufl.value = dt # update dt wired to weak form to allow time adaptivity
        
        if u_0 is not u_0_cache:
            u_0_cache.x.array[:] = u_0.x.array[:]
            u_0_cache.x.scatter_forward()
        
        for u_ki_cache, u_ki in zip(u_k_cache, u_k):
            if u_ki_cache is not u_ki:
                u_ki_cache.x.array[:] = u_ki.x.array[:]
                u_ki_cache.x.scatter_forward()
        
        for idx, rel_dt in enumerate(self.butcher_tableau.c):
            source_terms_F[idx].update_all_source_terms(t + dt*rel_dt)
            source_terms_G[idx].update_all_source_terms(t + dt*rel_dt)
            
        # compute result
        for idx, rel_dt in enumerate(self.butcher_tableau.c):
            self._update_bc(dirichlet_bcs, u_D, t + dt * rel_dt)
            solver:Solver = self._corrector_cache.get_solver(rel_dt)
            solver.solve_problem(u)
            u.x.scatter_forward()
            ## store result
            u_kp1[idx].x.array[:] = u.x.array[:]
            u_kp1[idx].x.scatter_forward()
        return u_kp1