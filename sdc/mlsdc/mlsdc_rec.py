from .. import sdc_solve
from .mlsdc_restriction_operation import L2_Projector
from .fas import FAS_solver

from mpi4py import MPI
import ufl
import basix.ufl as bufl
from dolfinx import fem
from petsc4py import PETSc
import numpy as np
import warnings
from sdc.utils.differential_equation import DifferentialEquation
from sdc.utils.dirichlet_bc import Dirichlet_BC

class MLSDC_Rec():
    
    
    def __init__(self, sdc_solver:sdc_solve.SDC_Solver, level, next_level=None):
        self.sdc_solver= sdc_solver
        self.V = self.sdc_solver.V
        self.level= level
        # this does the restriction efficiently (here L2 projection)
        self.restriction_operator = L2_Projector()
        # holds the next recursion level
        self.next_level:MLSDC_Rec = next_level
        self.num_stages = self.sdc_solver.num_stages
        # "caching" for faster performance
        # this is for the tau of the full approximation scheme
        self.tau_functions:list[fem.Function] = [fem.Function(self.V) for _ in range(self.num_stages)]
        # this holds the numerical solution of the current level
        self.u_ls:list[fem.Function] = [fem.Function(self.V) for _ in range(self.num_stages)]
        # this essentially holds f(u_li), i.e. the value of the evaluated right hand side with the current approximation u_li
        self.fas_results:list[fem.Function] = [fem.Function(self.V) for _ in range(self.num_stages)]
        # this is the value before it is modified by the coarsening cycle
        self.u_ls_tilde:list[fem.Function] = [fem.Function(self.V) for _ in range(self.num_stages)]
        # this is the initial value for the SDC correction iteration
        self.x_0_coarse = fem.Function(self.V)
        # a dummy variable that is used for interpolation
        self.itp_fun = fem.Function(self.V)
        self.Qf_us_restricted = [fem.Function(self.V) for _ in range(self.num_stages)]
        self.Qfs = [fem.Function(self.V) for _ in range(self.num_stages)]
        self.Qfm1s = None
        # stores the dofs of a given subspace
        self.subspace_dofs = {}
        
        # boundary condition related variables
        self.dirichlet_bcs:Dirichlet_BC = None
        
        # fas solver to evaluate the rhs(u) of known u
        self.fas_solver = FAS_solver(self.V, self.sdc_solver.diff_eq)
        
        self.no_corrections = 1 # can be changed later
        
        # enable mlsdc in the sdc solver
        self.sdc_solver.enable_mlsdc(self.tau_functions)
        
    
    def set_dirichlet_bcs(self, dirichlet_bcs:list[Dirichlet_BC]):
        self.dirichlet_bcs = dirichlet_bcs[0]
        if self.next_level is not None:
            self.next_level.set_dofs_boundary(dirichlet_bcs[1:])
            
    def set_sweep_count_per_level(self, sweeps_per_level:list[int]):
        """Sets the number of sweeps per level, where [0] is assumed to be the finest grid

        Args:
            sweeps_per_level (list[int]): Defines the number of sweeps to be done per level
        """
        self.no_corrections = sweeps_per_level[0]
        if self.next_level is not None:
            self.next_level.set_sweep_count_per_level(sweeps_per_level[1:])
        
    
    def compute_mlsdc_recursive(self, x_0_fine:fem.Function, u_lsm1:list[fem.Function], tau_lsm1:list[fem.Function], f_lm1:list[fem.Function], dt:float, t:float):
        """ Computes the MLSDC step on a coarser level as described in _A multi-level spectral deferred correction method_ by _R. Speck et al._

        Args:
            x_0_fine (fem.Function): The "initial" value of the current time step
            u_lsm1 (list[fem.Function]): The finer grid approximation of the sought numerical solution with the s intermediate solutions from the quadrature nodes
            tau_lsm1 (list[fem.Function]): The finer grid tau of the full approximation scheme
            f_lm1 (list[fem.Function]): The finer grid evaluation of the rhs with the current numerical approximation f(u)
            dt (float): current time step
            t (float): current simulation time
            f_source (_type_): A callable object taking spatial coordinates defining the source term of the rhs. The object must have an attribute named t.
            dirichlet_bcs (_type_): A callable object taking spatial coordinates defining the dirichlet boundary conditions. The object must have an attribute named t.

        Returns:
            list[fem.Function]: The corrected numerical approximation from the current level
        """
        # get the coarse x_0
        self.restriction_operator.compute_L2(x_0_fine, self.x_0_coarse)
        
        ## Coarsening phase
        
        # a) restrict u_kp1_lm1 to u_kp1_l (!for all s intermediate results)
        for u_lm1, u_l, u_l_tilde in zip(u_lsm1, self.u_ls, self.u_ls_tilde):
            # here, the restriction operator is the L2 projection
            self.restriction_operator.compute_L2(u_lm1, u_l)
            # save u_ls_tilde for later!
            u_l_tilde.x.array[:] = u_l.x.array[:]
            u_l_tilde.x.scatter_forward()
        
        # b) compute fas correction
        self.compute_fas_correction(tau_lsm1, f_lm1, self.u_ls, dt, t)
        # solution is in self.tau_functions -> "source term" is already updated and needs no special treatment in the sdc solver
        
        # c) do no_corrections sweeps with fas correction 
        res = self.sdc_solver.correct(self.x_0_coarse, self.u_ls, dt, t, self.dirichlet_bcs)
        for _ in range(1, self.no_corrections):
            res = self.sdc_solver.correct(self.x_0_coarse, res, dt, t, self.dirichlet_bcs)
        
        for resi, u_li in zip(res, self.u_ls):
            # do not overwrite self.u_ls to keep the hard-wired ufl forms
            u_li.x.array[:] = resi.x.array[:]
            u_li.x.scatter_forward()
        
        # if u_lsp1 is None, the current level is the coarsest and is therefore excluded from the refinement phase. It just needs to return the difference of the two functions that is interpolated in the refined level
        if self.next_level is not None:
        
            # return value: u-u_tilde !! (-> only interpolate necessary later)
            u_lsp1 = self.next_level.compute_mlsdc_recursive(x_0_fine, self.u_ls, self.tau_functions, self.fas_results, dt, t)
        
            ## Refinement phase
            # a) interpolate from u_kp1_l to u_kp1_lm1
            for u_l, u_lp1 in zip(self.u_ls, u_lsp1):
                if self.V.num_sub_spaces > 0:
                    for sub_idx in range(self.V.num_sub_spaces):
                        self.itp_fun.sub(sub_idx).interpolate(u_lp1.sub(sub_idx))
                else:
                    self.itp_fun.interpolate(u_lp1)
                
                u_l.x.array[:] = u_l.x.array[:] + self.itp_fun.x.array[:]
                u_l.x.scatter_forward()
            
            # b) compute no_corrections sweeps with updated u and fas correction
            res = self.sdc_solver.correct(self.x_0_coarse, self.u_ls, dt, t, self.dirichlet_bcs)
            for _ in range(1, self.no_corrections):
                res = self.sdc_solver.correct(self.x_0_coarse, res, dt, t, self.dirichlet_bcs)
            for resi, u_li in zip(res, self.u_ls):
                # do not overwrite self.u_ls to keep the hard-wired ufl forms
                u_li.x.array[:] = resi.x.array[:]
                u_li.x.scatter_forward()
        
        # compute the difference required in the finer level
        for s in range(self.num_stages):
            self.u_ls[s].x.array[:] = self.u_ls[s].x.array[:] - self.u_ls_tilde[s].x.array[:]
            self.u_ls[s].x.scatter_forward()
        
        return self.u_ls
        
    
    def compute_fas_correction(self, tau_lm1s:list[fem.Function], f_lm1:list[fem.Function], u_l:list[fem.Function], dt:float, curr_t:float):
        """Computes the tau of the full approximation scheme (see _A multi-level spectral deferred correction method_ by _R. Speck et al._)

        Args:
            tau_lm1s (list[fem.Function]): tau of the finer grid
            u_lm1 (list[fem.Function]): numerical approximation of the next finer grid
            f_lm1 (list[fem.Function]): The finer grid evaluation of the rhs with the current numerical approximation f(u)
            u_l (list[fem.Function]): the numerical approximation of the current level
            dt (float): Current time step
        """
        Q = self.sdc_solver.butcher_tableau.A
        c = self.sdc_solver.butcher_tableau.c   
        
        # this needs careful consideration since, in general, the problem is a mixed fem formulation, there are both time dependent and independent equations
        # the computation of tau must be done for each subspace! Time-dependent equations use the computation of tau as in R. Speck's "A multi-level spectral deferred correction method"
        # while time-independent equations, use the "standard" FAS computation, see e.g. V. E. Henson's "Multigrid Methods for Nonlinear Problems: An Overview"
        
        # get function value of rhs
        for idx, fas_res, u in zip(range(self.num_stages), self.fas_results, u_l):
            fas_res.x.array[:] = self.fas_solver.compute(u, curr_t+dt*c[idx], self.sdc_solver.diff_eq).x.array[:]
            fas_res.x.scatter_forward()
            
        if self.Qfm1s is None: # init cache
            self.Qfm1s = [fem.Function(f_lm1[0].function_space) for _ in range(self.num_stages)]
        
        # compute RQ_lm1F_lm1(U_lm1)
        self._compute_dt_times_Q_times_F(Q, f_lm1, self.Qfm1s, dt)
        for f_us_restricted_i, Qfm1i in zip(self.Qf_us_restricted, self.Qfm1s):
            self.restriction_operator.compute_L2(Qfm1i, f_us_restricted_i)
            
        # compute Q_lF_l(RU_lm1)
        self._compute_dt_times_Q_times_F(Q, self.fas_results, self.Qfs, dt)
        
        # compute tau_l: just combining all components
        tau_fun = fem.Function(u_l[0].function_space) # tau has the same function space as u
        for idx, Qfm1i, Qfi, tau_f in zip(range(self.num_stages), self.Qf_us_restricted, self.Qfs, self.tau_functions):
            # since all operations are linear, and all Qfm1li, Qfi and tau_restricted_i have the same functionspace, this direct dof computation is allowed
            tau_f.x.array[:] = Qfm1i.x.array[:] - Qfi.x.array[:] # ! no multiplication with dt necessary since it is already incorporated in Qfi and Qfm1i
            # restrict and add tau_lm1 (if available)
            if tau_lm1s is not None:
                self.restriction_operator.compute_L2(tau_lm1s[idx], tau_fun)
                tau_f.x.array[:] += tau_fun.x.array[:]
            tau_f.x.scatter_forward()
            
            
    def _get_subspace_dofs(self, function_space:fem.FunctionSpace, subspace_idx):
        key = (id(function_space), subspace_idx)
        
        if self.subspace_dofs.get(key, None) is not None:
            return self.subspace_dofs.get(key, None)
        
        dofmap = self.V.sub(subspace_idx).dofmap # 2D array storing elementwise dofs
        dofmap = function_space.sub(subspace_idx).dofmap # FIXME TEST
        bs = dofmap.index_map_bs
        dofs = np.unique(dofmap.list)
        # cache
        self.subspace_dofs[key] = dofs
        
        if bs == 1:
            return dofs
        else:
            raise NotImplementedError("Getting the dofs of a vector-valued subspace is not implemented")
            
            
    def _compute_dt_times_Q_times_F(self, Q:list[list[float]], fs:list[fem.Function], Qf:list[fem.Function], dt):
        """
        Computes dt*Q*F (only on the subspaces that include a time derivative). 
        For the rest (i.e. diff_eq.get_F()), it just writes the values into the respective subspaces of the return function

        Args:
            Q (list[list[float]]): The butcher matrix
            fs (list[fem.Function]): List of function with wich the matrix should be multiplied
            Qf (list[fem.Function]): variable that is written into

        Returns:
            list[fem.Function]: Q*F
        """
        
        for Q_i, Qf_i in zip(Q, Qf):
            Qf_i.x.array[:] = 0.0
            for f_j, Q_ij in zip(fs, Q_i):
                # compute Q_l*F_l
                Qf_i.x.array[:] += dt*Q_ij*f_j.x.array[:]
                
            Qf_i.x.scatter_forward()
        
        
        number_subspaces = self.V.num_sub_spaces
        
        if number_subspaces > 0:
            # mixed formulation -> replace potentially wrong computation of dtQf in algebraic part
            sdc_s = self.sdc_solver
            subspaces_to_compute = sdc_s.diff_eq.get_G().keys()
            # add remaining subspaces
            for subspace_idx in range(number_subspaces):
                if not subspace_idx in subspaces_to_compute:
                    dofs = self._get_subspace_dofs(Qf[0].function_space, subspace_idx)
                    # part of F
                    for Q_fi, f_i in zip(Qf, fs):
                        # write the functions that come from the equations independent of time, to the corresponding Q_fi: The state of fs[i] corresponds to the Qf[i]!
                        Q_fi.x.array[dofs] = -f_i.x.array[dofs]
                        Q_fi.x.scatter_forward()
 