from . import sdc_solve
from .utils.interpolation_nodes import IntegrationType
from .predictor_schemes import PredictorScheme
from .mlsdc.mlsdc_restriction_operation import L2_Projector
from .mlsdc.mlsdc_rec import MLSDC_Rec
from .mlsdc.fas import FAS_solver
from .sdc_type import SDC_Type

from mpi4py import MPI
import ufl
import basix.ufl as bufl
from dolfinx import fem
import warnings
from .utils.differential_equation import DifferentialEquation
from .utils.dirichlet_bc import Dirichlet_BC

class MLSDC_Solver():
    """
    This class manages the multi-level spectral deferred correction. Internally, it creates an instance of SDC_Solver for each level. <br>
    _The finest level is assumed to be indexed as 0, and p-FEM is used instead of h-FEM_
    
    The restriction operator uses the L2 projection.<br>
    The prolongation operator is simply the built-in :meth:`dolfinx.fem.Function.interpolate` function.
    """
    
    
    def __init__(self, levels:int, integration_nodes:IntegrationType, num_stages:int, predictor_scheme:PredictorScheme, Q_delta, V_fine:fem.FunctionSpace, diff_eq:DifferentialEquation, sdc_type:SDC_Type=SDC_Type.NONLINEAR_SDC, petsc_options=None, mpi_comm:MPI.Comm=None):
        """_summary_

        Args:
            levels (int): 
                Number of levels of the MLSDC algorithm
            integration_nodes (IntegrationType): 
                _description_
            num_stages (int): 
                _description_
            predictor_scheme (PredictorScheme): 
                _description_
            Q_delta (_type_): 
                _description_
            V_fine (fem.FunctionSpace): 
                It defines the "finest" of all fem.FunctionSpace that should be used
            has_source_term (bool, optional): 
                defines whether the rhs has a source term
            petsc_options (_type_, optional): 
                Defaults to a predefined petsc configuration (see :meth:`sdc_solve.SDC_Solver._petsc_options`).
            mpi_comm (MPI.Comm, optional): 
                Defaults to MPI.COMM_WORLD.
        """
        # extract different levels
        self.levels, self.V_levels = self.extract_levels_function_space(levels, V_fine)
        if self.levels <= 1:
            raise ValueError(f"The minimal number of levels is expected to be 2 but was {self.levels}. Either change the given parameter or increase the degree of the finest function space")
        self.sdc_solver:sdc_solve.SDC_Solver = None
        self.interp_fun = fem.Function(V_fine)
        prev_level = None
        for i in range(1, self.levels+1):
            sdc_solver = None
            # init SDC solvers for all levels (build from bottom to top!)
            if petsc_options is None and mpi_comm is None:
                sdc_solver = sdc_type.value(integration_nodes, num_stages, predictor_scheme, Q_delta, self.V_levels[self.levels-i], diff_eq)
            elif petsc_options is None:
                sdc_solver = sdc_type.value(integration_nodes, num_stages, predictor_scheme, Q_delta, self.V_levels[self.levels-i], diff_eq, mpi_comm=mpi_comm)
            elif mpi_comm is None:
                sdc_solver = sdc_type.value(integration_nodes, num_stages, predictor_scheme, Q_delta, self.V_levels[self.levels-i], diff_eq, petsc_options=petsc_options)
            else:
                sdc_solver = sdc_type.value(integration_nodes, num_stages, predictor_scheme, Q_delta, self.V_levels[self.levels-i], diff_eq, petsc_options=petsc_options, mpi_comm=mpi_comm)
            
            if self.levels - i == 0:
                # for the top level
                self.sdc_solver = sdc_solver
            else:
                prev_level = MLSDC_Rec(sdc_solver, self.levels-i, prev_level)
            
        self.first_level = prev_level
        self.num_stages = num_stages
        self.restriction_operator = L2_Projector()
        self.fas_solver =FAS_solver(V_fine, diff_eq)
        
        
        # caching
        self.f_us = [fem.Function(self.V_levels[0]) for _ in range(self.num_stages)]
        
        
        # must be set manually!
        self.no_corrections = 1 # default, can be changed manually
        self.dirichlet_bcs = None
        
    def get_all_function_spaces(self):
        return self.V_levels
    
    
    def set_dirichlet_bcs(self, dirichlet_bc_per_level:list[Dirichlet_BC]):
        """Sets the dofs for each mlsdc level

        Args:
            dofs_boundary_all_levels (list): The degrees of freedom where the dirichlet boundary conditions should be imposed per level. <br> [0] is the finest grid.
        """
        self.dirichlet_bcs = dirichlet_bc_per_level[0]
        
        self.first_level.set_dirichlet_bcs(dirichlet_bc_per_level[1:])
        
    def set_sweep_count_per_level(self, sweeps_per_level:list[int]):
        """Sets the number of sweeps per level, where [0] is assumed to be the finest grid

        Args:
            sweeps_per_level (list[int]): Defines the number of sweeps to be done per level
        """
        self.no_corrections = sweeps_per_level[0]
        self.first_level.set_sweep_count_per_level(sweeps_per_level[1:])
        
                
    def compute_mlsdc_step(self, dt:float, x_0:fem.Function, t:float, num_cycles:int = 1):
        """Computes the MLSDC as in _A multi-level spectral deferred correction method_ by _R. Speck et al._

        Args:
            dt (float): _description_
            x_0 (fem.Function): It is defined on the finest level and holds the numerical solution at the end of the last time step 
            t (float): _description_
        """
        # follow 2.2.2 from: A multi-level spectral deferred correction method by R. Speck et al
        
        # Step 0: predict on finest level
        u:list[fem.Function] = self.sdc_solver.predict(dt, x_0, t, self.dirichlet_bcs)
        
        for i in range(num_cycles):
            # multiple cycles may help improve the accuracy
            
            # Step 1: Fine SDC sweep
            u = self.sdc_solver.correct(x_0, u, dt, t, self.dirichlet_bcs)
            for _ in range(1, self.no_corrections):
                u = self.sdc_solver.correct(x_0, u, dt, t, self.dirichlet_bcs)
            
            for idx, f_ui in enumerate(self.f_us):
                f_ui.x.array[:] = self.fas_solver.compute(u[idx], t + dt*self.sdc_solver.butcher_tableau.c[idx], self.sdc_solver.diff_eq).x.array[:]
                f_ui.x.scatter_forward()
            
            # compute solutions on coarser levels
            res_rec = self.first_level.compute_mlsdc_recursive(x_0, u, None, self.f_us, dt, t)
            # res_rec is again the u-u_tilde from the least coaresened grid
            for i in range(len(u)):
                if self.V_levels[0].num_sub_spaces > 0:
                    for sub_idx in range(self.V_levels[0].num_sub_spaces):
                        self.interp_fun.sub(sub_idx).interpolate(res_rec[i].sub(sub_idx))
                else:
                    self.interp_fun.interpolate(res_rec[i])
                u[i].x.array[:] = u[i].x.array[:] + self.interp_fun.x.array[:]
                u[i].x.scatter_forward()
        
                
        u = self.sdc_solver.correct(x_0, u, dt, t, self.dirichlet_bcs)
        
        return u
        

    def extract_levels_function_space(self, levels:int, V_fine:fem.FunctionSpace):
        """
        Tries to extract the #levels of all/"coarser" function spaces.
        If this is not possible, e.g. because the elements in V_fine have a polynomial order less than _levels_, the function returns a warning,
        and extracts a smaller number of "coarser" function spaces.<br>
        
        _Assumption:_ The assumption is, that for a mixed function space, that for each coarsening, the polynomial degree of every every subspace is reduced by one.

        Args:
            levels: _description_
            V_fine (_type_): _description_
        """
        V_levels:list[fem.FunctionSpace] = []
        # V_fine is the finest level
        V_levels.append(V_fine)
        # get all function spaces of the possibly mixed element
        V_elements:list[bufl._BasixElement] = V_fine.ufl_element().sub_elements
        if len(V_elements) == 0:
            # no mixed element
            V_elements = [V_fine.ufl_element()]
        # get minimal polynomial degree
        min_pol_degree = -1
        for V_elem in V_elements:
            deg = V_elem.degree
            if min_pol_degree == -1 or deg < min_pol_degree:
                min_pol_degree = deg
                
        if min_pol_degree <= levels:
            warnings.warn(f"The given function space does not support the number of specified levels. The function space has an element with degree {min_pol_degree}, while {levels} level are specified. The minimal polynomial degree of the function space must be at least one greater than the specified number of levels. The algorithm will continue with {min_pol_degree-1} levels instead.")
        
        levels = min(min_pol_degree-1, levels)

        for l in range(1, levels):
            elems = []
            for V_elem in V_elements:
                # create the exact same elements but just with degrees reduced by l!
                new_deg = V_elem.degree - l
                family = V_elem.family_name
                cell = V_elem.cell_type
                lag_var = V_elem.lagrange_variant
                dpc_var = V_elem.dpc_variant
                disc = V_elem.discontinuous
                shape = V_elem.reference_value_shape
                elems.append(bufl.element(family, cell, new_deg, lag_var, dpc_var, disc, shape))
            if len(elems) > 1:
                # mixed fspace
                V_levels.append(fem.functionspace(V_fine.mesh, bufl.mixed_element(elems)))
            else:
                V_levels.append(fem.functionspace(V_fine.mesh, elems[0]))
                
        return levels, V_levels