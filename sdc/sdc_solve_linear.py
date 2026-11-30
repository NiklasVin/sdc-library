from .utils.interpolation_nodes import *
from .predictor_schemes import PredictorScheme
from .utils.sdc_cache import SDC_Cache, Cache_Keys
import ufl
from dolfinx import fem
from dolfinx.fem import petsc
import numpy as np
from mpi4py import MPI
from .sdc_solve import SDC_Solver
from petsc4py import PETSc
from .solvers.linear_solver import LinearSolver
from .utils.differential_equation import DifferentialEquation
from .utils.dirichlet_bc import Dirichlet_BC


class Linear_SDC_Solver(SDC_Solver):
    
    def __init__(self, integration_nodes:IntegrationType, num_stages:int, predictor_scheme:PredictorScheme, Q_delta, V:fem.FunctionSpace, diff_eq:DifferentialEquation, mpi_comm:MPI.Comm=MPI.COMM_WORLD):
        raise NotImplementedError("This class does not work. Please change to the Nonlinear SDC Solver.")
    
        
    def predict(self, dt:float, x_0:fem.Function, t:float,  dirichlet_bcs:Dirichlet_BC = None):
       raise NotImplementedError("This method is not implemented")
        
        
    
    def correct(self, u_0, u_k, dt, t:float, dirichlet_bcs:Dirichlet_BC):
        raise NotImplementedError("This method is not implemented")