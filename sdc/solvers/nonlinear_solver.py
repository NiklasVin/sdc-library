from dolfinx.fem import petsc
from petsc4py import PETSc

from .solver import Solver


class ConvergenceError(Exception):
    """Raised when the nonlinear solver fails to converge."""
    pass
        

class NonlinearSolver(Solver):
    
    def __init__(self, petsc_solver, out_fun):
        super().__init__(petsc_solver)
        self.out_fun = out_fun
    
    def solve_problem(self, _):
        self.petsc_solver.solve()
        self._verify_convergence(self.petsc_solver.solver.getConvergedReason())
        self.out_fun.x.scatter_forward()
        
        
    def _verify_convergence(self, convergence_reason):
        """Checks whether the convergence_reason states that the nonlinear solver converged
        Args:
            convergence_reason (_type_): _description_
        Raises:
            ConvergenceError: If the Nonlinear solver did not converge
        """
        if convergence_reason <= 0:
            raise ConvergenceError("Nonlinear solver did not converge")