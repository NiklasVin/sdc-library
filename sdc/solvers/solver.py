from abc import ABC, abstractmethod
from dolfinx import fem

class Solver(ABC):
    
    def __init__(self, petsc_solver):
        self.petsc_solver = petsc_solver
        
    @abstractmethod
    def solve_problem(self, out_fun:fem.Function):
        """_summary_

        Args:
            dirichlet_bcs (_type_): _description_
            out_fun (_type_): Function to which the result is written to
        """
        pass