from dolfinx.fem import petsc
from petsc4py import PETSc

from .solver import Solver

class LinearSolver(Solver):
    
    def __init__(self, petsc_solver, a, b, L, dirichlet_bcs):
        super().__init__(petsc_solver)
        self.a = a
        self.b = b
        self.L = L
        self.dirichlet_bcs = dirichlet_bcs
    
    def solve_problem(self, uh):
        with self.b.localForm() as loc_b:
            loc_b.set(0)
        petsc.assemble_vector(self.b, self.L)
        petsc.apply_lifting(self.b, [self.a], [self.dirichlet_bcs])
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        if self.dirichlet_bcs is not None:
            petsc.set_bc(self.b, self.dirichlet_bcs)
        self.petsc_solver.solve(self.b, uh.x.petsc_vec)
        uh.x.scatter_forward()     