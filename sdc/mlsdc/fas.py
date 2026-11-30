from dolfinx import fem
from dolfinx.fem import petsc
import ufl
from petsc4py import PETSc
from sdc.utils.differential_equation import DifferentialEquation

# TODO SUPPORT MPI

class FAS_solver():
    
    def __init__(self, V:fem.FunctionSpace, diff_eq:DifferentialEquation):
        """Initializes the helper class for the FAS

        Args:
            rhs: a callable taking four parameters that defines the weak rhs 
            V (fem.FunctionSpace): Function space
        """
        # create equation that will be solved
        self.vs = ufl.TestFunctions(V)
        self.u = fem.Function(V)
        self.us = ufl.split(self.u)
        self.u_trials = ufl.TrialFunctions(V)
        self.source_terms_G = {}
        self.source_terms_F = {}
        ufl_form = 0
        # differential part
        for subspace_idx, G in diff_eq.get_G().items():
            ufl_form = ufl_form + G(self.us, self.vs, self.us) # we assume here, that the numerical solution is known
            if diff_eq.get_source_term_G(subspace_idx) is not None:
                # add source term if it is specified in diff_eq
                source_fun = fem.Function(V)
                self.source_terms_G[subspace_idx] = source_fun
                ufl_form = ufl_form + source_fun * self.vs[subspace_idx] * ufl.dx
        # algebraic part
        F = diff_eq.get_F()
        if F is not None:
            ufl_form = ufl_form + F(self.us, self.vs, self.us) # we assume here, that the numerical solution is known
            num_subspaces = V.num_sub_spaces
            for subspace_idx in range(num_subspaces):
                if diff_eq.get_source_term_F(subspace_idx) is not None:
                    # add source term if it is specified in diff_eq
                    source_fun = fem.Function(V)
                    self.source_terms_F[subspace_idx] = source_fun
                    ufl_form = ufl_form + source_fun * self.vs[subspace_idx] * ufl.dx
        
        # for each subspace add an "unknown" on lhs
        for ui, vi in zip(self.u_trials, self.vs):
            ufl_form = ufl_form - ufl.inner(ui, vi) * ufl.dx
            
        a = fem.form(ufl.lhs(ufl_form))
        self.L = fem.form(ufl.rhs(ufl_form))
        A = petsc.assemble_matrix(a)
        A.assemble()
        self.solver = PETSc.KSP().create(self.u.function_space.mesh.comm)
        self.solver.setOperators(A)
        self.solver.setType(PETSc.KSP.Type.PREONLY)
        pc = self.solver.getPC()
        pc.setType(PETSc.PC.Type.LU)
        self.b = petsc.create_vector(fem.extract_function_spaces(self.L))
    
    def compute(self, u_curr, t_curr:float, diff_eq:DifferentialEquation):
        """Evaluates the rhs at t_curr based on u_curr

        Args:
            u_curr (fem.Function): The current numerical approximation
            f_source (_type_): A callable object taking spatial coordinates. The object must have an attribute named t.
            t_curr (float): Current time

        Returns:
            _type_: _description_
        """
        #update source terms
        for subspace, source_fun in self.source_terms_G.items():
            source_callable = diff_eq.get_source_term_G(subspace)
            source_callable.t = t_curr
            source_fun.sub(subspace).interpolate(source_callable)
            
        for subspace, source_fun in self.source_terms_F.items():
            source_callable = diff_eq.get_source_term_F(subspace)
            source_callable.t = t_curr
            source_fun.sub(subspace).interpolate(source_callable)
        
        self.u.x.array[:] = u_curr.x.array[:]
        self.u.x.scatter_forward()
        with self.b.localForm() as loc_b:
            loc_b.set(0)
        petsc.assemble_vector(self.b, self.L)
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        self.solver.solve(self.b, self.u.x.petsc_vec)
        self.u.x.scatter_forward()
        return self.u