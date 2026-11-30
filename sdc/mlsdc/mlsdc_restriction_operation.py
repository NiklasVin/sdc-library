from dolfinx import fem
from dolfinx.fem import petsc
import ufl
from petsc4py import PETSc

class Cache_Element():
    def __init__(self, solver, L, b, u_rhs):
        self.solver = solver
        self.L = L
        self.b = b
        self.u_rhs = u_rhs
        
class L2_Projector():
    """Computes the L2 projection
    """
            
    
    def __init__(self):
        self.projection_cache:dict[tuple, Cache_Element] = {}
    
    
    def compute_L2(self, u_from:fem.Function, u_to:fem.Function):
        """Computes the L2 projection from the fem.Function u_from to the fem.Function u_to and writes it into it

        Args:
            u_from (_type_): _description_
            u_to (_type_): _description_
        """
        V_to = u_to.function_space
        hash_to = V_to._ufl_hash_data_()
        hash_from = u_from.function_space._ufl_hash_data_()
        cache_key = (hash_from, hash_to)
        
        solver = None
        b = None
        L = None
        u_rhs:fem.Function = None
        
        if cache_key in self.projection_cache.keys():
            # no need to build the form. Load the necessary variables
            cache_obj = self.projection_cache[cache_key]
            solver = cache_obj.solver
            b = cache_obj.b
            L = cache_obj.L
            u_rhs = cache_obj.u_rhs
        else:
            # build form and cache it
            us = ufl.TrialFunctions(V_to)  # V_to can be mixed !
            vs = ufl.TestFunctions(V_to)
            u_rhs = fem.Function(u_from.function_space)
            u_rhss = ufl.split(u_rhs)
            L2 = 0
            for u_i, v_i, u_rhsi in zip(us, vs, u_rhss):
                L2 = L2 + ufl.inner(u_i-u_rhsi, v_i) * ufl.dx

            a = fem.form(ufl.lhs(L2))
            L = fem.form(ufl.rhs(L2))
            
            b = petsc.create_vector(fem.extract_function_spaces(L))

            A = petsc.assemble_matrix(a)
            A.assemble()
            solver = PETSc.KSP().create(V_to.mesh.comm)
            solver.setOperators(A)
            solver.setType(PETSc.KSP.Type.PREONLY)
            pc = solver.getPC()
            pc.setType(PETSc.PC.Type.LU)
            
            self.projection_cache[cache_key] = Cache_Element(solver, L, b, u_rhs)
            
        # update rhs
        u_rhs.x.array[:] = u_from.x.array[:]
        u_rhs.x.scatter_forward()
        with b.localForm() as loc_b:
            loc_b.set(0)
        petsc.assemble_vector(b, L)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        # compute solution
        solver.solve(b, u_to.x.petsc_vec)
        u_to.x.scatter_forward()
        
        