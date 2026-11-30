class DifferentialEquation():
    """
    Defines a wrapper of a differential equation of the form:<br>
    dot G = g, <br>
    F = 0,<br>
    where dot G = g is a system of ODE/PDEs, where dot G represents the time derivative and g the corresponding rhs and
    F=0 the time-derivative independent residual equation<br>
    
    Examples: <br>
    du/dt = v <br>
    dv/dt = u <br>
    Only the dot G = g part is nonzero.
    
    du/dt = v <br>
    v = laplace(u) <br>
    The first equation would be in the dot G = g, the second term in F=0
    
    """
    
    def __init__(self, F= None, source_terms_F:dict=None, G:dict=None, source_terms_G:dict = None):
        """

        Args:
            F (_type_): The weak expression of the differential equation that is independent of the time derivative (algebraic constraints)
            source_terms_F (dict): A dict containing all source terms in F (A callable object taking spatial coordinates. The object must have an attribute named t (no ufl Expression!)). The key is the index of the subspace.
            G (dict): A dict of all weak right hand sides of the Differential equation that are of the form du/dt = f. The key is the index of the subspace.
            source_terms_G (dict): A dict containing all source terms in G (A callable object taking spatial coordinates. The object must have an attribute named t (no ufl Expression!)). The key is the index of the subspace.
            
        Note:
            F and all entries of G are expected to be callable functions with parameters (trial function (type:ufl.TrialFunction), test function (type:ufl.TestFunction), current numerical solution (type:fem.Function)) that return an ufl expression<br>
            If a mixed function space shall be used, please make sure that within the callable functions, the indexing for the subspaces is correctly used
            
            In total, it is assumed that the equations have the following structure:<br>
            G = g + f_g (f_g is the source term) <br>
            F + f_f = 0 (f_f is the source term)
        """
        self.F = F
        self.G = G
        self.source_terms_F = source_terms_F
        self.source_terms_G = source_terms_G
        
    
    def get_F(self):
        return self.F
    
    def get_G(self):
        return self.G
    
    def get_source_term_F(self, subspace):
        if self.source_terms_F is None:
            return None
        return self.source_terms_F.get(subspace, None)
    
    def get_source_term_G(self, subspace):
        if self.source_terms_G is None:
            return None
        return self.source_terms_G.get(subspace, None)
        
    
    
    