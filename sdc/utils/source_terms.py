from dolfinx import fem

class Source_Terms():
    """Wrapper class for managing source terms and associates the fem.Function to a given source function callable
    """
    def __init__(self):
        self.source_terms = {}
        
        
    def add_source_term(self, source_function:fem.Function, source_callable, subspace):
        self.source_terms[subspace] = (source_function, source_callable)
        
        
    def get_source_term(self, subspace):
        """Returns source term for the given subspace (source_function,source_callable). If None is specified for the subspace, it returns None

        Args:
            subspace (int): index of subspace

        Returns:
            _type_: _description_
        """
        return self.source_terms.get(subspace, (None, None))
    
    def update_all_source_terms(self, new_t):
        """Updates all source terms in this object w.r.t. the new_t
        """
        for subspace in self.source_terms.keys():
            self.update_source_term(subspace, new_t)
            
    def get_source_term_subspaces(self):
        """Returns all subspace indices that have a source term
        """
        return self.source_terms.keys()
            
    
    def update_source_term(self, subspace, new_t):
        """Updates source term of a given subspace w.r.t. new_t
        """
        source_fun:fem.Function = None
        source_fun, source_callable = self.source_terms.get(subspace, (None, None))
        if source_fun is None:
            return
        source_callable.t = new_t
        if source_fun.function_space.num_sub_spaces == 0:
            source_fun.interpolate(source_callable)
        else:
            source_fun.sub(subspace).interpolate(source_callable)
        source_fun.x.scatter_forward()
    