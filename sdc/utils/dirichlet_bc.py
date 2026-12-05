from dolfinx import fem

class Dirichlet_BC():
    def __init__(self, dirichlet_bcs:dict):
        """Defines a dirichlet boundary condition

        Args:
            dirichlet_bcs (dict): a dict, where the key is the subspace and the value is a list of pairs with (dofs, callable defining the bcs (the callable has an attribute t)). 
                                    If the function space has no subspace (i.e. no mixed function space), set it to 0
        """
        self.dirichlet_bcs = dirichlet_bcs
        # check whether the structure is correct
        for key, value in self.dirichlet_bcs.items():
            if not isinstance(key, int):
                raise ValueError("Key of Dirichlet BC must be a int")
            
            for pair in value:
                if len(pair) != 2:
                    raise ValueError("Value of Dirichlet BC must be a pair (2-tuple)")
        
        self.u_D_map = {} # populated later
        
    def get_bc(self, subspace) -> list[tuple]:
        """Returns Dirichlet BCs for the given subspace. If None is specified for the subspace, it returns None

        Args:
            subspace (int): index of subspace

        Returns:
            _type_: _description_
        """
        return self.dirichlet_bcs.get(subspace, [])
    
    def register_u_D(self, u_D:fem.Function, subspace, index_function):
        """Registers a u_D so that it can be uniquely mapped to a subspace and function

        Args:
            u_D (_type_): _description_
            subspace (_type_): _description_
            index_function (_type_): _description_
        """
        key = id(u_D)
        if key not in self.u_D_map:
            self.u_D_map[key] = (subspace, index_function)
            
    def get_function_of_u_D(self, u_D):
        """Returns the callable function and subspace associated with the given u_D
        """
        subspace, index_function = self.u_D_map[id(u_D)]
        return subspace, self.dirichlet_bcs[subspace][index_function][1]