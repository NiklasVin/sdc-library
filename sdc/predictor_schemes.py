from enum import Enum
import ufl
from abc import ABC, abstractmethod
from .utils.differential_equation import DifferentialEquation
from .utils.source_terms import Source_Terms


class PredictorLogic(ABC):
    @abstractmethod
    def __call__(self, diff_eq:DifferentialEquation,us,vs, source_terms_F:Source_Terms, source_terms_G:Source_Terms, dt,x_0s):
        pass
    
    def _process_algebraic_part(self, ufl_weak_expr, us, vs, x_0s, source_terms_F:Source_Terms, diff_eq:DifferentialEquation):
        
        F = diff_eq.get_F() # algebraic constraints (dict of {subspace, callable weak form})
        if F is None:
            return ufl_weak_expr # skip, because no algebraic part is given
        ufl_weak_expr = ufl_weak_expr + F(us, vs, x_0s)
        for subspace_idx in source_terms_F.get_source_term_subspaces():
            # at index 0, there is the source term
            ufl_weak_expr = ufl_weak_expr + source_terms_F.get_source_term(subspace_idx)[0] * vs[subspace_idx] * ufl.dx
        
        return ufl_weak_expr

class EE(PredictorLogic):
    def __call__(self, diff_eq:DifferentialEquation,us,vs, source_terms_F:Source_Terms, source_terms_G:Source_Terms, dt, x_0s):
        F = 0 # return value
        Gs = diff_eq.get_G()
        for subspace_idx, G in Gs.items():
            ufl_expr_G = G(x_0s, vs, x_0s) # rhs
            source_term, _ = source_terms_G.get_source_term(subspace_idx)
            if not source_term is None:
                # add the source term
                F = F + dt * source_term * vs[subspace_idx] * ufl.dx
            F = F + dt * ufl_expr_G
            F = F - us[subspace_idx]*vs[subspace_idx]*ufl.dx + x_0s[subspace_idx]*vs[subspace_idx]*ufl.dx# subtract lhs (time derivative)
        
        F = self._process_algebraic_part(F, us, vs, x_0s, source_terms_F, diff_eq)
        
        return F
            
class IE(PredictorLogic):
    def __call__(self, diff_eq:DifferentialEquation, us,vs, source_terms_F:Source_Terms, source_terms_G:Source_Terms, dt, x_0s):
        F = 0 # return value
        Gs = diff_eq.get_G()
        for subspace_idx, G in Gs.items():
            ufl_expr_G = G(us, vs, x_0s) # rhs
            source_term, _ = source_terms_G.get_source_term(subspace_idx)
            if source_term is not None:
                # add the source term
                F = F + dt * source_term * vs[subspace_idx] * ufl.dx
            F = F + dt * ufl_expr_G
            F = F - us[subspace_idx]*vs[subspace_idx]*ufl.dx + x_0s[subspace_idx]*vs[subspace_idx]*ufl.dx # subtract lhs (time derivative)
        
        F = self._process_algebraic_part(F, us, vs, x_0s, source_terms_F, diff_eq)
        
        return F

class Identity(PredictorLogic):
    def __call__(self, diff_eq:DifferentialEquation,us,vs, source_terms_F:Source_Terms, source_terms_G:Source_Terms,dt,x_0s):
        F = 0 # return value
        Gs = diff_eq.get_G()
        for subspace_idx, G in Gs.items():
            ufl_expr_G = G(us, vs, x_0s) # rhs
            source_term, _ = source_terms_G.get_source_term(subspace_idx)
            if not source_term is None:
                # add the source term
                F = F + source_term * vs[subspace_idx] * ufl.dx
            F = F + ufl_expr_G
        
        F = self._process_algebraic_part(F, us, vs, x_0s, source_terms_F, diff_eq)
        return F
    

class PredictorScheme(Enum):
    EXPLICIT_EULER = EE()
    IMPLICIT_EULER = IE()
    IDENTITY = Identity() # just returns the weak form since the correct predictor scheme is already in the weak form