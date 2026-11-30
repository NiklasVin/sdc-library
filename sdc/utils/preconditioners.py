from scipy import linalg as la
from scipy.optimize import differential_evolution, NonlinearConstraint, minimize_scalar
from sdc.utils import interpolation_nodes
from abc import ABC, abstractmethod
import numpy as np

def ie_preconditioner(num_stages, butcher_c):
    """Implicit euler preconditioner"""
    ret_val = np.zeros((num_stages, num_stages))
    ret_val[:,0] = butcher_c[0]
    for i in range(1, num_stages):
        ret_val[i:,i] = butcher_c[i]-butcher_c[i-1]
    return ret_val


def ee_preconditioner(num_stages, butcher_c):
    """Explicit Euler preconditioner"""
    ret_val = np.zeros((num_stages, num_stages))
    for i in range(1, num_stages):
        ret_val[i:,i-1] = butcher_c[i]-butcher_c[i-1]
    return ret_val

def lu_predonditioner(butcher_A):
    """LU preconditioner, i.e. from butcher_A compute LU decomposition and use U^T"""
    A_T = np.transpose(butcher_A)
    _, _, u = la.lu(A_T)
    return np.transpose(u)


class Restricted_Preconditioner(ABC):
    
    def __init__(self, stages):
        self.stages = stages
        
        
    def _build_constraint_ordered_diagonals(self):
        """Defines constraints for minimization (here, it is the ordering of the diagonals)
        """
        constraints = []
        for s in range(self.stages-1):
            def c(x, curr_s=s):
                A = self.compute_Q_inv(x)
                A_inv = np.linalg.inv(A)
                return A_inv[curr_s+1, curr_s+1] - A_inv[curr_s, curr_s]
            constraints.append(NonlinearConstraint(c, 0.0, np.inf))
            
        return tuple(constraints)
    
    def reduce_spectral_radius(self, butcher_A, entry_bounds):
        I = np.eye(self.stages)
        
        def compute_M(x):
            """computes Q_delta_inv*Q - I
            """
            Q_inv = self.compute_Q_inv(x)
            return  Q_inv @ butcher_A - I
        
        def spectral_radius_objective(x):
            """Defines what should be minimized (--> spectral radius)
            """
            # Calculate M = Q_delta_inv*Q - I
            M = compute_M(x)
            # Get eigenvalues and return the maximum absolute value (spectral radius)
            eigenvalues = np.linalg.eigvals(M)
            return np.max(np.abs(eigenvalues))
        
        constraints = self._build_constraint_ordered_diagonals()

        # Run global optimization
        result = differential_evolution(
            spectral_radius_objective, 
            bounds=entry_bounds,
            constraints=constraints,
            strategy='best1bin',
            maxiter=1000,
            seed=42
        )
        
        return np.linalg.inv(self.compute_Q_inv(result.x))
    
    
    @abstractmethod
    def compute_Q_inv(self, x):
        """returns the inverse of Q_delta"""
        pass
    
    
    def get_optimal_matrix(self, butcher_A, bounds=None):
        """Computes the optimal matrix based on the rule of the respective class"""
        if bounds is None:
            # the last row is already completely determined -> only sub triangular matrix must be determined
            # some bounds for the entries
            bounds = []
            bounds_diag = (0.001, 10)
            bounds_off_diag = (-10,10)
            for i in range(self.stages - 1):
                for j in range(i + 1):
                    if i==j:
                        bounds.append(bounds_diag)
                    else:
                        bounds.append(bounds_off_diag)
        res =self.reduce_spectral_radius(butcher_A, bounds)
        return res
    
    

class Zero_F_Minus(Restricted_Preconditioner):
    """Computes the preconditioner matrices, that eliminate the F_- contribution in the energy dissipation
    """
    
    def __init__(self, stages):
        super().__init__(stages)
        self.Q_delta_inv = None


    def find_optimal_values_F(self, butcher_A:list[list[float]]):
        """This determines the values of the last row such that the F_- terms vanish
        """
        rhs = np.zeros((self.stages, ))
        rhs[-1] = 1
        res = la.solve(np.transpose(butcher_A), rhs)
        # silently initialize Q_delta_inv
        self.Q_delta_inv = np.zeros_like(butcher_A, dtype=float)
        self.Q_delta_inv[-1, :] = res
        return res
    
    
    def compute_Q_inv(self, x):
        A = np.copy(self.Q_delta_inv)
        counter = 0
        for i in range(self.stages - 1):
            for j in range(i+1):
                A[i][j] = x[counter]
                counter += 1
        return A
    

class Positive_Dt(Restricted_Preconditioner):
    
    def __init__(self, stages):
        self.best_diagonal_entry = None
        super().__init__(stages)
        
        
    def find_optimal_diagonal_entry(self, butcher_A):
        """Computes the optimal diagonal entry (last row) that minimizes the contribution of the F_- term
        """
        # see notes: find minimum to sum_i=1^s-1(|tilde q_ss * q_si|)+ |tilde q_ss q_ss -1|
        
        # compute sum of off diagonal absolute values
        #off_diags = np.sum(np.abs(butcher_A[-1, :-1]))
        def objective(q_tilde):
            ret_val = 0
            for i in range(len(butcher_A) - 1):
                ret_val += np.abs(butcher_A[-1][i] * q_tilde)
            return ret_val + np.abs(q_tilde*butcher_A[-1][-1]-1.0)
        
        min_val = 1
        max_val = 10000
        
        res = minimize_scalar(
            objective, 
            bounds=(min_val, max_val), 
            method='bounded'
        )
        # silently set diagonal entry
        self.best_diagonal_entry = res.x
        return res.x
        
        
    def compute_Q_inv(self, x):
        A = np.zeros((self.stages, self.stages), dtype=float)
        counter = 0
        for i in range(self.stages - 1):
            for j in range(i+1):
                A[i][j] = x[counter]
                counter += 1
        A[-1][-1] = self.best_diagonal_entry # the diagonal entry
        return A
    
    

class MIN_SR(Restricted_Preconditioner):
    
    def __init__(self,stages):
        super().__init__(stages)
        
    def compute_Q_inv(self, x):
        A = np.zeros((self.stages, self.stages), dtype=float)
        counter = 0
        for i in range(self.stages): # here, all entries must be determined
            for j in range(i+1):
                A[i][j] = x[counter]
                counter += 1
        return A
    
    
    def reduce_spectral_radius(self, butcher_A, entry_bounds):
        I = np.eye(self.stages)
        
        def compute_M(x):
            """computes Q_inv*Q - I
            """
            Q_inv = self.compute_Q_inv(x)
            return  Q_inv @ butcher_A - I
        
        def spectral_radius_objective(x):
            """Defines what should be minimized (--> spectral radius)
            """
            # Calculate M = AB - I
            M = compute_M(x)
            # Get eigenvalues and return the maximum absolute value (spectral radius)
            eigenvalues = np.linalg.eigvals(M)
            return np.max(np.abs(eigenvalues))
        
        #constraints = self._build_constraint_ordered_diagonals()

        # Run global optimization
        result = differential_evolution(
            spectral_radius_objective, 
            bounds=entry_bounds,
            #constraints=constraints,
            strategy='best1bin',
            maxiter=1000,
            seed=42
        )
        #print(result)
        return np.linalg.inv(self.compute_Q_inv(result.x))
    
    
    
    def get_optimal_matrix(self, butcher_A, bounds=None):
        """Computes the optimal matrix based on the rule of the respective class"""
        if bounds is None:
            bounds = []
            bounds_diag = (0.001, 10)
            bounds_off_diag = (-10,10)
            for i in range(self.stages):
                for j in range(i + 1):
                    if i==j:
                        bounds.append(bounds_diag)
                    else:
                        bounds.append(bounds_off_diag)
        res =self.reduce_spectral_radius(butcher_A, bounds)
        return res
