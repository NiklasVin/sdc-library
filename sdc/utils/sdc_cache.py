from enum import Enum


class Cache_Keys(Enum):
    DT = "dt"
    U_D = "u_D"
    SOURCE_TERM_F = "source_f"
    SOURCE_TERM_G = "source_g"
    U_0 = "u_0"
    U_K = "u_k"
    U = "u"
    U_KP1 = "u_kp1"

class SDC_Cache():
    
    def __init__(self):
        self._solver = {}
        self._misc = {}
        self.initialized = False
        
    def set_solver(self, key, solver):
        self._solver[key] = solver
        
    def add_cacheable(self, key:Cache_Keys, value):
        self._misc[key] = value
    
    def get_cacheable(self, key:Cache_Keys):
        return self._misc[key]
    
    def get_solver(self, key):
        return self._solver[key]