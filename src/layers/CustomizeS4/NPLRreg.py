
import types

from .GHiPPO import getDPLR
from .DirectDPLR import directDPLR
 
import functools


dplr_reg = types.MappingProxyType({
    None: functools.partial(getDPLR, dx = 1, k = -1),
    "pde": getDPLR,
    "direct": directDPLR
})
