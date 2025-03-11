import types


def get_simple_expand(kai: int):
    def a(x):
        return kai * x**(kai - 1) + 1
    return a

def get_simple_expand_2(kai: int):
    def a(x):
        return sum(kai * x**(kai - 1))
    return a


func_reg = types.MappingProxyType({
    None: get_simple_expand(2),
    "kai1": get_simple_expand(1),
    "kai2": get_simple_expand(2),
    "kai3": get_simple_expand(3),
    "kai4": get_simple_expand(4),
})