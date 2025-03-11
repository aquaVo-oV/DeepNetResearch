import types
from .accuracy import accuracy_metric
from .EITINVmetric import EITINV_metric

registory = types.MappingProxyType({
    "accuracy": accuracy_metric,
    "eitinv": EITINV_metric
})