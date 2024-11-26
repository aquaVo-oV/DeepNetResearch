import types
from .accuracy import accuracy_metric

registory = types.MappingProxyType({
    "accuracy": accuracy_metric
})