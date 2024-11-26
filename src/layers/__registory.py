import torch
from  .utils import LinearGLU, CumMean, Sum, Mean, TransposedBatchNorm1D, Concat, Stack
from .HPDEModel.PDELayer import PDELayer
from .LRADecoder.retrieval import RetrievalHead
import types

from .ReadingYaml.RepeatYaml import RepeatYaml

registory = types.MappingProxyType({
    "sum": Sum,
    "mean": Mean,
    "cummean": CumMean,
    "linear_glu": LinearGLU,
    "cat": Concat,
    "concat": Concat,
    "stack": Stack,

    "linear": torch.nn.Linear,
    "identity": torch.nn.Identity,
    "layer_norm": torch.nn.LayerNorm,
    "batch_norm1d": torch.nn.BatchNorm1d,
    "transposed_batch_norm1d": TransposedBatchNorm1D,
    "emb": torch.nn.Embedding,
    "embedding": torch.nn.Embedding,
    "dropout": torch.nn.Dropout,
    
    
    "retrieval": RetrievalHead,

    "hpde": PDELayer,
    "pde": PDELayer,
    
    "repeat": RepeatYaml,
    
    "cross_entropy": torch.nn.CrossEntropyLoss
    
    })