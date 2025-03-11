import torch
from  .utils import LinearGLU, CumMean, Sum, Mean, TransposedBatchNorm1D, Concat, Stack

from .LRADecoder.retrieval import RetrievalHead
import types

from .CustomizeS4.CustomizeS4 import S4Layer
from .LeanableDPLR.LeanableDPLR import LearnableDPLR

from .ReadingYaml.RepeatYaml import RepeatYaml
from .Misc.RMSNorm import RMSNorm
from .Misc.HiPPOForward import HiPPOForward

from .EITInv.eitinv import EITInvOPUnit


registory = types.MappingProxyType({
    
    # utils
    "sum": Sum,
    "mean": Mean,
    "cummean": CumMean,
    "linear_glu": LinearGLU,
    "cat": Concat,
    "concat": Concat,
    "stack": Stack,
    "transposed_batch_norm1d": TransposedBatchNorm1D,
    
    # misc
    "rms_norm": RMSNorm,
    "rms": RMSNorm,
    "hippo_forward": HiPPOForward,
    "h_fwd": HiPPOForward,

    # originals
    "linear": torch.nn.Linear,
    "identity": torch.nn.Identity,
    "layer_norm": torch.nn.LayerNorm,
    "batch_norm1d": torch.nn.BatchNorm1d,
    "emb": torch.nn.Embedding,
    "embedding": torch.nn.Embedding,
    "dropout": torch.nn.Dropout,
    "gelu": torch.nn.GELU,
    "silu": torch.nn.SiLU,
    "swish": torch.nn.SiLU,
    
    # original losses
    "cross_entropy": torch.nn.CrossEntropyLoss,
    
    # study
    "cs4": S4Layer,
    "l_dplr": LearnableDPLR,
    "eitinv": EITInvOPUnit,
    
    # others
    "retrieval": RetrievalHead,
    "repeat": RepeatYaml,
    
    })