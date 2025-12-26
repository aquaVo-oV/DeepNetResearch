import torch
from  .utils import LinearGLU, CumMean, Sum, Mean, TransposedBatchNorm1D, TransposedBatchNorm2D, Concat, Stack

from .LRADecoder.retrieval import RetrievalHead
import types

from .CustomizeS4.CustomizeS4 import S4Layer
from .LeanableDPLR.LeanableDPLR import LearnableDPLR

from .ReadingYaml.RepeatYaml import RepeatYaml
from .Misc.RMSNorm import RMSNorm
from .Misc.HiPPOForward import HiPPOForward

from .EITInv.eitinv import EITInvOPUnit

from .S6.S6 import S6
from .OSSM.DiagOSSM import OSSM

from .InfS4.Infs4 import InfS4
from .InfS4.Infmamba import InfMamba
from .LInfS4.LInfs4 import LInfS4R
from .LInfS4.LInfs4apx import LInfS4apx
from .CausalConv.CausalConv import CausalConv2D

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
    "transposed_batch_norm2d": TransposedBatchNorm2D,
    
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
    "s6": S6,
    "ossm": OSSM,
    "infs4": InfS4,
    "infmamba": InfS4,
    "linfs4": LInfS4R,
    "linfs4apx": LInfS4apx,
    
    "c2": CausalConv2D,
    # other
    "retrieval": RetrievalHead,
    "repeat": RepeatYaml,
    
    
    })