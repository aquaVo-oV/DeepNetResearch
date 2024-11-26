import torch
from src.schedulers.cosinewithwarmup import CosinewithWarmUpScheduler
import types

registory = types.MappingProxyType({
    "none": torch.optim.lr_scheduler.ConstantLR,
    "cosine_with_warmup": CosinewithWarmUpScheduler
})