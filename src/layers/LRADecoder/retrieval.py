import torch, einops

class RetrievalHead(torch.nn.Module):
    def __init__(
            self,
            d_input: int,
            d_model: int,
            d_out: int,
            nli: bool = True,
            activation: str = "relu"
            ):
        super().__init__()
        self.nli = nli

        if activation == "relu":
            activation_fn = torch.nn.ReLU()
        elif activation == "gelu":
            activation_fn = torch.nn.GELU()
        else:
            raise NotImplementedError

        if (
            self.nli
        ):  # Architecture from https://github.com/mlpen/Nystromformer/blob/6539b895fa5f798ea0509d19f336d4be787b5708/reorganized_code/LRA/model_wrapper.py#L74
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(4 * d_input, d_model),
                activation_fn,
                torch.nn.Linear(d_model, d_out),
            )
        else:  # Head from https://github.com/google-research/long-range-arena/blob/ad0ff01a5b3492ade621553a1caae383b347e0c1/lra_benchmarks/models/layers/common_layers.py#L232
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(2 * d_input, d_model),
                activation_fn,
                torch.nn.Linear(d_model, d_model // 2),
                activation_fn,
                torch.nn.Linear(d_model // 2, d_out),
            )

    def forward(self, x):
        """
        x: (2*batch, dim)
        """
        outs = einops.rearrange(x, "(z b) d -> z b d", z=2)
        outs0, outs1 = outs[0], outs[1]  # (n_batch, d_input)
        if self.nli:
            features = torch.cat(
                [outs0, outs1, outs0 - outs1, outs0 * outs1], dim=-1
            )  # (batch, dim)
        else:
            features = torch.cat([outs0, outs1], dim=-1)  # (batch, dim)
        logits = self.classifier(features)
        return logits
