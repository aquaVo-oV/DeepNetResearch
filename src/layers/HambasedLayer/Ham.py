import torch 
from src.layers.utils.__MLP import MLP
class Ham(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_inner: int = 128
        ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        initial_B = torch.rand(d_model, d_state)
        
        self.H_net = MLP(d_state + d_model, d_inner, 1)
        self.proj_net = MLP(d_model, d_inner, d_state)
        self.dt_net = MLP(d_model, d_inner, 1)
        self.B = torch.nn.Parameter(initial_B)
        
    def step(self, pt: torch.Tensor, qt: torch.Tensor, ut:torch.Tensor, vt: torch.Tensor): 
        # p_t, q_t : (N)
        # u_t, v_t: (D)
        bc_qt
        bc_pt = pt.broadcast_to()
        position = torch.cat([pt, ut], dim=-1) # (B, D + N)
        velocity = torch.cat([qt, vt], dim=-1) # (B, D + N)
        H = torch.sum(self.H_net(H_args)) # (B, )
        Ah = torch.autograd.grad(H, (pt,qt), create_graph= True)
        
        
        return pq_t
        
        
        
    def forward(self, x: torch.Tensor):
        # x: (B, L, D)
        return x