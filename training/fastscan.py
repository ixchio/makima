# Faster pure-PyTorch Mamba2 chunk scan for FalconH1 on CPU (n_groups == 1), patched into transformers.
import torch, torch.nn.functional as F
import transformers.models.falcon_h1.modeling_falcon_h1 as fh

def fast_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D=None, dt_bias=None, initial_states=None,
                    dt_softplus=False, dt_limit=(0.0, float("inf")), return_final_states=False, **kw):
    with torch.autocast("cpu", enabled=False):
        b, T, h, p = hidden_states.shape
        n = B.shape[-1]
        assert B.shape[2] == 1
        x = hidden_states.float()
        dt = dt.float()
        if dt_bias is not None: dt = dt + dt_bias.float()
        if dt_softplus: dt = F.softplus(dt)
        dt = dt.clamp(min=dt_limit[0], max=dt_limit[1])
        pad = (chunk_size - T % chunk_size) % chunk_size
        Bf, Cf = B[:, :, 0].float(), C[:, :, 0].float()          # (b,T,n)
        xd = x * dt[..., None]                                     # (b,T,h,p)
        Ad = dt * A.float()                                        # (b,T,h)
        if pad:
            xd = F.pad(xd, (0, 0, 0, 0, 0, pad)); Ad = F.pad(Ad, (0, 0, 0, pad))
            Bf = F.pad(Bf, (0, 0, 0, pad)); Cf = F.pad(Cf, (0, 0, 0, pad))
        c = (T + pad) // chunk_size; l = chunk_size
        xd = xd.view(b, c, l, h, p).permute(0, 3, 1, 2, 4)         # (b,h,c,l,p)
        Ad = Ad.view(b, c, l, h).permute(0, 3, 1, 2)               # (b,h,c,l)
        Bc = Bf.view(b, 1, c, l, n); Cc = Cf.view(b, 1, c, l, n)
        Acs = torch.cumsum(Ad, -1)                                 # (b,h,c,l)
        seg = Acs[..., :, None] - Acs[..., None, :]                # (b,h,c,l,s)
        mask = torch.ones(l, l, dtype=torch.bool).tril()
        Lm = torch.exp(seg.masked_fill(~mask, float("-inf")))
        CB = Cc @ Bc.transpose(-1, -2)                             # (b,1,c,l,s)
        Y = (CB * Lm) @ xd                                         # (b,h,c,l,p)
        decay = torch.exp(Acs[..., -1:] - Acs)                     # (b,h,c,l)
        st = (xd * decay[..., None]).transpose(-1, -2) @ Bc        # (b,h,c,p,n)
        S = initial_states.float() if initial_states is not None else x.new_zeros(b, h, p, n)
        chunk_decay = torch.exp(Acs[..., -1])                      # (b,h,c)
        starts = []
        for k in range(c):
            starts.append(S)
            S = S * chunk_decay[:, :, k, None, None] + st[:, :, k]
        Sst = torch.stack(starts, 2)                               # (b,h,c,p,n)
        Yoff = (Cc @ Sst.transpose(-1, -2)) * torch.exp(Acs)[..., None]   # (b,h,c,l,p)
        out = (Y + Yoff).permute(0, 2, 3, 1, 4).reshape(b, c * l, h, p)[:, :T]
        if D is not None:
            out = out + x * D.float()[:, None]
        if return_final_states:
            return out, S
        return out

_orig = fh.mamba2_chunk_scan
def patch():
    fh.mamba2_chunk_scan = fast_chunk_scan

if __name__ == "__main__":
    torch.manual_seed(0)
    b, T, h, p, n = 2, 300, 24, 32, 64
    x = torch.randn(b, T, h, p); dt = torch.randn(b, T, h); A = -torch.rand(h) * 5
    B = torch.randn(b, T, 1, n); C = torch.randn(b, T, 1, n); D = torch.randn(h); db = torch.randn(h)
    o1, s1 = _orig(x, dt, A, B, C, 128, D=D, dt_bias=db, dt_softplus=True, dt_limit=(0.0, float("inf")), return_final_states=True)
    o2, s2 = fast_chunk_scan(x, dt, A, B, C, 128, D=D, dt_bias=db, dt_softplus=True, dt_limit=(0.0, float("inf")), return_final_states=True)
    print("max diff", (o1 - o2).abs().max().item(), (s1 - s2).abs().max().item(), o1.abs().mean().item())
