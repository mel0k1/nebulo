import torch


def l2norm(x):
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)


def gdn_recurrent(q, k, v, g, beta, s0=None):
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    dev = q.device
    dtype = q.dtype
    q = q.float()
    k = k.float()
    v = v.float()
    g = g.float()
    beta = beta.float()
    s = s0.float() if s0 is not None else torch.zeros(b, h, dk, dv, device=dev)
    outs = []
    for i in range(t):
        a = torch.exp(g[:, i]).view(b, h, 1, 1)
        s = a * s
        kt = k[:, i].unsqueeze(-1)
        vt = v[:, i].unsqueeze(-1)
        e = vt - torch.matmul(s.transpose(-2, -1), kt)
        s = s + beta[:, i].view(b, h, 1, 1) * torch.matmul(kt, e.transpose(-2, -1))
        outs.append(
            torch.matmul(s.transpose(-2, -1), q[:, i].unsqueeze(-1)).squeeze(-1)
        )
    o = torch.stack(outs, dim=1).to(dtype)
    return o, s


def gdn_chunked(q, k, v, g, beta, s0=None, chunk=64):
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    dev = q.device
    dtype = q.dtype
    q = q.float()
    k = k.float()
    v = v.float()
    g = g.float()
    beta = beta.float()
    s = s0.float() if s0 is not None else torch.zeros(b, h, dk, dv, device=dev)
    outs = []
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        c = end - start
        qc = q[:, start:end].transpose(1, 2)
        kc = k[:, start:end].transpose(1, 2)
        vc = v[:, start:end].transpose(1, 2)
        gc = g[:, start:end].transpose(1, 2)
        bc = beta[:, start:end].transpose(1, 2)
        loglam = torch.cumsum(gc, dim=-1)
        lam = torch.exp(loglam)
        eye = torch.eye(c, device=dev)
        strict = torch.tril(torch.ones(c, c, device=dev, dtype=torch.bool), diagonal=-1)
        incl = torch.tril(torch.ones(c, c, device=dev, dtype=torch.bool), diagonal=0)
        diff = loglam.unsqueeze(-1) - loglam.unsqueeze(-2)
        ratio_s = torch.exp(diff * strict)
        ratio_i = torch.exp(diff * incl)
        kkt = torch.matmul(kc, kc.transpose(-2, -1))
        qkt = torch.matmul(qc, kc.transpose(-2, -1))
        m0 = (kkt * bc.unsqueeze(-1)) * strict
        w = torch.linalg.solve_triangular(
            eye + m0, bc.unsqueeze(-1) * kc, upper=False, unitriangular=True
        )
        mg = (kkt * ratio_s * bc.unsqueeze(-1)) * strict
        u = torch.linalg.solve_triangular(
            eye + mg, bc.unsqueeze(-1) * vc, upper=False, unitriangular=True
        )
        ws = torch.matmul(w, s)
        o_local = torch.matmul(qkt * ratio_i * incl, u)
        o_state = lam.unsqueeze(-1) * (
            torch.matmul(qc, s) - torch.matmul(qkt * incl, ws)
        )
        outs.append((o_local + o_state).transpose(1, 2))
        lam_last = lam[:, :, -1].view(b, h, 1, 1)
        k_decay = kc * torch.exp(loglam[:, :, -1].unsqueeze(-1) - loglam).unsqueeze(-1)
        s = lam_last * (s - torch.matmul(kc.transpose(-2, -1), ws)) + torch.matmul(
            k_decay.transpose(-2, -1), u
        )
    o = torch.cat(outs, dim=1).to(dtype)
    return o, s
