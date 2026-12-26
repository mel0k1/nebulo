import torch

from nebulo.gdn import gdn_chunked, gdn_recurrent


def test_chunked_matches_recurrent_with_state():
    torch.manual_seed(0)
    b, t, h, dk, dv = 2, 37, 3, 8, 12
    q = torch.randn(b, t, h, dk)
    k = torch.randn(b, t, h, dk) * 0.5
    v = torch.randn(b, t, h, dv)
    g = -torch.rand(b, t, h) * 0.4
    beta = torch.sigmoid(torch.randn(b, t, h) * 2.0)
    s0 = torch.randn(b, h, dk, dv)
    o1, s1 = gdn_recurrent(q, k, v, g, beta, s0)
    o2, s2 = gdn_chunked(q, k, v, g, beta, s0, chunk=7)
    assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4), (o1 - o2).abs().max()
    assert torch.allclose(s1, s2, atol=1e-4, rtol=1e-4), (s1 - s2).abs().max()


def test_chunked_matches_recurrent_zero_state():
    torch.manual_seed(1)
    b, t, h, dk, dv = 1, 64, 2, 16, 16
    q = torch.randn(b, t, h, dk)
    k = torch.randn(b, t, h, dk) * 0.5
    v = torch.randn(b, t, h, dv)
    g = -torch.rand(b, t, h) * 0.2
    beta = torch.sigmoid(torch.randn(b, t, h))
    o1, s1 = gdn_recurrent(q, k, v, g, beta)
    o2, s2 = gdn_chunked(q, k, v, g, beta, chunk=64)
    assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s1, s2, atol=1e-4, rtol=1e-4)


def test_gradients_flow():
    torch.manual_seed(2)
    b, t, h, dk, dv = 1, 12, 2, 8, 8
    q = torch.randn(b, t, h, dk, requires_grad=True)
    k = torch.randn(b, t, h, dk, requires_grad=True)
    v = torch.randn(b, t, h, dv, requires_grad=True)
    g = -torch.rand(b, t, h)
    beta = torch.sigmoid(torch.randn(b, t, h))
    o, _ = gdn_chunked(q, k, v, g, beta, chunk=5)
    o.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


if __name__ == "__main__":
    test_chunked_matches_recurrent_with_state()
    test_chunked_matches_recurrent_zero_state()
    test_gradients_flow()
    print("gdn tests ok")
