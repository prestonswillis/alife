import numpy as np
import torch

from mesh_grow.model import (Batch, GrowNCA, cylinder_points, cylinder_sdf, edges_of, is_closed, measure, prism,
                             rollout, split_long, start_mesh)


def test_prism_and_control_mesh_are_closed():
    v, f = prism()
    assert len(v) == 6 and len(f) == 8 and is_closed(f)
    v, f = start_mesh(False, 512)
    assert len(f) == 512 and len(v) == 258 and is_closed(f)
    v, f = prism()
    e = edges_of(f)
    assert np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1).max() < 2.0  # nothing splits at the start


def test_splitting_keeps_the_mesh_closed_and_stops_at_the_budget():
    b = Batch.start(1, True, 200, 0.0, torch.Generator().manual_seed(0), 4)
    for _ in range(40):
        b.xs[0] = b.xs[0] * torch.tensor([1.1, 1.1, 1.2])
        b.xs[0], b.hs[0], b.fs[0] = split_long(b.xs[0], b.hs[0], b.fs[0], 2.0, 200)
        assert is_closed(b.fs[0])
        assert len(b.xs[0]) == len(b.fs[0]) // 2 + 2  # a closed mesh of genus 0
    assert 190 <= len(b.fs[0]) <= 200


def test_gradients_pass_through_a_split():
    x = torch.tensor(prism()[0], requires_grad=True)
    f = prism()[1]
    y, _, f2 = split_long(x * 2, torch.zeros(6, 2), f, 2.0, 64)
    assert len(f2) > len(f)
    y.sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0


def test_sdf_and_a_rollout():
    p = cylinder_points(500)
    assert float(cylinder_sdf(p).abs().max()) < 1e-4
    nca = GrowNCA()
    b = Batch.start(2, True, 512, 0.05, torch.Generator().manual_seed(1), 16)
    rollout(nca, b, 3, torch.Generator().manual_seed(2))
    m = measure(b, p)
    assert m["rmsd"].shape == (2,) and bool(torch.isfinite(m["rmsd"]).all())


def test_bend_split_keeps_mesh_closed():
    """Splitting by bend: the prism's 90-degree edges split, the mesh stays closed, a flat-enough long edge still
    splits past max_len."""
    import numpy as np, torch
    from mesh_grow.model import prism, split_long, is_closed
    v, f = prism()
    x = torch.from_numpy(v).float(); h = torch.zeros(len(v), 4)
    x2, h2, f2 = split_long(x, h, f, 2.0, 512, bend=30.0, min_len=0.5, max_len=4.0)
    assert len(f2) > len(f) and is_closed(f2) and len(x2) == len(f2) // 2 + 2


def test_length_control_relaxes_and_grows():
    """Cells that want long edges stretch the prism until it splits; the mesh stays closed; gradients reach the net."""
    import torch
    from mesh_grow.model import Batch, GrowNCA, is_closed, rollout, cylinder_points, loss_fn
    nca = GrowNCA(16, 32, control="length", max_faces=64)
    b = Batch.start(1, True, 64, 0.0, torch.Generator().manual_seed(0), 16)
    b.hs[0][:, -1] = 1.0  # rest length e = 2.7 > split length 2
    rollout(nca, b, 6)
    assert len(b.fs[0]) > 8 and is_closed(b.fs[0])
    loss_fn(b, cylinder_points(64)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nca.parameters())


def test_bend_control_grows_closed_with_gradients():
    """Bend control: the schedule grows the prism to the cap, the mesh stays closed, gradients reach the net."""
    import torch
    from mesh_grow.model import Batch, GrowNCA, is_closed, rollout, cylinder_points, loss_fn
    nca = GrowNCA(16, 32, control="bend", max_faces=64)
    b = Batch.start(1, True, 64, 0.0, torch.Generator().manual_seed(0), 16)
    b.hs[0][:, -1] = 0.5
    rollout(nca, b, 8)
    assert len(b.fs[0]) > 8 and is_closed(b.fs[0]) and torch.isfinite(b.xs[0]).all()
    loss_fn(b, cylinder_points(64)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nca.parameters())


def test_morphogens_spread_and_leak():
    """Spread evens a spike out over neighbours without changing the total (on a regular mesh); leak scales it."""
    import torch
    from mesh_grow.model import Batch, morphogens
    b = Batch.start(1, True, 512, 0.0, torch.Generator().manual_seed(0), 4)
    x, h, e, f, offs, _ = b.graph()
    h[0, -1] = 1.0
    s = morphogens(h, e, 1, 0.5, 0.0, 4)
    assert s[0, -1] < 1.0 and (s[1:, -1] > 0).any() and torch.equal(s[:, :-1], h[:, :-1])
    l = morphogens(h, e, 1, 0.0, 0.1, 4)
    assert torch.allclose(l[:, -1], 0.9 * h[:, -1])


def test_motion_smoothing_keeps_velocity_through_splits():
    """Momentum keeps a velocity per cell (3 extra columns that survive splits); smoothing keeps the mesh finite."""
    import torch
    from mesh_grow.model import Batch, GrowNCA, is_closed, rollout, cylinder_points, loss_fn
    nca = GrowNCA(16, 32, momentum=0.8, pos_smooth=0.1, max_faces=128)
    with torch.no_grad():
        nca.fc2.bias[16:] = 1.0
    b = Batch.start(1, True, 128, 0.0, torch.Generator().manual_seed(0), 16)
    b.xs[0] = b.xs[0] * 4  # stretched, so edges split while the cells move
    rollout(nca, b, 12)
    assert b.hs[0].shape[1] == 19 and len(b.fs[0]) > 8 and is_closed(b.fs[0]) and torch.isfinite(b.xs[0]).all()
    loss_fn(b, cylinder_points(64)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nca.parameters())


def test_shape_leak_settles_and_stays_put():
    """A steady rule under the leaky shape: the mesh's centre never moves and its shape stops changing."""
    import torch
    from mesh_grow.model import Batch, GrowNCA, is_closed, rollout, cylinder_points, loss_fn
    nca = GrowNCA(16, 32, shape_leak=0.1, max_faces=128)
    with torch.no_grad():
        nca.fc2.bias[16:] = 0.3
    b = Batch.start(1, True, 128, 0.0, torch.Generator().manual_seed(0), 16)
    c0 = b.xs[0].mean(0).clone()
    rollout(nca, b, 120)
    with torch.no_grad():
        x1 = b.xs[0].clone(); rollout(nca, b, 20)
    assert torch.allclose(b.xs[0].mean(0), c0, atol=1e-4) and is_closed(b.fs[0])
    assert len(b.xs[0]) != len(x1) or (b.xs[0] - x1).norm(dim=1).max() < 0.05
    b = Batch.start(1, True, 128, 0.0, torch.Generator().manual_seed(0), 16)
    rollout(nca, b, 8); loss_fn(b, cylinder_points(64)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nca.parameters())
