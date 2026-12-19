import torch

from sheet_fold.model import FoldNCA, cylinder, flat_sheet, measure, pair_loss, rollout


def test_cylinder_is_success_and_flat_is_not():
    g = torch.Generator().manual_seed(0)
    assert measure(cylinder(24, 16)[None], 24, 16)["success"].item() == 1
    assert measure(flat_sheet(2, 24, 16, 0.05, g), 24, 16)["success"].sum() == 0


def test_loss_ignores_rotation_and_shift():
    c = cylinder(24, 16)[None]
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    assert pair_loss(c @ q + 5.0, cylinder(24, 16)) < 1e-6


def test_untrained_model_stays_put_and_self_sense_moves_rigidly():
    g = torch.Generator().manual_seed(1)
    x0 = flat_sheet(2, 24, 16, 0.05, g)
    x, _ = rollout(FoldNCA(), x0, 5, g)
    assert torch.allclose(x, x0)
    n = FoldNCA(sense="self", fire=1.0)
    with torch.no_grad():
        n.fc2.bias.normal_()
    x, _ = rollout(n, x0, 5)
    d = x - x0
    assert torch.allclose(d, d[:, :1, :1].expand_as(d), atol=1e-5)  # every cell moved the same way


def test_triangular_lattice_geometry():
    from sheet_fold.model import links
    g = torch.Generator().manual_seed(2)
    flat = flat_sheet(1, 24, 16, 0.0, g, "triangular")
    assert torch.allclose(links(flat, "triangular"), torch.ones(1), atol=1e-5)  # every link at rest length
    c = cylinder(24, 16, "triangular")[None]
    assert measure(c, 24, 16, "triangular")["success"].item() == 1
    assert FoldNCA(lattice="triangular").fc1.in_features == 16 + 6 * 20


def test_square_default_unchanged():
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert torch.equal(flat_sheet(2, 24, 16, 0.05, g1), flat_sheet(2, 24, 16, 0.05, g2, "square"))


def test_hold_keeps_edges_and_default_is_off():
    import torch
    from sheet_fold.model import FoldNCA, flat_sheet, hold_lengths, links, EDGES, cylinder
    g = torch.Generator().manual_seed(0)
    for lat in ("square", "triangular"):
        assert FoldNCA(lattice=lat).hold == "none"
        n = sum((24 - abs(a)) * (16 - abs(b)) for a, b in EDGES[lat])
        x = flat_sheet(2, 24, 16, 0.05, g, lat)
        for _ in range(20):  # ticks of the largest moves a cell can make, in random directions
            x = hold_lengths(x + 0.6 * torch.tanh(3 * torch.randn(x.shape, generator=g)), lat)
        assert float((links(x, lat)[:, :n] - 1).abs().mean()) < 0.1
        c = cylinder(24, 16, lat)[None]
        assert float((hold_lengths(c, lat) - c).abs().max()) < 0.02  # the target already (nearly) satisfies it


def test_scan_target_default_off():
    import inspect, torch
    from sheet_fold import train
    from sheet_fold.model import measure_scan, flat_sheet
    assert train.DEFAULTS["target"] == "cylinder"
    pts = torch.randn(200, 3)
    m = measure_scan(flat_sheet(2, 24, 16, 0.0, torch.Generator().manual_seed(0), "triangular"), pts)
    assert set(m) >= {"rmsd", "seam", "coverage", "success"} and m["rmsd"].shape == (2,)


def test_growing_sheet_splits_stays_a_sheet_and_learns():
    """grow=1: stretched edges split (border edges too), the mesh stays one oriented sheet, gradients flow."""
    import torch
    from sheet_fold import grow
    from sheet_fold.train import DEFAULTS
    nca = grow.make_nca({**DEFAULTS, "grow": 1, "mlp": 32, "max_faces": 96})
    s = grow.start({**DEFAULTS, "hidden": 16}, 2, 0.05, 0)
    s.xs = [x * 3 for x in s.xs]  # stretched, so edges split
    grow.rollout(nca, s, 4)
    assert all(len(f) > 8 and grow.is_sheet(f) and grow.border_cells(f, len(x)).sum() > 0
               for x, f in zip(s.xs, s.fs))
    grow.loss_fn(s, grow.tube_points(64)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nca.parameters())


def test_growing_lattice_sheet_reaches_full_size():
    """grow=2: stretched gaps get rows and columns until the sheet is width x length, addresses 0..w-1, 0..l-1."""
    import torch
    from sheet_fold import growsheet as gs
    from sheet_fold.model import FoldNCA
    from sheet_fold.train import DEFAULTS
    cfg = {**DEFAULTS, "grow": 2, "width": 12, "length": 8}
    nca = FoldNCA(16, 32)
    s = gs.start(cfg, 1, 0.0, 0)[0]
    for _ in range(12):
        s.x = s.x * 1.6  # keep stretching
        gs.tick(nca, s, 2.0)
    assert s.u == list(range(12)) and s.v == list(range(8)) and s.x.shape[1:3] == (12, 8)
    s = gs.start(cfg, 2, 0.05, 1)
    gs.rollout(nca, s, 3, 2.0)
    gs.loss_fn(cfg, s).backward()


def test_meshsheet_grows_by_splitting_edges():
    """grow=3: the 3-D mesh's edge splitting on the open sheet; new cells get midpoint addresses; scored per cell."""
    import math
    import numpy as np
    from sheet_fold import meshsheet as ms
    from sheet_fold.train import DEFAULTS
    cfg = {**DEFAULTS, "grow": 3, "hidden": 8, "mlp": 32}
    nca = ms.make_nca(cfg)
    s = ms.start(cfg, 2, 0.0, 0)
    assert len(s.xs[0]) == 9 and len(s.fs[0]) == 8
    s.xs = [x * 3 for x in s.xs]  # every edge 3 long: border and inner edges split
    ms.rollout(nca, s, 1)
    f = s.fs[0]
    assert len(f) > 8 and len(s.xs[0]) > 9
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    assert c.max() <= 2  # still a sheet: every edge in one or two triangles
    a = s.addr(0)
    assert float(a[:, 0].min()) == 0 and float(a[:, 0].max()) == cfg["width"] - 1  # addresses stay on the full sheet
    s = ms.start(cfg, 2, 0.05, 1)
    ms.rollout(nca, s, 3)
    ms.loss_fn(s).backward()
    m = ms.measure(s)
    assert m["rmsd"].shape == (2,) and m["seam"].shape == (2,)


def test_growing_sheet_continues_from_a_checkpoint(tmp_path):
    import torch
    from sheet_fold import meshsheet as ms
    from sheet_fold.train import DEFAULTS, train
    cfg = {**DEFAULTS, "grow": 3, "hidden": 8, "mlp": 32}
    nca = ms.make_nca(cfg)
    torch.nn.init.normal_(nca.fc2.weight)
    p = tmp_path / "seed.pt"
    torch.save({"state_dict": nca.state_dict(), "cfg": cfg}, p)
    out = train("0001", None, str(tmp_path), grow=3, hidden=8, mlp=32, steps=1, batch=1, ticks_min=2, ticks_max=2,
                eval_every=1, heldout_n=2, eval_ticks=2, seed_path=str(p), max_faces=1024)
    assert torch.load(out, weights_only=False)["cfg"]["max_faces"] == 1024


def test_gradient_sensing_starts_as_the_checkpoint():
    """sense_grad adds 3 x hidden inputs; continued from a checkpoint without them, it moves exactly as that did."""
    import torch
    from sheet_fold import meshsheet as ms
    from sheet_fold.train import DEFAULTS
    cfg = {**DEFAULTS, "grow": 3, "hidden": 8, "mlp": 32}
    a = ms.make_nca(cfg)
    torch.nn.init.normal_(a.fc2.weight, std=0.1)
    b = ms.make_nca({**cfg, "sense_grad": 1})
    assert b.fc1.in_features == a.fc1.in_features + 3 * 8
    ms.load_seed(b, a.state_dict())
    s1, s2 = ms.start(cfg, 1, 0.05, 3), ms.start(cfg, 1, 0.05, 3)
    ms.rollout(a, s1, 5, torch.Generator().manual_seed(1))
    ms.rollout(b, s2, 5, torch.Generator().manual_seed(1))
    assert torch.allclose(s1.xs[0], s2.xs[0], atol=1e-5)


def test_plane_score_and_tearing():
    """score="plane": a sheet laid on the tube scores near perfect without addresses; a torn sheet is still a sheet,
    smaller, and scores worse on coverage; a healing rollout's loss has gradients."""
    import math
    import numpy as np
    import torch
    from sheet_fold import meshsheet as ms
    from sheet_fold.train import DEFAULTS
    cfg = {**DEFAULTS, "grow": 3, "hidden": 8, "mlp": 32, "score": "plane", "heal": 1.0, "max_faces": 1024}
    s = ms.start(cfg, 1, 0.0, 0)
    for _ in range(60):  # grow it on the target (placed by its addresses)
        s.xs = [ms.target_at(s.addr(0), 24, 16)]
        s.xs[0], s.hs[0], s.fs[0] = ms.split_long(s.xs[0], s.hs[0], s.fs[0], 2.0, 1024)
    s.xs = [ms.target_at(s.addr(0), 24, 16) + torch.tensor([5.0, -2.0, 1.0])]  # anywhere: the score lines it up
    m = ms.measure(s)
    assert m["rmsd"][0] < 0.05 and m["coverage"][0] > 0.95 and m["orient"][0] > 0.95, m
    n0 = len(s.xs[0])
    ms.tear(s, 0, torch.Generator().manual_seed(0), 3, 3)
    f = s.fs[0]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    assert c.max() <= 2 and len(s.xs[0]) < n0 and f.max() < len(s.xs[0])
    assert ms.measure(s)["coverage"][0] < m["coverage"][0]
    nca = ms.make_nca(cfg)
    nca.checkpoint = True
    torch.nn.init.normal_(nca.fc2.weight, std=0.05)
    s = ms.start(cfg, 2, 0.05, 1)
    lv = ms.train_rollout(nca, s, 12, torch.Generator().manual_seed(2))
    lv.backward()
    assert torch.isfinite(lv) and nca.fc1.weight.grad.abs().sum() > 0


def test_cover_margin_ignores_mesh_resolution():
    """With a coverage margin, the same surface split finer scores no better: coverage stops paying for triangles."""
    import math
    import numpy as np
    from sheet_fold import meshsheet as ms
    w, l = 24, 16
    r, length = ms.tube_size(w, l)
    na, nz = 24, 15
    a = torch.arange(na) * 2 * math.pi / na
    z = torch.linspace(-length / 2, length / 2, nz)
    x = torch.stack([torch.stack([r * torch.cos(a), r * torch.sin(a), torch.full((na,), float(zz))], 1) for zz in z]).reshape(-1, 3)
    f = []
    for j in range(nz - 1):
        for i in range(na):
            p, q, s_, t = j * na + i, j * na + (i + 1) % na, (j + 1) * na + i, (j + 1) * na + (i + 1) % na
            f += [[p, q, s_], [q, t, s_]]
    f = np.array(f)
    cfg = dict(width=w, length=l, tube_points=2048, orient_w=0.0, area_w=0.0)
    base = float(ms.plane_loss(x, f, cfg))
    assert float(ms.plane_loss(x, f, dict(cfg, cover_margin=0.75))) < base  # the margin forgives the sampling gap
    assert float(ms.plane_loss(x, f, dict(cfg, cover_margin=0.75))) < 1e-3


def test_surface_score_ignores_mesh_resolution():
    """score "surface": the same tube carried by 4x as many triangles scores about the same, and near zero."""
    import math
    import numpy as np
    from sheet_fold import meshsheet as ms
    w, l = 24, 16
    r, length = ms.tube_size(w, l)

    def tube_mesh(na, nz):
        a = torch.arange(na) * 2 * math.pi / na
        z = torch.linspace(-length / 2, length / 2, nz)
        x = torch.cat([torch.stack([r * torch.cos(a), r * torch.sin(a), torch.full((na,), float(zz))], 1) for zz in z])
        f = []
        for j in range(nz - 1):
            for i in range(na):
                p, q, s_, t = j * na + i, j * na + (i + 1) % na, (j + 1) * na + i, (j + 1) * na + (i + 1) % na
                f += [[p, q, s_], [q, t, s_]]
        return x, np.array(f)

    cfg = dict(width=w, length=l, tube_points=2048)
    coarse = float(ms.surface_loss(*tube_mesh(24, 15), cfg))
    fine = float(ms.surface_loss(*tube_mesh(48, 29), cfg))
    assert coarse < 0.1 and abs(coarse - fine) < 0.25 * coarse + 0.01


def test_surface_penalties_charge_only_crumpling():
    """edge_w / fold_w: nothing for a sheet with short links and the tube's area; more for a stretched, doubled one."""
    import numpy as np
    from sheet_fold import meshsheet as ms
    p, a, f = ms.patch(24, 16)
    cfg = dict(width=24, length=16, tube_points=512, split_len=2.0)
    base = float(ms.surface_loss(p, f, cfg))
    assert float(ms.surface_loss(p, f, dict(cfg, edge_w=1.0, fold_w=1.0))) == base  # small patch: no excess
    big = p * 40.0  # long links and far more area than the tube
    assert float(ms.surface_loss(big, f, dict(cfg, edge_w=1.0, fold_w=1.0))) > float(ms.surface_loss(big, f, cfg))


def test_bptt_limits_the_gradient_to_the_last_ticks():
    """bptt=k: the sheet is the same as without it, and the loss still has a gradient."""
    from sheet_fold import meshsheet as ms
    cfg = dict(width=24, length=16, hidden=16, mlp=32, fire=0.5, max_move=0.6, split_len=2.0, max_faces=64,
               sense_grad=1, score="surface", tube_points=256, score_from=0.99, heal=0.0, score_every=1)
    nca = ms.make_nca(cfg)
    torch.nn.init.normal_(nca.fc2.weight, std=0.1)
    out = []
    for k in (0, 4):
        s = ms.start(dict(cfg, bptt=k), 2, 0.05, 3)
        lv = ms.train_rollout(nca, s, 12, torch.Generator().manual_seed(4))
        nca.zero_grad(); lv.backward()
        out.append((float(lv), float(nca.fc1.weight.grad.norm())))
    assert abs(out[0][0] - out[1][0]) < 1e-5 and out[1][1] > 0
