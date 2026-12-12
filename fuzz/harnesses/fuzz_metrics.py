#!/usr/bin/env python3
"""Fuzz regression losses/metrics with random predictions, targets, masks and weights."""

import math

import _common
import atheris

with _common.instrumented_imports():
    import torch

    from chemprop.nn.metrics import (
        MAE,
        MSE,
        RMSE,
        BoundedMAE,
        BoundedMSE,
        BoundedRMSE,
        PointQuantileLoss,
        R2Score,
    )


def _floats(fdp, n, lo=-1e3, hi=1e3):
    return [fdp.ConsumeFloatInRange(lo, hi) for _ in range(n)]


def test_one_input(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    b = fdp.ConsumeIntInRange(1, 12)
    t = fdp.ConsumeIntInRange(1, 4)
    preds = torch.tensor(_floats(fdp, b * t)).view(b, t)
    targets = torch.tensor(_floats(fdp, b * t)).view(b, t)
    mask = torch.tensor([fdp.ConsumeBool() for _ in range(b * t)]).view(b, t)
    mask[0, 0] = True
    lt_mask = torch.tensor([fdp.ConsumeBool() for _ in range(b * t)]).view(b, t)
    gt_mask = torch.tensor([fdp.ConsumeBool() for _ in range(b * t)]).view(b, t) & ~lt_mask
    weights = torch.tensor(_floats(fdp, b, 0.0, 10.0))
    task_weights = _floats(fdp, t, 0.0, 10.0)
    args = (preds, targets, mask, weights, lt_mask, gt_mask)

    vals = {}
    for cls in (MSE, MAE, RMSE, BoundedMSE, BoundedMAE, BoundedRMSE):
        m = cls(task_weights=task_weights)
        m.update(*args)
        v = m.compute().item()
        assert math.isfinite(v) and v >= 0, (cls.__name__, v)
        vals[cls.__name__] = v

    assert math.isclose(vals["RMSE"], math.sqrt(vals["MSE"]), rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(
        vals["BoundedRMSE"], math.sqrt(vals["BoundedMSE"]), rel_tol=1e-4, abs_tol=1e-4
    )
    # bounded losses can only forgive error, never add it
    assert vals["BoundedMSE"] <= vals["MSE"] * (1 + 1e-5) + 1e-5
    assert vals["BoundedMAE"] <= vals["MAE"] * (1 + 1e-5) + 1e-5

    # with uniform weights, MAE <= RMSE (Jensen)
    ones = torch.ones(b)
    mae, mse = MAE(), MSE()
    mae.update(preds, targets, mask, ones)
    mse.update(preds, targets, mask, ones)
    assert mae.compute().item() <= math.sqrt(mse.compute().item()) * (1 + 1e-4) + 1e-4

    # a perfect prediction has zero loss
    zero = MSE()
    zero.update(targets, targets, mask, weights)
    assert zero.compute().item() == 0.0

    alpha = fdp.ConsumeFloatInRange(0.01, 0.99)
    q = PointQuantileLoss(alpha=alpha)
    q.update(*args)
    qv = q.compute().item()
    assert math.isfinite(qv) and qv >= 0, qv

    r2 = R2Score()
    r2.update(preds, targets, mask)
    if mask.sum() >= 2:
        r2.compute()  # torchmetrics needs two samples


if __name__ == "__main__":
    _common.run(test_one_input)
