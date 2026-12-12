"""Regression tests for issues found by property-based fuzzing and formal models."""

import logging

import numpy as np
import pytest
from rdkit import Chem
from sklearn.preprocessing import StandardScaler
import torch

from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader, make_split_indices
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn.agg import AttentiveAggregation
from chemprop.nn.ffn import ConstrainerFFN
from chemprop.nn.transforms import ScaleTransform
from chemprop.schedulers import build_NoamLike_LRSched


def test_to_standard_scaler_with_anti_pad_round_trips():
    X = np.random.default_rng(0).normal(2.0, 5.0, size=(20, 3))
    scaler = StandardScaler().fit(X)
    transform = ScaleTransform.from_standard_scaler(scaler, pad=10)

    new_scaler = transform.to_standard_scaler(anti_pad=10)

    np.testing.assert_allclose(new_scaler.mean_, scaler.mean_, rtol=1e-6)
    np.testing.assert_allclose(new_scaler.scale_, scaler.scale_, rtol=1e-6)
    np.testing.assert_allclose(new_scaler.transform(X), scaler.transform(X), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cache", [False, True])
def test_reset_refreshes_featurized_extra_atom_features(cache):
    smis = ["CCO", "CCN", "c1ccccc1"]
    dps = [
        MoleculeDatapoint.from_smi(
            smi, y=[1.0], V_f=np.full((Chem.MolFromSmiles(smi).GetNumAtoms(), 1), 10.0 * (i + 1))
        )
        for i, smi in enumerate(smis)
    ]
    dset = MoleculeDataset(dps, SimpleMoleculeMolGraphFeaturizer(extra_atom_fdim=1))
    dset.normalize_inputs("V_f")
    dset.cache = cache

    dset.reset()

    assert dset[0].mg.V[0, -1] == pytest.approx(dset.V_fs[0][0, 0]) == pytest.approx(10.0)


def test_class_balance_dataloader_never_yields_batch_of_one():
    smis = ["CCO", "CCN", "CCC", "c1ccccc1", "CO"]
    ys = [[1.0], [1.0], [0.0], [0.0], [0.0]]
    dset = MoleculeDataset([MoleculeDatapoint.from_smi(s, y=y) for s, y in zip(smis, ys)])

    loader = build_dataloader(dset, batch_size=3, class_balance=True, seed=0)

    assert all(len(batch.bmg) > 1 for batch in loader)


def test_attentive_aggregation_large_logits_is_finite():
    agg = AttentiveAggregation(output_size=4)
    with torch.no_grad():
        agg.W.weight.fill_(30.0)
        agg.W.bias.fill_(0.0)
    H = torch.ones(3, 4)

    out = agg(H, torch.tensor([0, 0, 1]))

    torch.testing.assert_close(out, torch.ones(2, 4))


def test_constrainer_large_fingerprints_is_finite_and_satisfies_constraints():
    torch.manual_seed(0)
    constrainer = ConstrainerFFN(n_constraints=1, fp_dim=8)
    fp = torch.randn(5, 8) * 1000
    batch = torch.tensor([0, 0, 0, 1, 1])
    preds = torch.randn(5, 1)
    constraints = torch.tensor([[1.0], [-2.0]])

    out = constrainer(fp, preds, batch, constraints)

    assert torch.isfinite(out).all()
    sums = torch.zeros(2, 1).index_add_(0, batch, out)
    torch.testing.assert_close(sums, constraints, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("init_lr,max_lr,final_lr", [(0.0, 1e-3, 1e-4), (1e-4, 1e-3, 0.0)])
def test_noam_scheduler_rejects_non_positive_lrs(init_lr, max_lr, final_lr):
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=init_lr)
    with pytest.raises(ValueError):
        build_NoamLike_LRSched(opt, 2, 10, init_lr, max_lr, final_lr)


def test_random_with_repeated_smiles_groups_duplicates(caplog):
    caplog.set_level(logging.ERROR)
    smis = ["C", "CC", "CCC", "CCCC", "CCO", "CCN", "c1ccccc1", "CO", "CN", "CS"] * 3
    mols = [Chem.MolFromSmiles(s) for s in smis]

    train, val, test = make_split_indices(mols, "random_with_repeated_smiles", (0.6, 0.2, 0.2), 0)

    splits = [set(smis[i] for i in idxs) for idxs in (train[0], val[0], test[0])]
    assert sorted(train[0] + val[0] + test[0]) == list(range(len(smis)))
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])
