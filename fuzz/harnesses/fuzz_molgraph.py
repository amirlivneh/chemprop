#!/usr/bin/env python3
"""Fuzz SMILES parsing (make_mol) and SimpleMoleculeMolGraphFeaturizer.

Checks structural invariants of the produced MolGraph for every SMILES RDKit accepts.
"""


import _common

with _common.instrumented_imports():
    import numpy as np

    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.featurizers.atom import AtomFeatureMode, get_multi_hot_atom_featurizer
    from chemprop.utils import make_mol

_common.quiet_rdkit()

FEATURIZERS = [
    SimpleMoleculeMolGraphFeaturizer(atom_featurizer=get_multi_hot_atom_featurizer(mode))
    for mode in AtomFeatureMode
]


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    flags, mode_idx = data[0], data[1]
    smi = data[2:].decode("utf-8", errors="ignore")
    if not smi or "\x00" in smi:
        return
    keep_h, add_h, ignore_stereo, reorder = (bool(flags >> i & 1) for i in range(4))
    try:
        mol = make_mol(
            smi, keep_h=keep_h, add_h=add_h, ignore_stereo=ignore_stereo, reorder_atoms=reorder
        )
    except RuntimeError:
        return  # invalid SMILES is reported as RuntimeError by design

    featurizer = FEATURIZERS[mode_idx % len(FEATURIZERS)]
    n_atoms, n_bonds = mol.GetNumAtoms(), mol.GetNumBonds()
    mg = featurizer(mol)

    assert mg.V.shape == (max(n_atoms, 1), featurizer.atom_fdim), (mg.V.shape, n_atoms)
    assert mg.E.shape == (2 * n_bonds, featurizer.bond_fdim), (mg.E.shape, n_bonds)
    assert mg.edge_index.shape == (2, 2 * n_bonds)
    assert mg.rev_edge_index.shape == (2 * n_bonds,)
    assert np.isfinite(mg.V).all() and np.isfinite(mg.E).all()
    if n_bonds:
        assert mg.edge_index.min() >= 0 and mg.edge_index.max() < n_atoms
        # the reverse of every edge is its partner, and reversing twice is the identity
        rev = mg.rev_edge_index
        assert (rev[rev] == np.arange(2 * n_bonds)).all()
        assert (mg.edge_index[0, rev] == mg.edge_index[1]).all()
        assert (mg.edge_index[1, rev] == mg.edge_index[0]).all()
        assert (mg.E[rev] == mg.E).all()


if __name__ == "__main__":
    _common.run(test_one_input)
