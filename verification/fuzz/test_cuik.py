import numpy as np, torch
from hypothesis import given, settings, strategies as st, HealthCheck, note
from rdkit import Chem
from molgen import mols
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer, MultiHotAtomFeaturizer
from chemprop.featurizers.molgraph.molecule import CuikmolmakerMolGraphFeaturizer
from chemprop.data.collate import BatchMolGraph
S=settings(max_examples=300, deadline=None, suppress_health_check=list(HealthCheck))
import pytest
@pytest.mark.parametrize("mode",["V1","V2","ORGANIC"])
@S
@given(st.lists(mols(), min_size=1, max_size=4))
def test_cuik_vs_simple(mode, ms):
    ms=[Chem.RemoveHs(m) for m in ms]
    smis=[Chem.MolToSmiles(m) for m in ms]
    ms=[Chem.MolFromSmiles(s) for s in smis]
    f=SimpleMoleculeMolGraphFeaturizer(atom_featurizer=getattr(MultiHotAtomFeaturizer, mode.lower())())
    b=BatchMolGraph([f(m) for m in ms])
    c=CuikmolmakerMolGraphFeaturizer(mode)(smis)
    note(str(smis))
    assert b.V.shape==c.V.shape, (b.V.shape,c.V.shape)
    assert b.E.shape==c.E.shape
    dv=(b.V-c.V.float()).abs()
    if not torch.allclose(b.V,c.V.float(),atol=1e-4):
        r,col=torch.nonzero(dv>1e-4)[0].tolist()
        raise AssertionError(f"V differ atom {r} col {col}: simple={b.V[r,col]} cuik={c.V[r,col]}; n diff={int((dv>1e-4).sum())}")
    assert torch.equal(b.batch, c.batch.long())
    assert torch.equal(b.edge_index, c.edge_index.long())
    assert torch.equal(b.rev_edge_index, c.rev_edge_index.long())
    assert torch.allclose(b.E,c.E.float())
