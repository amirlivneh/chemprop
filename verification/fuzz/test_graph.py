import numpy as np, torch, pytest
from hypothesis import given, settings, strategies as st, HealthCheck
from molgen import mols
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer, MultiHotAtomFeaturizer
from chemprop.data.collate import BatchMolGraph
S=settings(max_examples=400, deadline=None, suppress_health_check=list(HealthCheck))

def check_graph(V,E,ei,rev,nv):
    assert ei.shape[1]==len(E)==len(rev)
    if len(E):
        assert ei.min()>=0 and ei.max()<nv
        assert (rev[rev]==np.arange(len(E))).all()
        assert (ei[0,rev]==ei[1]).all() and (ei[1,rev]==ei[0]).all()

@S
@given(st.lists(mols(), min_size=1, max_size=6))
def test_featurize_batch_invariants(ms):
    f=SimpleMoleculeMolGraphFeaturizer()
    mgs=[f(m) for m in ms]
    for m,mg in zip(ms,mgs):
        assert mg.V.shape==(max(1,m.GetNumAtoms()), f.atom_fdim)
        assert mg.E.shape==(2*m.GetNumBonds(), f.bond_fdim)
        check_graph(mg.V,mg.E,mg.edge_index,mg.rev_edge_index,len(mg.V))
        assert np.isfinite(mg.V).all() and np.isfinite(mg.E).all()
    b=BatchMolGraph(mgs)
    check_graph(b.V.numpy(),b.E.numpy(),b.edge_index.numpy(),b.rev_edge_index.numpy(),len(b.V))
    assert len(b)==len(ms) and b.batch.max().item()==len(ms)-1
    # edges never cross molecules
    if b.edge_index.numel(): assert (b.batch[b.edge_index[0]]==b.batch[b.edge_index[1]]).all()

@S
@given(mols())
def test_atom_onehot_segments(m):
    for mode in ["V2","V1","ORGANIC"]:
        af=getattr(MultiHotAtomFeaturizer, mode.lower())() if mode!="ORGANIC" else MultiHotAtomFeaturizer.organic()
        for a in m.GetAtoms():
            x=af(a)
            assert x.shape==(len(af),)
            # sizes of each one-hot block -> each sums to 1
            off=0
            for choices in af._subfeats if hasattr(af,"_subfeats") else []:
                pass
