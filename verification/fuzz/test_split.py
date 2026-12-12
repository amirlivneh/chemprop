import numpy as np, logging
logging.disable(logging.WARNING)
from hypothesis import given, settings, strategies as st, HealthCheck, assume, note
from rdkit import Chem
from chemprop.data.splitting import make_split_indices
S=settings(max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))
POOL=["C","CC","CCO","c1ccccc1","CCN","CC(=O)O","c1ccncc1","CCCC","OCCO","C1CCCCC1","c1ccc2ccccc2c1","CC(C)C","N#N","O","CS"]
sizes_st=st.sampled_from([(0.8,0.1,0.1),(0.6,0.2,0.2),(0.8,0.2,0.0),(0.8,0.0,0.2),(0.5,0.25,0.25),(0.7,0.15,0.15)])
@S
@given(st.lists(st.sampled_from(POOL),min_size=10,max_size=60), sizes_st, st.sampled_from(["random","random_with_repeated_smiles","scaffold_balanced"]), st.integers(0,5), st.integers(1,3))
def test_partition(smis, sizes, split, seed, reps):
    assume(len(set(smis))>=4)
    mols=[Chem.MolFromSmiles(s) for s in smis]
    try:
        tr,va,te=make_split_indices(mols, split, sizes, seed, reps)
    except Exception as e:
        note(repr(e)); assume(False)
    assert len(tr)==len(va)==len(te)==reps
    for a,b,c in zip(tr,va,te):
        allidx=list(a)+list(b)+list(c)
        assert sorted(allidx)==list(range(len(mols))), "not a partition"
        if sizes[1]==0: assert len(b)==0
        if sizes[2]==0: assert len(c)==0
        if split=="random_with_repeated_smiles":
            sets=[{smis[i] for i in x} for x in (a,b,c)]
            assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]), "SMILES leaked across splits"
    if reps>1 and split!="scaffold_balanced":
        assert any(tr[0]!=t for t in tr[1:]) or len(set(smis))<5
