import numpy as np
from rdkit import Chem
from chemprop.data import MoleculeDatapoint, MoleculeDataset
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
smis=["CCO","CCN","c1ccccc1"]
dps=[MoleculeDatapoint.from_smi(s, y=[1.0], V_f=np.full((Chem.MolFromSmiles(s).GetNumAtoms(),1), 10.0*(i+1))) for i,s in enumerate(smis)]
for cache in [False, True]:
    ds=MoleculeDataset(dps, SimpleMoleculeMolGraphFeaturizer(extra_atom_fdim=1))
    ds.normalize_inputs("V_f")
    ds.cache=cache
    ds.reset()
    print(f"cache={cache}: V_fs[0][0]={ds.V_fs[0][0,0]:.2f} (raw) but featurized graph uses {ds[0].mg.V[0,-1]:.2f}")
