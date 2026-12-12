import time, logging, sys
logging.disable(logging.WARNING)
import warnings; warnings.filterwarnings("ignore")
from rdkit import Chem
from chemprop.data.splitting import make_split_indices
A="CNOS"
def smi(k):
    s=""
    for _ in range(8): s+=A[k%4]; k//=4
    return "C"+s
for n in [40000,80000,160000]:
    mols=[Chem.MolFromSmiles(smi(k)) for k in range(n)]
    t=time.time(); make_split_indices(mols,"random_with_repeated_smiles",(0.8,0.1,0.1),0); dt=time.time()-t
    print(f"n={n}: random_with_repeated_smiles {dt:.2f}s", flush=True)
