import warnings, logging; warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import torch
from chemprop.data import LazyMoleculeDatapoint, CuikmolmakerDataset, build_dataloader
from chemprop.featurizers.molgraph.molecule import CuikmolmakerMolGraphFeaturizer
from chemprop import nn, models
f=CuikmolmakerMolGraphFeaturizer("V2")
ds=CuikmolmakerDataset([LazyMoleculeDatapoint(smiles=s, y=None) for s in ["CCO","c1ccccc1",""]], f)
dl=build_dataloader(ds,batch_size=8,shuffle=False)
m=models.MPNN(nn.BondMessagePassing(d_v=f.atom_fdim,d_e=f.bond_fdim), nn.MeanAggregation(), nn.RegressionFFN()); m.eval()
with torch.no_grad():
    out=[m.predict_step(b,0) for b in dl]
print("inputs:", len(ds), "predictions:", sum(len(o) for o in out))
