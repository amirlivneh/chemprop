import warnings, logging; warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import numpy as np, torch
from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
from chemprop import nn, models
smis=["CCO","CCN","CCC","c1ccccc1","CO"]; ys=[[1],[1],[0],[0],[0]]
ds=MoleculeDataset([MoleculeDatapoint.from_smi(s,y=np.array(y,float)) for s,y in zip(smis,ys)])
dl=build_dataloader(ds,batch_size=3,class_balance=True,seed=0)
print("batch sizes:", [len(b.bmg) for b in dl], "drop_last:", dl.drop_last)
m=models.MPNN(nn.BondMessagePassing(), nn.MeanAggregation(), nn.BinaryClassificationFFN(), batch_norm=True)
m.train()
try:
    for b in dl: m.training_step(b,0)
    print("ok")
except Exception as e: print("training_step:", type(e).__name__, str(e)[:90])
