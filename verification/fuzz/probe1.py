import torch, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import matthews_corrcoef, r2_score
from chemprop.nn.metrics import BinaryMCCMetric, MulticlassMCCMetric, R2Score, MSE, BoundedMSE
from chemprop.nn.agg import MeanAggregation, SumAggregation, AttentiveAggregation

# 1. BinaryMCC default weights broadcasting (b == t)
torch.manual_seed(0)
b=t=3
preds=torch.tensor([[0.9,0.1,0.8],[0.2,0.7,0.6],[0.95,0.3,0.1]]); tg=torch.tensor([[1.,0,1],[0,1,1],[1,0,0]])
m=BinaryMCCMetric(); m.update(preds,tg); a=m.compute()
m2=BinaryMCCMetric(); m2.update(preds,tg,weights=torch.ones(3,1)); b2=m2.compute()
print("BinaryMCC weights=None vs ones(b,1):", a.item(), b2.item())
m3=BinaryMCCMetric(); w=torch.tensor([1.,2.,3.]); m3.update(preds,tg,weights=w); m4=BinaryMCCMetric(); m4.update(preds,tg,weights=w.view(-1,1))
print("BinaryMCC weights (b,) vs (b,1):", m3.compute().item(), m4.compute().item())
try:
    m5=BinaryMCCMetric(); m5.update(torch.rand(4,2), torch.randint(0,2,(4,2)).float()); print(m5.compute())
except Exception as e: print("BinaryMCC b!=t, weights=None ->", type(e).__name__, e)

# 2. Binary MCC metric soft vs hard
preds=torch.tensor([[0.6],[0.6],[0.4],[0.4]]); tg=torch.tensor([[1.],[1.],[0.],[0.]])
m=BinaryMCCMetric(); m.update(preds,tg,weights=torch.ones(4,1))
print("binary-mcc metric:", m.compute().item(), "sklearn hard MCC:", matthews_corrcoef(tg.view(-1), (preds.view(-1)>0.5)))

# 3. probability-vs-logit heuristic: logits all in [0,1]
logits=torch.tensor([[0.9],[0.8],[0.2],[0.1]])
m=BinaryMCCMetric(); m.update(logits,tg,weights=torch.ones(4,1)); print("logits in [0,1] treated as probs:", m.compute().item(), "true (sigmoid):", end=" ")
m=BinaryMCCMetric(); m.update(logits.sigmoid(),tg,weights=torch.ones(4,1)); print(m.compute().item())

# 4. R2 multi-task pooled
y=torch.tensor([[0.,100.],[1.,200.],[2.,300.],[3.,400.]]); p=y.clone(); p[:,0]=torch.tensor([3.,2.,1.,0.])
r=R2Score(); r.update(p,y,torch.ones_like(y,dtype=torch.bool)); print("R2 chemprop:", r.compute().item(), "sklearn uniform avg:", r2_score(y,p))

# 5. Aggregation empty trailing graph
H=torch.randn(3,4); batch=torch.tensor([0,0,1])
print("Mean agg rows for intended 3 graphs:", MeanAggregation()(H,batch).shape)
# 6. Attentive overflow
att=AttentiveAggregation(output_size=4)
with torch.no_grad():
    att.W.weight.fill_(30.); att.W.bias.fill_(0.)
H=torch.ones(3,4)
print("Attentive agg large logits:", att(H,torch.tensor([0,0,1])))
