import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from hypothesis import given, settings, HealthCheck, assume
from sklearn.metrics import matthews_corrcoef
from chemprop.nn import metrics as M
from test_metrics import cls_data
S=settings(max_examples=1000, deadline=None, suppress_health_check=list(HealthCheck))
@S
@given(cls_data())
def test_multiclass_mcc_nondegenerate(d):
    logits,y,mask,w=d
    p=torch.tensor(logits).softmax(-1)
    for j in range(y.shape[1]):
        mk=mask[:,j]; assume(mk.sum()>1)
        assume(len(set(y[mk,j]))>1 and len(set(p[mk,j].argmax(-1).tolist()))>1)
    m=M.MulticlassMCCMetric(task_weights=torch.ones(y.shape[1]))
    m.update(p, torch.tensor(y).float(), torch.tensor(mask), torch.tensor(w))
    ref=np.mean([matthews_corrcoef(y[mask[:,j],j], p[mask[:,j],j].argmax(-1).numpy(), sample_weight=w[mask[:,j]]) for j in range(y.shape[1])])
    assert abs(m.compute().item()-ref)<1e-4
@S
@given(cls_data())
def test_multiclass_mcc_bounded(d):
    logits,y,mask,w=d
    p=torch.tensor(logits).softmax(-1)
    m=M.MulticlassMCCMetric(task_weights=torch.ones(y.shape[1]))
    m.update(p, torch.tensor(y).float(), torch.tensor(mask), torch.tensor(w))
    v=m.compute().item()
    assert -1-1e-5<=v<=1+1e-5, v
