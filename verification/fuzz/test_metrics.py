import numpy as np, torch, warnings, pytest
warnings.filterwarnings("ignore")
from hypothesis import given, settings, strategies as st, HealthCheck, assume, note
from hypothesis.extra.numpy import arrays
from sklearn.metrics import matthews_corrcoef, roc_auc_score, mean_squared_error
from chemprop.nn import metrics as M
S=settings(max_examples=300, deadline=None, suppress_health_check=list(HealthCheck))

@st.composite
def cls_data(draw, C=None):
    b=draw(st.integers(2,30)); t=draw(st.integers(1,3)); c=C or draw(st.integers(2,4))
    logits=draw(arrays(np.float32,(b,t,c),elements=st.floats(-5,5,width=32)))
    y=draw(arrays(np.int64,(b,t),elements=st.integers(0,c-1)))
    mask=draw(arrays(np.bool_,(b,t)))
    w=draw(arrays(np.float32,(b,),elements=st.sampled_from([0.5,1.0,2.0])))
    return logits,y,mask,w

@S
@given(cls_data())
def test_multiclass_mcc_vs_sklearn(d):
    logits,y,mask,w=d
    p=torch.tensor(logits).softmax(-1)
    m=M.MulticlassMCCMetric(task_weights=torch.ones(y.shape[1]))
    m.update(p, torch.tensor(y).float(), torch.tensor(mask), torch.tensor(w))
    got=m.compute().item()
    ref=[]
    for j in range(y.shape[1]):
        mk=mask[:,j]
        if mk.sum()==0: ref.append(0.0); continue
        ref.append(matthews_corrcoef(y[mk,j], p[mk,j].argmax(-1).numpy(), sample_weight=w[mk]))
    assert abs(got-np.mean(ref))<1e-4, (got, ref)

@S
@given(cls_data(C=2))
def test_binary_mcc_vs_sklearn(d):
    logits,y,mask,w=d
    p=torch.tensor(logits[...,1]).sigmoid()
    m=M.BinaryMCCMetric(task_weights=torch.ones(y.shape[1]))
    m.update(p, torch.tensor(y).float(), torch.tensor(mask), torch.tensor(w).view(-1,1))
    got=m.compute().item()
    ref=np.mean([matthews_corrcoef(y[mask[:,j],j], (p[mask[:,j],j]>0.5).numpy(), sample_weight=w[mask[:,j]]) if mask[:,j].any() else 0 for j in range(y.shape[1])])
    assert abs(got-ref)<1e-3, (got, ref)

@S
@given(cls_data(C=2))
def test_auroc_masked_vs_sklearn(d):
    logits,y,mask,w=d
    assume(y.shape[1]==1)
    mk=mask[:,0]; assume(len(set(y[mk,0]))==2)
    p=torch.tensor(logits[...,1]).sigmoid()
    m=M.BinaryAUROC(); m.update(p, torch.tensor(y).float(), torch.tensor(mask))
    assert abs(m.compute().item()-roc_auc_score(y[mk,0],p[mk,0].numpy()))<1e-4

@st.composite
def reg_data(draw):
    b=draw(st.integers(2,30)); t=draw(st.integers(1,3))
    y=draw(arrays(np.float32,(b,t),elements=st.floats(-1e3,1e3,width=32)))
    p=draw(arrays(np.float32,(b,t),elements=st.floats(-1e3,1e3,width=32)))
    mask=draw(arrays(np.bool_,(b,t))); assume(mask.any())
    lt=draw(arrays(np.bool_,(b,t))); gt=draw(arrays(np.bool_,(b,t)))&~lt
    return p,y,mask,lt,gt

@S
@given(reg_data())
def test_bounded_mse_semantics(d):
    p,y,mask,lt,gt=d
    m=M.BoundedMSE(); m.update(*map(torch.tensor,(p,y,mask)), None, torch.tensor(lt), torch.tensor(gt))
    # "<y": predictions below y are not penalised; ">y": preds above not penalised
    e=p-y; e=np.where(lt&(p<y),0,e); e=np.where(gt&(p>y),0,e)
    ref=(e[mask]**2).sum()/mask.sum()
    assert np.isclose(m.compute().item(), ref, rtol=1e-4, atol=1e-3)

@S
@given(reg_data())
def test_r2_per_task(d):
    p,y,mask,_,_=d
    mask[:]=True
    assume(y.shape[1]>1 and (y.std(0)>1e-2).all())
    m=M.R2Score(); m.update(torch.tensor(p),torch.tensor(y),torch.tensor(mask))
    from sklearn.metrics import r2_score
    assert np.isclose(m.compute().item(), r2_score(y,p), rtol=1e-3, atol=1e-3)

@S
@given(reg_data(), st.sampled_from([M.MSE,M.MAE,M.RMSE,M.BoundedMSE]))
def test_batch_additivity(d, cls):
    # metric over two batches == metric over concatenation (torchmetrics state contract)
    p,y,mask,lt,gt=d
    k=len(p)//2; assume(k>0)
    T=lambda a: torch.tensor(a)
    m1=cls(); m1.update(T(p),T(y),T(mask),None,T(lt),T(gt))
    m2=cls(); m2.update(T(p[:k]),T(y[:k]),T(mask[:k]),None,T(lt[:k]),T(gt[:k])); m2.update(T(p[k:]),T(y[k:]),T(mask[k:]),None,T(lt[k:]),T(gt[k:]))
    a,b=m1.compute().item(),m2.compute().item()
    assert np.isclose(a,b,rtol=1e-4,atol=1e-4) or (np.isnan(a) and np.isnan(b))

@S
@given(st.integers(1,20), st.integers(1,4), st.floats(0.01,0.99))
def test_quantile_point_loss_nonneg(b,t,alpha):
    p=torch.randn(b,t); y=torch.randn(b,t)
    m=M.PointQuantileLoss(alpha=alpha); m.update(p,y); assert m.compute()>=0

@S
@given(st.integers(1,20), st.integers(2,6))
def test_sid_wasserstein_masked_finite(b,t):
    p=torch.rand(b,t)+0.01; y=torch.rand(b,t)+0.01; y=y/y.sum(1,keepdim=True)
    mask=torch.rand(b,t)>0.3; mask[:,0]=True
    y2=y.masked_fill(~mask,0.0)  # model zero-fills NaN targets
    for cls in [M.SID, M.Wasserstein]:
        m=cls(); m.update(p,y2,mask); v=m.compute()
        assert torch.isfinite(v), (cls.__name__, v)
