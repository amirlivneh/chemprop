import numpy as np, torch
from hypothesis import given, settings, strategies as st, HealthCheck, assume
from chemprop.nn.agg import MeanAggregation, SumAggregation, NormAggregation, AttentiveAggregation
from chemprop.nn.ffn import ConstrainerFFN
S=settings(max_examples=300, deadline=None, suppress_health_check=list(HealthCheck))
sizes=st.lists(st.integers(1,6),min_size=1,max_size=8)
@S
@given(sizes, st.integers(1,5), st.floats(0.1,100))
def test_aggs_vs_reference(ns, d, scale):
    H=torch.randn(sum(ns),d,dtype=torch.float64)*scale
    batch=torch.repeat_interleave(torch.arange(len(ns)),torch.tensor(ns))
    parts=torch.split(H,ns)
    ref_sum=torch.stack([p.sum(0) for p in parts]); ref_mean=torch.stack([p.mean(0) for p in parts])
    assert torch.allclose(SumAggregation()(H,batch),ref_sum)
    assert torch.allclose(MeanAggregation()(H,batch),ref_mean)
    assert torch.allclose(NormAggregation(norm=7.)(H,batch),ref_sum/7)
    att=AttentiveAggregation(output_size=d).double()
    out=att(H,batch)
    ref=torch.stack([(torch.softmax(att.W(p),0)*p).sum(0) for p in parts])
    assert torch.isfinite(out).all(), "attentive aggregation produced non-finite output"
    assert torch.allclose(out,ref,atol=1e-6)

@S
@given(sizes, st.integers(1,3), st.floats(0.1,300))
def test_constrainer_sums(ns, t, scale):
    fp=torch.randn(sum(ns),8)*scale
    batch=torch.repeat_interleave(torch.arange(len(ns)),torch.tensor(ns))
    c=ConstrainerFFN(n_constraints=t, fp_dim=8)
    preds=torch.randn(sum(ns),t); cons=torch.randn(len(ns),t)
    out=c(fp,preds,batch,cons)
    sums=torch.zeros(len(ns),t).index_add_(0,batch,out)
    assert torch.isfinite(out).all(), "constrainer produced non-finite output"
    assert torch.allclose(sums,cons,atol=1e-3)
