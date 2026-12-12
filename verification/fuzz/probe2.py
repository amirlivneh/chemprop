import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from chemprop.nn.transforms import ScaleTransform
X=np.random.randn(20,3)*5+2
sc=StandardScaler().fit(X)
t=ScaleTransform.from_standard_scaler(sc, pad=10)
s2=t.to_standard_scaler(anti_pad=10)
print("mean_ shape after anti_pad:", s2.mean_.shape, "expected", sc.mean_.shape)
try: print(np.allclose(s2.transform(X), sc.transform(X)))
except Exception as e: print("transform failed:", type(e).__name__, e)
t0=ScaleTransform.from_standard_scaler(sc); s0=t0.to_standard_scaler(); print("no pad mean_ shape", s0.mean_.shape, np.allclose(s0.transform(X), sc.transform(X)))
