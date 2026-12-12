---------------------------- MODULE DataLoaderDropLast ----------------------------
(* Model of chemprop.data.dataloader.build_dataloader(drop_last=None) feeding a torch DataLoader.
   build_dataloader promises (docstring): "drop_last ... Whether to drop the last batch if it is of
   size 1 (needed if using batchnorm during training). If None, this will be set automatically."
   The automatic rule is   drop_last := (len(dataset) % batch_size == 1)
   but the DataLoader iterates over the *sampler*, whose length with class_balance=True is
   2 * min(#positives, #negatives) (ClassBalanceSampler.__len__). *)
EXTENDS Naturals
CONSTANTS MaxN, MaxB, FIXED

VARIABLES n, pos, bs, cb, served, lastBatch

Min(a, b) == IF a < b THEN a ELSE b
SamplerLen == IF cb THEN 2 * Min(pos, n - pos) ELSE n
DropLast == IF FIXED THEN (SamplerLen % bs) = 1 ELSE (n % bs) = 1  \* FALSE: rule in build_dataloader; TRUE: proposed fix
NumBatches == IF DropLast THEN SamplerLen \div bs
              ELSE (SamplerLen + bs - 1) \div bs  \* torch DataLoader batching

Init == /\ n \in 2..MaxN /\ pos \in 0..n /\ bs \in 2..MaxB /\ cb \in BOOLEAN
        /\ served = 0 /\ lastBatch = 0

Next == /\ served < NumBatches
        /\ lastBatch' = Min(bs, SamplerLen - served * bs)
        /\ served' = served + 1
        /\ UNCHANGED <<n, pos, bs, cb>>

Spec == Init /\ [][Next]_<<n, pos, bs, cb, served, lastBatch>>

NoSingletonBatch == lastBatch # 1
=============================================================================
