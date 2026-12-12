from hypothesis import strategies as st
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
ATOMS=["C","C","C","N","O","S","F","Cl","Br","P","B","Si","Se","I","Na","[2H]"]
BT=[Chem.BondType.SINGLE,Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC]
@st.composite
def mols(draw, min_atoms=1, max_atoms=25):
    n=draw(st.integers(min_atoms,max_atoms))
    rw=Chem.RWMol()
    for i in range(n):
        sym=draw(st.sampled_from(["C","C","C","N","O","S","F","Cl","Br","P","B","Si","Se","I"]))
        a=Chem.Atom(sym); a.SetFormalCharge(draw(st.sampled_from([0,0,0,0,1,-1])))
        if draw(st.booleans()) and draw(st.booleans()): a.SetIsotope(draw(st.sampled_from([2,13,15])))
        rw.AddAtom(a)
    for i in range(1,n):
        if draw(st.integers(0,9))==0: continue  # disconnected fragment
        j=draw(st.integers(0,i-1)); rw.AddBond(i,j,draw(st.sampled_from(BT[:4])))
    for _ in range(draw(st.integers(0,3))):
        i=draw(st.integers(0,n-1)); j=draw(st.integers(0,n-1))
        if i!=j and rw.GetBondBetweenAtoms(i,j) is None: rw.AddBond(i,j,Chem.BondType.SINGLE)
    m=rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        from hypothesis import assume; assume(False)
    smi=Chem.MolToSmiles(m)
    m2=Chem.MolFromSmiles(smi)
    from hypothesis import assume; assume(m2 is not None)
    if draw(st.booleans()): m2=Chem.AddHs(m2)
    return m2
