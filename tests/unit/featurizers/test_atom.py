"""NOTE: these tests make a lot of assumptions about the internal mechanics of the AtomFeaturizer,
so they'll need to be reworked if something ever changes about that."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdchem import HybridizationType

from chemprop.featurizers import MultiHotAtomFeaturizer

SMI = "Cn1nc(CC(=O)Nc2ccc3oc4ccccc4c3c2)c2ccccc2c1=O"


@pytest.fixture(params=list(Chem.MolFromSmiles(SMI).GetAtoms())[:5])
def atom(request):
    return request.param


@pytest.fixture
def aromatic(atom):
    return atom.GetIsAromatic()


@pytest.fixture
def mass_bit(atom):
    return 0.01 * atom.GetMass()


@pytest.fixture
def atomic_num():
    return list(range(1, 37)) + [53]


@pytest.fixture
def degree():
    return list(range(6))


@pytest.fixture
def formal_charge():
    return [-1, -2, 1, 2, 0]


@pytest.fixture
def chiral_tag():
    return list(range(4))


@pytest.fixture
def num_Hs():
    return list(range(5))


@pytest.fixture
def hybridization():
    return [
        HybridizationType.S,
        HybridizationType.SP,
        HybridizationType.SP2,
        HybridizationType.SP2D,
        HybridizationType.SP3,
        HybridizationType.SP3D,
        HybridizationType.SP3D2,
        HybridizationType.OTHER,
    ]


@pytest.fixture
def featurizer(atomic_num, degree, formal_charge, chiral_tag, num_Hs, hybridization):
    return MultiHotAtomFeaturizer(
        atomic_num, degree, formal_charge, chiral_tag, num_Hs, hybridization
    )


@pytest.fixture
def expected_len(atomic_num, degree, formal_charge, chiral_tag, num_Hs, hybridization):
    return (
        +sum(
            len(xs) + 1
            for xs in (atomic_num, degree, formal_charge, chiral_tag, num_Hs, hybridization)
        )
        + 2
    )


@pytest.fixture
def x(featurizer, atom):
    return featurizer(atom)


def test_len(featurizer, expected_len):
    assert len(featurizer) == expected_len


def test_none(featurizer):
    np.testing.assert_array_equal(featurizer(None), np.zeros(len(featurizer)))


def test_atomic_num_bit(atom, x, atomic_num):
    n = atom.GetAtomicNum()

    if n == 53:  # special check for Iodine
        assert x[len(atomic_num) - 1] == 1
    else:
        if n in atomic_num:
            assert x[n - 1] == 1
        else:
            assert x[len(atomic_num)] == 1


def test_aromatic_bit(x, aromatic):
    i = -2
    if aromatic:
        assert x[i] == 1
    else:
        assert x[i] == 0


def test_mass_bit(x, mass_bit):
    assert x[-1] == pytest.approx(mass_bit)


@pytest.mark.parametrize(
    "a,x_v_orig",
    zip(
        list(Chem.MolFromSmiles("Fc1cccc(C2(c3nnc(Cc4cccc5ccccc45)o3)CCOCC2)c1").GetAtoms()),
        # fmt: off
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.18998],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0.12011],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0.12011],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0.12011],
        ]
        # fmt: on
    ),
)
def test_x_orig(a, x_v_orig):
    f = MultiHotAtomFeaturizer.v2()
    x_v_calc = f(a)

    np.testing.assert_array_almost_equal(x_v_calc, x_v_orig)


@pytest.mark.parametrize(
    "smi_a,smi_b",
    [
        ("CNCC[C@@H](Oc1ccccc1C)c2ccccc2", "c1ccc(O[C@H](CCNC)c2ccccc2)c(C)c1"),
        ("C[C@H](N)C(=O)O", "OC(=O)[C@H](C)N"),
        ("F[C@](Cl)(Br)I", "I[C@@](Cl)(Br)F"),
    ],
)
def test_chirality_independent_of_atom_order(smi_a, smi_b):
    from rdkit import Chem

    mol_a, mol_b = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    assert Chem.MolToSmiles(mol_a) == Chem.MolToSmiles(mol_b)

    featurizer = MultiHotAtomFeaturizer.v2(canonical_chirality=True)
    feats_a = sorted(tuple(featurizer(a)) for a in mol_a.GetAtoms())
    feats_b = sorted(tuple(featurizer(a)) for a in mol_b.GetAtoms())
    assert feats_a == feats_b


def test_enantiomers_still_differ():
    from rdkit import Chem

    featurizer = MultiHotAtomFeaturizer.v2(canonical_chirality=True)
    r, s = Chem.MolFromSmiles("C[C@H](N)C(=O)O"), Chem.MolFromSmiles("C[C@@H](N)C(=O)O")
    assert sorted(tuple(featurizer(a)) for a in r.GetAtoms()) != sorted(
        tuple(featurizer(a)) for a in s.GetAtoms()
    )


def test_canonical_chirality_off_by_default():
    from rdkit import Chem

    mol = Chem.MolFromSmiles("CNCC[C@@H](Oc1ccccc1C)c2ccccc2")
    default, legacy = MultiHotAtomFeaturizer.v2(), MultiHotAtomFeaturizer.v2(
        canonical_chirality=False
    )
    for a in mol.GetAtoms():
        np.testing.assert_array_equal(default(a), legacy(a))
