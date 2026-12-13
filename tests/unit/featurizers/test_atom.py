"""NOTE: these tests make a lot of assumptions about the internal mechanics of the AtomFeaturizer,
so they'll need to be reworked if something ever changes about that."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdchem import HybridizationType

from chemprop.featurizers import MultiHotAtomFeaturizer
from chemprop.featurizers.atom import RIGRAtomFeaturizer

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


def check_blocks(x, feats_and_choices):
    i = 0
    for feat, choices in feats_and_choices:
        expected = np.zeros(len(choices) + 1)
        expected[choices.index(feat) if feat in choices else len(choices)] = 1
        np.testing.assert_array_equal(x[i : i + len(expected)], expected)
        i += len(expected)


@pytest.mark.parametrize("smi", ["C", "CO", "F[C@](Cl)(Br)I", "F[C@@](Cl)(Br)I"])
@pytest.mark.parametrize(
    "choices", [[0, 1, 2, 3, 4], [1, 2, 3, 4], [0, 4], [4, 2, 0, 1], [4], [1, 2]]
)
def test_custom_choices(smi, choices):
    atomic_nums = [6, 8, 9, 17, 35, 53]
    sp3 = [HybridizationType.SP3]
    multi_hot = MultiHotAtomFeaturizer(atomic_nums, choices, [0], choices, choices, sp3)
    rigr = RIGRAtomFeaturizer(atomic_nums, choices, choices)
    for a in Chem.MolFromSmiles(smi).GetAtoms():
        n, d, h = a.GetAtomicNum(), a.GetTotalDegree(), a.GetTotalNumHs()
        check_blocks(
            multi_hot(a),
            [
                (n, atomic_nums),
                (d, choices),
                (a.GetFormalCharge(), [0]),
                (int(a.GetChiralTag()), choices),
                (h, choices),
                (a.GetHybridization(), sp3),
            ],
        )
        check_blocks(rigr(a), [(n, atomic_nums), (d, choices), (h, choices)])


def test_duplicate_choices():
    with pytest.raises(ValueError):
        MultiHotAtomFeaturizer([6], [0, 0, 1], [0], [0], [0], [HybridizationType.SP3])
    with pytest.raises(ValueError):
        RIGRAtomFeaturizer(num_Hs=[0, 0, 1])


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
