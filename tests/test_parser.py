"""Tests for hfilter.parser.read_hr."""
import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

from hfilter.parser import HrData, read_hr

TOY = Path(__file__).parent / "data" / "toy_hr.dat" #the test file path

def expected_h(r3, m, n):
    """Value encoded in toy_hr.dat for 1-based orbital indices (m, n)."""
    re = r3 + 0.1 * m + 0.01 * n
    return re - 0.1j * re
    

@pytest.fixture
def toy():
    return read_hr(TOY)

# ---------- success path: toy file ----------
def test_toy_scalars(toy):
    assert isinstance(toy, HrData)
    assert toy.header == "toy hr file for tests"
    assert toy.num_wann == 2
    assert toy.nrpts == 2
    np.testing.assert_array_equal(toy.ndegen, [1, 2])
    np.testing.assert_array_equal(toy.irvec, [[0, 0, 0], [0, 0, 1]])
    
    
def test_toy_shapes_and_dtypes(toy):
    assert toy.ndegen.dtype.kind == "i"
    assert toy.irvec.dtype.kind == "i"
    assert toy.ham_r.shape == (2, 2, 2)
    assert toy.ham_r.dtype == np.complex128
    assert toy.ham_r.flags.c_contiguous
    
    
def test_toy_index_convention(toy):
    """ham_r[iR, m-1, n-1] must be <w_m,0|H|w_n,R>: catches a missing transpose."""
    for iR, r3 in enumerate([0, 1]):
        for m in (1, 2):
            for n in (1, 2):
                assert toy.ham_r[iR, m - 1, n - 1] == pytest.approx(expected_h(r3, m, n))
                
                
def test_hrdata_is_frozen(toy):
    with pytest.raises(dataclasses.FrozenInstanceError):
        toy.num_wann = 3

# ---------- error paths: corrupted copies of the toy file ----------
def write_modified(tmp_path, transform):
    """Write a copy of toy_hr.dat with its list of lines changed by `transform`."""
    lines = TOY.read_text().splitlines(keepends=True)
    path = tmp_path / "bad_hr.dat"
    path.write_text("".join(transform(lines)))
    return path


def test_truncated_matrix_raises(tmp_path):
    path = write_modified(tmp_path, lambda L: L[:-1])          # drop last matrix row
    with pytest.raises(ValueError, match="matrix rows"):
        read_hr(path)


def test_missing_ndegen_raises(tmp_path):
    path = write_modified(tmp_path, lambda L: L[:3])           # file ends after nrpts
    with pytest.raises(ValueError, match="ndegen"):
        read_hr(path)


def test_wrong_ndegen_count_raises(tmp_path): 
    path = write_modified(tmp_path, lambda L: L[:3] + ["    1    2    3\n"] + L[4:])
    with pytest.raises(ValueError, match="ndegen"):
        read_hr(path)


def test_swapped_rows_raise(tmp_path):
    def swap(L):
        L = list(L)
        L[4], L[5] = L[5], L[4]                                # (m=1,n=1) <-> (m=2,n=1)
        return L
    with pytest.raises(ValueError, match="ordering"):
        read_hr(write_modified(tmp_path, swap))


# ---------- real wannier90 output----------
REAL = os.environ.get("HFILTER_HR_FILE")
REAL = "/N/project/georgescu/zhanshim/scratch/FeSn/Wannier/Wannier_final/dp48_dn/FeSn_hr.dat"
needs_real = pytest.mark.skipif(REAL is None, reason="set HFILTER_HR_FILE=/path/to/seedname_hr.dat")


@pytest.fixture(scope="module")
def real():
    return read_hr(REAL)
    
    
@needs_real
def test_real_shapes(real):
    n = real.num_wann
    assert real.ndegen.shape == (real.nrpts,)
    assert real.irvec.shape == (real.nrpts, 3)
    assert real.ham_r.shape == (real.nrpts, n, n)
    
    
@needs_real
def test_real_ws_weights_give_integer_nk(real):
    """Sum_R 1/ndegen(R) equals the number of k-points of the wannier90 grid."""
    nk = np.sum(1.0 / real.ndegen)
    assert nk == pytest.approx(round(nk))
    
    
@needs_real
def test_real_hermiticity(real):
    """H(-R) = H(R)^dagger; also checks the m/n convention on real data."""
    index = {tuple(r): i for i, r in enumerate(real.irvec)}
    for i, r in enumerate(real.irvec):
        j = index[tuple(-r)]                                   # KeyError -> -R missing: also a failure
        np.testing.assert_allclose(real.ham_r[j], real.ham_r[i].conj().T, atol=1e-6)