"""Tests the io functions of prysm."""
import os
import tempfile

import numpy as np
import pytest

from prysm import io, sample_data

sample_files = sample_data.sample_files


def test_read_zygodat():
    p = sample_files('dat')
    result = io.read_zygo_dat(p)
    assert 'phase' in result
    assert 'intensity' in result
    assert 'lateral_resolution' in result['meta']


def test_write_zygodat_roundtrips_phase_and_lateral_resolution(tmp_path):
    p = sample_files('dat')
    dct = io.read_zygo_dat(p)
    path = tmp_path / 'roundtrip.dat'

    with open(path, 'wb') as fid:
        io.write_zygo_dat(fid, dct['phase'], dct['meta']['lateral_resolution'])

    reread = io.read_zygo_dat(path)
    assert reread['meta']['lateral_resolution'] == pytest.approx(
        dct['meta']['lateral_resolution'] * 1e-3
    )
    assert reread['phase'].shape == dct['phase'].shape
    np.testing.assert_allclose(reread['phase'], dct['phase'], atol=0.02,
                               equal_nan=True)


def test_write_zygodat_does_not_close_caller_owned_file():
    from io import BytesIO

    fid = BytesIO()
    io.write_zygo_dat(fid, np.zeros((2, 3)), dx=1)

    assert not fid.closed


def test_codev_gridint_roundtrip():
    # units are nm and grid int has severe problems with resolution
    arr = np.random.rand(32, 32)*100
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.close()
        io.write_codev_gridint(arr, tf.name)
        arr2, _ = io.read_codev_gridint(tf.name)
        os.unlink(tf.name)

    # super wide tol because rounding is egregious
    assert np.allclose(arr, arr2, atol=1)


def test_codev_gridint_read_from_fixture():
    """Read a hand-written minimal CV INT file string.

    Independent of write_codev_gridint so that a future writer regression
    can't mask a reader regression. Also covers the np.fromstring →
    np.array(split()) migration in io.py:read_codev_gridint.
    """
    # 2x2 grid; SSZ=1 int/wvl, WVL=1um -> int*1000 nm
    # NDA sentinel -32768 marks NaN pixels
    body = "100 200\n300 -32768\n"
    text = (
        "test fixture comment\n"
        "GRD 2 2 SUR WVL 1.0 SSZ 1 NDA -32768\n"
        + body
    )
    with tempfile.NamedTemporaryFile('w', delete=False, suffix='.int') as tf:
        tf.write(text)
        tf.close()
        arr, meta = io.read_codev_gridint(tf.name)
        os.unlink(tf.name)

    # reader does reshape((n, m)) then flipud, so the file's bottom row is
    # the returned top row
    assert arr.shape == (2, 2)
    assert np.isnan(arr[0, 1])
    np.testing.assert_allclose(arr[0, 0], 300 * 1000)
    np.testing.assert_allclose(arr[1, :], [100 * 1000, 200 * 1000])
    assert meta['wavelength'] == 1.0


def test_write_codev_zfr_int_writes_nonzero_coefficients(tmp_path):
    path = tmp_path / 'coefs.int'
    coefs = np.zeros(16)
    coefs[3] = 1.25
    coefs[7] = -2.5

    io.write_codev_zfr_int(coefs, path)

    text = path.read_text()
    assert '1.250000000' in text
    assert '-2.500000000' in text



SAG_FIXTURE = """\
! hand-written grid sag fixture; file units are cm
3 2 0.5 2.0 1 0.1 -0.2
! z dz/dx dz/dy d2z/dxdy [nodata]
1 4 7 0.1 0
2 5 8 0.2
3 6 9 0.3 0
4 10 13 0.4
999 -999 999 -999 1
6 12 15 0.6 0
"""

PHASE_FIXTURE = """\
! phase in radians, lengths in meters
2 2 2 4 3 0 0
1 3 5 7 0
2 4 6 8
9 11 13 15 0
10 12 14 16
"""


def test_read_zemax_gridsag_fixture(tmp_path):
    """Read a hand-written Grid Sag fixture with unit scaling, nodata, and row order."""
    path = tmp_path / 'sag.DAT'
    path.write_text(SAG_FIXTURE, encoding='ascii')
    r = io.read_zemax_gridsag(path)

    np.testing.assert_allclose(r['sag'], [[40, np.nan, 60], [10, 20, 30]], equal_nan=True)
    np.testing.assert_allclose(r['dzdx'], [[10, np.nan, 12], [4, 5, 6]], equal_nan=True)
    np.testing.assert_allclose(r['dzdy'], [[13, np.nan, 15], [7, 8, 9]], equal_nan=True)
    np.testing.assert_allclose(
        r['d2zdxdy'], [[0.04, np.nan, 0.06], [0.01, 0.02, 0.03]], equal_nan=True
    )
    np.testing.assert_allclose(r['x'], [-4, 1, 6])
    np.testing.assert_allclose(r['y'], [-12, 8])
    assert r['meta'] == pytest.approx(
        {'dx': 5, 'dy': 20, 'xdec': 1, 'ydec': -2, 'unitflag': 1}
    )


def test_read_zemax_gridphase_fixture(tmp_path):
    """Read a hand-written Grid Phase fixture; check radians and unit scaling."""
    path = tmp_path / 'phase.DAT'
    path.write_text(PHASE_FIXTURE, encoding='ascii')
    r = io.read_zemax_gridphase(path)

    np.testing.assert_allclose(r['phase'], [[9, 10], [1, 2]])
    np.testing.assert_allclose(r['dzdx'], [[0.011, 0.012], [0.003, 0.004]])
    np.testing.assert_allclose(r['dzdy'], [[0.013, 0.014], [0.005, 0.006]])
    np.testing.assert_allclose(r['d2zdxdy'], [[15e-6, 16e-6], [7e-6, 8e-6]])
    np.testing.assert_allclose(r['x'], [-1000, 1000])
    np.testing.assert_allclose(r['y'], [-2000, 2000])
    assert r['meta'] == pytest.approx(
        {'dx': 2000, 'dy': 4000, 'xdec': 0, 'ydec': 0, 'unitflag': 3}
    )


def test_zemax_gridsag_roundtrip(tmp_path):
    """Grid Sag roundtrip preserves values, derivatives, coordinates, and NaNs."""
    x = 0.1 + 0.5 * (np.arange(7) - 3)
    y = -0.2 + 0.25 * (np.arange(5) - 2)
    X, Y = np.meshgrid(x, y)
    sag = X**2 + 2*Y + np.sin(X*Y)
    dzdx = 2*X + Y*np.cos(X*Y)
    dzdy = 2 + X*np.cos(X*Y)
    d2 = np.cos(X*Y) - X*Y*np.sin(X*Y)
    for arr in (sag, dzdx, dzdy, d2):
        arr[1, 2] = np.nan

    path = tmp_path / 'sag.DAT'
    io.write_zemax_gridsag(path, sag, dx=0.5, dy=0.25, unitflag=1, xdec=0.1, ydec=-0.2,
                           dzdx=dzdx, dzdy=dzdy, d2zdxdy=d2, comment='prysm roundtrip')
    r = io.read_zemax_gridsag(path)

    for key, expected in (('sag', sag), ('dzdx', dzdx), ('dzdy', dzdy), ('d2zdxdy', d2)):
        np.testing.assert_allclose(r[key], expected, rtol=1e-12, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(r['x'], x)
    np.testing.assert_allclose(r['y'], y)
    assert r['meta'] == pytest.approx(
        {'dx': 0.5, 'dy': 0.25, 'xdec': 0.1, 'ydec': -0.2, 'unitflag': 1}
    )

    lines = path.read_text().splitlines()
    assert lines[0] == '! prysm roundtrip'
    header = lines[1].split()
    assert header[:2] == ['7', '5'] and header[4] == '1'
    np.testing.assert_allclose([float(header[2]), float(header[3])], [0.05, 0.025])
    data = [line.split() for line in lines[2:]]
    assert len(data) == 35
    assert float(data[0][0]) == pytest.approx(sag[-1, 0] / 10)
    assert float(data[-1][0]) == pytest.approx(sag[0, -1] / 10)
    invalid = [row for row in data if row[4] == '1']
    assert len(invalid) == 1 and all(float(v) == 0 for v in invalid[0][:4])
    assert 'nan' not in path.read_text().lower()


def test_zemax_gridphase_roundtrip_filelike():
    """Grid Phase roundtrip through in-memory streams with inch units."""
    from io import StringIO

    x = 0.254 + 2.54 * (np.arange(5) - 2)
    y = -0.508 + 5.08 * (np.arange(5) - 2)
    X, Y = np.meshgrid(x, y)
    phase = 3*X + 4*Y + X*Y
    dzdx = 3 + Y
    dzdy = 4 + X
    d2 = np.ones_like(phase)
    for arr in (phase, dzdx, dzdy, d2):
        arr[2, 2] = np.nan

    stream = StringIO()
    io.write_zemax_gridphase(stream, phase, dx=2.54, dy=5.08, unitflag=2, xdec=0.254,
                             ydec=-0.508, dzdx=dzdx, dzdy=dzdy, d2zdxdy=d2, comment='phase')
    assert not stream.closed
    text = stream.getvalue()
    r = io.read_zemax_gridphase(StringIO(text))

    for key, expected in (('phase', phase), ('dzdx', dzdx), ('dzdy', dzdy), ('d2zdxdy', d2)):
        np.testing.assert_allclose(r[key], expected, rtol=1e-12, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(r['x'], x)
    np.testing.assert_allclose(r['y'], y)
    assert r['meta'] == pytest.approx(
        {'dx': 2.54, 'dy': 5.08, 'xdec': 0.254, 'ydec': -0.508, 'unitflag': 2}
    )

    lines = text.splitlines()
    assert lines[0] == '! phase'
    header = lines[1].split()
    assert header[:2] == ['5', '5'] and header[4] == '2'
    np.testing.assert_allclose([float(header[2]), float(header[3])], [0.1, 0.2])
    data = [line.split() for line in lines[2:]]
    assert float(data[0][0]) == pytest.approx(phase[-1, 0])
    assert float(data[-1][0]) == pytest.approx(phase[0, -1])
    assert sum(row[4] == '1' for row in data) == 1


@pytest.mark.parametrize('text, match', [
    ('', 'no header'),
    ('2 2 0.1\n', '7 values'),
    ('2 2 x 0.1 0 0 0\n' + '1 2 3 4\n' * 4, 'non-numeric'),
    ('2 2 0.1 0.1 4 0 0\n' + '1 2 3 4\n' * 4, 'unitflag'),
    ('2 2 0.1 0.1 0 0 nan\n' + '1 2 3 4\n' * 4, 'non-finite'),
    ('2 2 0.1 0.1 0 0 0\n' + '1 2 3 4\n' * 3, 'declares'),
    ('2 2 0.1 0.1 0 0 0\n' + '1 2 3 4\n' * 5, 'declares'),
    ('2 2 0.1 0.1 0 0 0\n1 2 3\n' + '1 2 3 4\n' * 3, '4 or 5'),
    ('2 2 0.1 0.1 0 0 0\n' + '1 2 x 4\n' * 4, 'non-numeric'),
    ('2 2 0 0.1 0 0 0\n' + '1 2 3 4\n' * 4, 'spacings'),
])
def test_read_zemax_grid_rejects_malformed(tmp_path, text, match):
    """Malformed and truncated headers and data raise ValueError."""
    path = tmp_path / 'bad.DAT'
    path.write_text(text, encoding='ascii')
    with pytest.raises(ValueError, match=match):
        io.read_zemax_gridsag(path)


def test_zemax_grid_writer_rejects_bad_inputs(tmp_path):
    """Invalid writer inputs raise ValueError and do not create files."""
    good = np.zeros((5, 5))
    path = tmp_path / 'bad.DAT'
    with pytest.raises(ValueError, match='2D'):
        io.write_zemax_gridsag(path, np.zeros(5), 1.0)
    with pytest.raises(ValueError, match='5 points'):
        io.write_zemax_gridsag(path, np.zeros((4, 5)), 1.0)
    with pytest.raises(ValueError, match='same shape'):
        io.write_zemax_gridsag(path, good, 1.0, dzdx=np.zeros((5, 4)))
    with pytest.raises(ValueError, match='positive'):
        io.write_zemax_gridsag(path, good, 0.0)
    with pytest.raises(ValueError, match='unitflag'):
        io.write_zemax_gridphase(path, good, 1.0, unitflag=4)
    with pytest.raises(ValueError, match='finite'):
        io.write_zemax_gridphase(path, good, 1.0, xdec=np.inf)
    assert not path.exists()

    io.write_zemax_gridsag(path, good, 0.2)
    assert io.read_zemax_gridsag(path)['meta']['dy'] == pytest.approx(0.2)
