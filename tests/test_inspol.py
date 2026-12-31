import datetime
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO

import numpy as np
from astropy.io import fits

import oifits


class TestInspol(unittest.TestCase):

    def setUp(self):
        self.data = oifits.oifits()
        self.data.target = np.array([oifits.OI_TARGET('star', 12., -7., revision=2)])
        array = oifits.OI_ARRAY('GEOCENTRIC', [6370000., 0., 0.], revision=2)
        array.station = np.array([
            oifits.OI_STATION('T1', 'S1', 1., [0., 0., 0.], 1., 'FWHM', revision=2),
            oifits.OI_STATION('T2', 'S2', 1., [0., 10., 0.], 1., 'FWHM', revision=2)])
        self.data.array['array'] = array
        self.wave = oifits.OI_WAVELENGTH([1.e-6, 2.e-6], revision=2)
        self.data.wavelength['X'] = self.wave
        self.data.vis2 = np.array([oifits.OI_VIS2(
            datetime.datetime(2023, 2, 25), 2., [1., 1.], [.1, .1], [False, False],
            10., 20., self.wave, self.data.target[0], array=array,
            station=array.station, revision=2)])

    def make_row(self, wavelength, jxy):
        start = datetime.datetime(2023, 2, 25)
        array = self.data.array['array']
        return oifits.OI_INSPOL(start, start + datetime.timedelta(hours=6), 'NORTH', 'test',
                                [1, 1], [1, 1], jxy, [3j, 4j], wavelength,
                                self.data.target[0], array, array.station[0])

    def test_cross_terms(self):
        row = self.make_row(self.wave, [1j, 2j])
        np.testing.assert_array_equal(row.jxy, [1j, 2j])
        np.testing.assert_array_equal(row.jyx, [3j, 4j])

    def test_invalid_width_without_flux(self):
        row = self.make_row(self.wave, [1j, 2j])
        row.jxx = np.array([1])
        self.data.inspol = np.array([row])
        output = StringIO()
        with redirect_stdout(output):
            self.assertFalse(self.data.isvalid())
        self.assertIn('inspol measurement 0x%x' % id(row), output.getvalue())
        with self.assertRaises(ValueError):
            self.data.save(BytesIO())

    def test_round_trip(self):
        other = oifits.OI_WAVELENGTH([1.e-6, 2.e-6], revision=2)
        self.data.wavelength['Y'] = other
        first = self.make_row(self.wave, [1j, 2j])
        second = self.make_row(other, [5j, 6j])
        second.station = second.array.station[1]
        third = self.make_row(self.wave, [7j, 8j])
        third.station = second.station
        self.data.inspol = np.array([first, second, third])
        buffer = BytesIO()
        self.data.save(buffer)
        buffer.seek(0)
        with fits.open(buffer) as hdus:
            table = hdus['OI_INSPOL']
            self.assertEqual(table.header['NPOL'], 2)
            np.testing.assert_array_equal(table.data['INSNAME'], ['X', 'Y', 'X'])
            np.testing.assert_array_equal(table.data['STA_INDEX'], [1, 2, 2])
            np.testing.assert_array_equal(table.data['JXY'], [[1j, 2j], [5j, 6j], [7j, 8j]])
            np.testing.assert_array_equal(table.data['JYX'], [[3j, 4j]] * 3)
            # OIFITS 2 table 11 provides the observation time in each row.
            del table.header['DATE-OBS']
            loaded = oifits.open(hdus, quiet=True)
        x, y, z = loaded.inspol
        self.assertIs(z.wavelength, x.wavelength)
        self.assertEqual(x.date, first.date)
        self.assertEqual(x.timestart, first.timestart)
        self.assertEqual(y.timeend, second.timeend)
        self.assertIs(y.wavelength, loaded.wavelength['Y'])
        self.assertIs(y.station, loaded.array['array'].station[1])
        np.testing.assert_array_equal(y.jxy, second.jxy)
        np.testing.assert_array_equal(y.jyx, second.jyx)
