import datetime
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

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
