"""Modifiers related to atmospheric corrections or adjustments."""

import logging

import dask.array as da
import numpy as np
import xarray as xr

from satpy.modifiers import ModifierBase
from satpy.modifiers._crefl import ReflectanceCorrector  # noqa
from satpy.modifiers.angles import compute_relative_azimuth, get_angles, get_satellite_zenith_angle

logger = logging.getLogger(__name__)


class PSPRayleighReflectance(ModifierBase):
    """Pyspectral-based rayleigh corrector for visible channels.

    It is possible to use ``reduce_lim_low``, ``reduce_lim_high`` and ``reduce_strength``
    together to reduce rayleigh correction at high solar zenith angle and make the image
    transition from rayleigh-corrected to partially/none rayleigh-corrected at day/night edge,
    therefore producing a more natural look, which could be especially helpful for geostationary
    satellites. This reduction starts at solar zenith angle of ``reduce_lim_low``, and ends in
    ``reduce_lim_high``. It's linearly scaled between these two angles. The ``reduce_strength``
    controls the amount of the reduction. When the solar zenith angle reaches ``reduce_lim_high``,
    the rayleigh correction will remain ``(1 - reduce_strength)`` of its initial reduce_strength
    at ``reduce_lim_high``.

    To use this function in a YAML configuration file:

    .. code-block:: yaml

      rayleigh_corrected_reduced:
        modifier: !!python/name:satpy.modifiers.PSPRayleighReflectance
        atmosphere: us-standard
        aerosol_type: rayleigh_only
        reduce_lim_low: 70
        reduce_lim_high: 95
        reduce_strength: 0.6
        prerequisites:
          - name: B03
            modifiers: [effective_solar_pathlength_corrected]
        optional_prerequisites:
          - satellite_azimuth_angle
          - satellite_zenith_angle
          - solar_azimuth_angle
          - solar_zenith_angle

    In the case above, rayleigh correction is reduced gradually starting at solar zenith angle 70°.
    When reaching 95°, the correction will only remain 40% its initial strength at 95°.

    """

    def __call__(self, projectables, optional_datasets=None, **info):
        """Get the corrected reflectance when removing Rayleigh scattering.

        Uses pyspectral.
        """
        from pyspectral.rayleigh import Rayleigh
        projectables = projectables + (optional_datasets or [])
        if len(projectables) != 6:
            vis, red = self.match_data_arrays(projectables)
            # Adjust the angle data precision to match the data
            # This does not affect the accuracy visibly
            sata, satz, suna, sunz = [d.astype(vis.dtype) for d in get_angles(vis)]
        else:
            vis, red, sata, satz, suna, sunz = self.match_data_arrays(projectables)
            # First make sure the two azimuth angles are in the range 0-360:
            sata = sata % 360.
            suna = suna % 360.

        # get the dask array underneath
        sata = sata.data
        satz = satz.data
        suna = suna.data
        sunz = sunz.data

        ssadiff = compute_relative_azimuth(sata, suna)
        del sata, suna

        sunz_eff = self._get_effective_sunz(vis, sunz)

        atmosphere = self.attrs.get("atmosphere", "us-standard")
        aerosol_type = self.attrs.get("aerosol_type", "marine_clean_aerosol")
        reduce_lim_low = abs(self.attrs.get("reduce_lim_low", 70))
        reduce_lim_high = abs(self.attrs.get("reduce_lim_high", 105))
        reduce_strength = np.clip(self.attrs.get("reduce_strength", 0), 0, 1).astype(vis.dtype)

        logger.info("Removing Rayleigh scattering with atmosphere '%s' and "
                    "aerosol type '%s' for '%s'",
                    atmosphere, aerosol_type, vis.attrs["name"])
        corrector = Rayleigh(vis.attrs["platform_name"], vis.attrs["sensor"],
                             atmosphere=atmosphere,
                             aerosol_type=aerosol_type)

        try:
            refl_cor_band = corrector.get_reflectance(sunz_eff, satz, ssadiff,
                                                      vis.attrs["name"],
                                                      red.data)
        except (KeyError, IOError):
            logger.warning("Could not get the reflectance correction using band name: %s", vis.attrs["name"])
            logger.warning("Will try use the wavelength, however, this may be ambiguous!")
            refl_cor_band = corrector.get_reflectance(sunz_eff, satz, ssadiff,
                                                      vis.attrs["wavelength"][1],
                                                      red.data)

        if reduce_strength > 0:
            if reduce_lim_low > reduce_lim_high:
                reduce_lim_low = reduce_lim_high
            refl_cor_band = corrector.reduce_rayleigh_highzenith(sunz, refl_cor_band,
                                                                 reduce_lim_low, reduce_lim_high, reduce_strength)

        proj = vis - refl_cor_band
        proj.attrs = vis.attrs
        self.apply_modifier_info(vis, proj)
        return proj

    def _get_effective_sunz(self, vis, sunz):
        """Get an effective solar zenith angle for Rayleigh correction.

        When the input reflectance has been normalized using the Li and
        Shibata atmospheric path-length parameterization
        (``effective_solar_pathlength_corrected`` modifier), transform the
        solar zenith angle to an effective angle that provides an equivalent
        atmospheric path-length factor.

        This ensures that the Rayleigh correction calculated by PySpectral
        uses a solar path length consistent with the normalization applied
        to the input reflectance. The transformation is obtained by
        inverting the Li and Shibata parameterization:

            sunz_eff = acos(1 / correction_factor(sunz))

        Note:
            The effective angle is also used by PySpectral to determine the
            scattering geometry. Consequently, this transformation modifies
            both the solar path length and the scattering geometry used in
            the Rayleigh lookup table.

        Args:
            vis: Input reflectance dataset, used to check whether Li and
                Shibata normalization has been applied.
            sunz: Actual solar zenith angle in degrees.

        Returns:
            Effective solar zenith angle in degrees if Li and Shibata
            normalization has been applied, otherwise the original solar
            zenith angle.
        """
        if "effective_solar_pathlength_corrected" in vis.attrs.get("modifiers", ()):
            logger.debug("Transforming solar zenith angle to effective angle for Rayleigh correction "
                         "following Li and Shibata normalization used to compute the input reflectance.")
            cos_sunz = np.cos(np.deg2rad(sunz))
            corr = 24.35 / (2. * cos_sunz + np.sqrt(498.5225 * cos_sunz**2 + 1))
            sunz_eff = np.rad2deg(np.arccos(1. / corr))
            return sunz_eff

        return sunz


def _call_mapped_correction(satz, band_data, corrector, band_name):
    # need to convert to masked array
    orig_dtype = band_data.dtype
    band_data = np.ma.masked_where(np.isnan(band_data), band_data)
    res = corrector.get_correction(satz, band_name, band_data)
    return res.filled(np.nan).astype(orig_dtype, copy=False)


class PSPAtmosphericalCorrection(ModifierBase):
    """Correct for atmospheric effects."""

    def __call__(self, projectables, optional_datasets=None, **info):
        """Get the atmospherical correction.

        Uses pyspectral.
        """
        from pyspectral.atm_correction_ir import AtmosphericalCorrection

        band = projectables[0]

        if optional_datasets:
            satz = optional_datasets[0]
        else:
            satz = get_satellite_zenith_angle(band)
        satz = satz.data  # get dask array underneath

        logger.info("Correction for limb cooling")
        corrector = AtmosphericalCorrection(band.attrs["platform_name"],
                                            band.attrs["sensor"])

        atm_corr = da.map_blocks(_call_mapped_correction, satz, band.data,
                                 corrector=corrector,
                                 band_name=band.attrs["name"],
                                 meta=np.array((), dtype=band.dtype))
        proj = xr.DataArray(atm_corr, attrs=band.attrs,
                            dims=band.dims, coords=band.coords)
        self.apply_modifier_info(band, proj)

        return proj


class CO2Corrector(ModifierBase):
    """CO2 correction of the brightness temperature of the MSG 3.9um channel.

    .. math::

      T4_CO2corr = (BT(IR3.9)^4 + Rcorr)^0.25
      Rcorr = BT(IR10.8)^4 - (BT(IR10.8)-dt_CO2)^4
      dt_CO2 = (BT(IR10.8)-BT(IR13.4))/4.0

    Derived from D. Rosenfeld, "CO2 Correction of Brightness Temperature of Channel IR3.9"
    References:
        - https://resources.eumetrain.org/IntGuide/PowerPoints/Channels/conversion.ppt
    """

    def __call__(self, projectables, optional_datasets=None, **info):
        """Apply correction."""
        ir_039, ir_108, ir_134 = projectables
        logger.info("Applying CO2 correction")
        dt_co2 = (ir_108 - ir_134) / 4.0
        rcorr = ir_108 ** 4 - (ir_108 - dt_co2) ** 4
        t4_co2corr = (ir_039 ** 4 + rcorr).clip(0.0) ** 0.25

        t4_co2corr.attrs = ir_039.attrs.copy()

        self.apply_modifier_info(ir_039, t4_co2corr)

        return t4_co2corr
