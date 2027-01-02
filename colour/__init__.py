"""
Colour
======

`Colour <https://github.com/colour-science/colour>`__ is an open-source
`Python <https://www.python.org>`__ package providing a comprehensive number
of algorithms and datasets for colour science.

It is freely available under the
`BSD-3-Clause <https://opensource.org/licenses/BSD-3-Clause>`__ terms.

`Colour <https://github.com/colour-science/colour>`__ is an affiliated project
of `NumFOCUS <https://numfocus.org>`__, a 501(c)(3) nonprofit in the United
States.

Sub-packages
------------
-   adaptation: Chromatic adaptation models and transformations.
-   algebra: Algebra utilities.
-   appearance: Colour appearance models.
-   biochemistry: Biochemistry computations.
-   blindness: Colour vision deficiency models.
-   characterisation: Colour correction, camera and display characterisation.
-   colorimetry: Core objects for colour computations.
-   constants: *CIE* and *CODATA* constants.
-   continuous: Base objects for continuous data representation.
-   contrast: Objects for contrast sensitivity computation.
-   corresponding: Corresponding colour chromaticities computations.
-   difference: Colour difference computations.
-   examples: Examples for the sub-packages.
-   geometry: Geometry computations.
-   graph: Graph for automatic colour conversions.
-   hints: Type hints for annotations.
-   io: Input / output objects for reading and writing data.
-   models: Colour models.
-   notation: Colour notation systems.
-   phenomena: Computation of various optical phenomena.
-   plotting: Diagrams, figures, etc...
-   quality: Colour quality computation.
-   recovery: Reflectance recovery.
-   temperature: Colour temperature and correlated colour temperature
    computation.
-   utilities: Various utilities and data structures.
-   volume: Colourspace volumes computation and optimal colour stimuli.
"""

import json
import os
import sys

ROOT_COLOUR_SCIENCE: str = os.path.join(os.path.expanduser("~"), ".colour-science")
"""Root directory for *Colour* data."""

# Loading the "colour-science" JEnv file.
_JENV_FILE_PATH = os.path.join(
    ROOT_COLOUR_SCIENCE,
    "colour-science.jenv",
)

if os.path.exists(_JENV_FILE_PATH):
    with open(_JENV_FILE_PATH) as _JENV_FILE:
        for _KEY, _VALUE in json.loads(_JENV_FILE.read()).items():
            os.environ[_KEY] = str(_VALUE)

    del _JENV_FILE, _KEY, _VALUE

del _JENV_FILE_PATH

# ruff: noqa: E402

from colour import plotting  # noqa: F401

# isort: split

from .adaptation import (
    CHROMATIC_ADAPTATION_METHODS,
    CHROMATIC_ADAPTATION_TRANSFORMS,
    VIEWING_CONDITIONS_CMCCAT2000,
    chromatic_adaptation,
)
from .algebra import (
    TABLE_INTERPOLATION_METHODS,
    CubicSplineInterpolator,
    Extrapolator,
    KernelInterpolator,
    LinearInterpolator,
    NearestNeighbourInterpolator,
    NullInterpolator,
    PchipInterpolator,
    SpragueInterpolator,
    kernel_cardinal_spline,
    kernel_lanczos,
    kernel_linear,
    kernel_nearest_neighbour,
    kernel_sinc,
    lagrange_coefficients,
    table_interpolation,
)
from .appearance import (
    HKE_NAYATANI1997_METHODS,
    MEDIA_PARAMETERS_KIM2009,
    VIEWING_CONDITIONS_CAM16,
    VIEWING_CONDITIONS_CIECAM02,
    VIEWING_CONDITIONS_CIECAM16,
    VIEWING_CONDITIONS_HELLWIG2022,
    VIEWING_CONDITIONS_HUNT,
    VIEWING_CONDITIONS_KIM2009,
    VIEWING_CONDITIONS_LLAB,
    VIEWING_CONDITIONS_RLAB,
    VIEWING_CONDITIONS_ZCAM,
    CAM16_to_XYZ,
    CAM_Specification_ATD95,
    CAM_Specification_CAM16,
    CAM_Specification_CIECAM02,
    CAM_Specification_CIECAM16,
    CAM_Specification_Hellwig2022,
    CAM_Specification_Hunt,
    CAM_Specification_Kim2009,
    CAM_Specification_LLAB,
    CAM_Specification_Nayatani95,
    CAM_Specification_RLAB,
    CAM_Specification_sCAM,
    CAM_Specification_ZCAM,
    CIECAM02_to_XYZ,
    CIECAM16_to_XYZ,
    Hellwig2022_to_XYZ,
    HelmholtzKohlrausch_effect_luminous_Nayatani1997,
    HelmholtzKohlrausch_effect_object_Nayatani1997,
    Kim2009_to_XYZ,
    VIEWING_CONDITIONS_sCAM,
    XYZ_to_ATD95,
    XYZ_to_CAM16,
    XYZ_to_CIECAM02,
    XYZ_to_CIECAM16,
    XYZ_to_Hellwig2022,
    XYZ_to_Hunt,
    XYZ_to_Kim2009,
    XYZ_to_LLAB,
    XYZ_to_Nayatani95,
    XYZ_to_RLAB,
    XYZ_to_sCAM,
    XYZ_to_ZCAM,
    ZCAM_to_XYZ,
    sCAM_to_XYZ,
)
from .blindness import (
    CVD_MATRICES_MACHADO2010,
    matrix_anomalous_trichromacy_Machado2009,
    matrix_cvd_Machado2009,
    msds_cmfs_anomalous_trichromacy_Machado2009,
)
from .characterisation import (
    APPLY_MATRIX_COLOUR_CORRECTION_METHODS,
    CCS_COLOURCHECKERS,
    COLOUR_CORRECTION_METHODS,
    MATRIX_COLOUR_CORRECTION_METHODS,
    MSDS_CAMERA_SENSITIVITIES,
    MSDS_DISPLAY_PRIMARIES,
    POLYNOMIAL_EXPANSION_METHODS,
    SDS_COLOURCHECKERS,
    SDS_FILTERS,
    SDS_LENSES,
    apply_matrix_colour_correction,
    camera_RGB_to_ACES2065_1,
    colour_correction,
    matrix_colour_correction,
    matrix_idt,
    polynomial_expansion,
    sd_to_ACES2065_1,
    sd_to_aces_relative_exposure_values,
)
from .colorimetry import (
    BANDPASS_CORRECTION_METHODS,
    CCS_ILLUMINANTS,
    CCS_LIGHT_SOURCES,
    LIGHTNESS_METHODS,
    LUMINANCE_METHODS,
    MSDS_CMFS,
    MSDS_TO_XYZ_METHODS,
    SD_GAUSSIAN_METHODS,
    SD_MULTI_LEDS_METHODS,
    SD_SINGLE_LED_METHODS,
    SD_TO_XYZ_METHODS,
    SDS_ILLUMINANTS,
    SDS_LEFS,
    SDS_LIGHT_SOURCES,
    SPECTRAL_SHAPE_ASTME308,
    SPECTRAL_SHAPE_DEFAULT,
    TVS_ILLUMINANTS,
    TVS_ILLUMINANTS_HUNTERLAB,
    WHITENESS_METHODS,
    YELLOWNESS_METHODS,
    CIE_illuminant_D_series,
    MultiSpectralDistributions,
    SpectralDistribution,
    SpectralShape,
    bandpass_correction,
    colorimetric_purity,
    complementary_wavelength,
    dominant_wavelength,
    excitation_purity,
    lightness,
    luminance,
    luminous_efficacy,
    luminous_efficiency,
    luminous_flux,
    msds_blackbody,
    msds_CIE_illuminant_D_series,
    msds_constant,
    msds_ones,
    msds_rayleigh_jeans,
    msds_to_XYZ,
    msds_zeros,
    sd_blackbody,
    sd_CIE_illuminant_D_series,
    sd_CIE_standard_illuminant_A,
    sd_constant,
    sd_gaussian,
    sd_mesopic_luminous_efficiency_function,
    sd_multi_leds,
    sd_ones,
    sd_rayleigh_jeans,
    sd_single_led,
    sd_to_XYZ,
    sd_zeros,
    spectral_uniformity,
    wavelength_to_XYZ,
    whiteness,
    yellowness,
)
from .contrast import (
    CONTRAST_SENSITIVITY_METHODS,
    contrast_sensitivity_function,
)
from .corresponding import (
    BRENEMAN_EXPERIMENT_PRIMARIES_CHROMATICITIES,
    BRENEMAN_EXPERIMENTS,
    CORRESPONDING_CHROMATICITIES_PREDICTION_MODELS,
    CorrespondingChromaticitiesPrediction,
    CorrespondingColourDataset,
    corresponding_chromaticities_prediction,
)
from .difference import (
    DELTA_E_METHODS,
    INDEX_STRESS_METHODS,
    delta_E,
    index_stress,
)
from .geometry import (
    PRIMITIVE_METHODS,
    PRIMITIVE_VERTICES_METHODS,
    primitive,
    primitive_vertices,
)
from .graph import convert, describe_conversion_path
from .hints import Any
from .io import (
    LUT1D,
    LUT3D,
    READ_IMAGE_METHODS,
    WRITE_IMAGE_METHODS,
    Header_IESTM2714,
    LUT3x1D,
    LUTOperatorMatrix,
    LUTSequence,
    Specification_Fichet2021,
    SpectralDistribution_IESTM2714,
    SpectralDistribution_Sekonic,
    SpectralDistribution_UPRTek,
    read_image,
    read_LUT,
    read_sds_from_csv_file,
    read_sds_from_xrite_file,
    read_spectral_data_from_csv_file,
    read_spectral_image_Fichet2021,
    write_image,
    write_LUT,
    write_sds_to_csv_file,
    write_spectral_image_Fichet2021,
)
from .models import (
    CCTF_DECODINGS,
    CCTF_ENCODINGS,
    COLOUR_PRIMARIES_ITUTH273,
    COLOURSPACE_MODELS,
    COLOURSPACE_MODELS_POLAR_CONVERSIONS,
    DATA_MACADAM_1942_ELLIPSES,
    EETF_INVERSES,
    EETFS,
    EOTF_INVERSES,
    EOTFS,
    HDR_CIELAB_METHODS,
    HDR_IPT_METHODS,
    LOG_DECODINGS,
    LOG_ENCODINGS,
    MATRIX_COEFFICIENTS_ITUTH273,
    OETF_INVERSES,
    OETFS,
    OOTF_INVERSES,
    OOTFS,
    RGB_COLOURSPACES,
    SCALES_YCBCR,
    TRANSFER_CHARACTERISTICS_ITUTH273,
    WEIGHTS_YCBCR,
    CAM02LCD_to_JMh_CIECAM02,
    CAM02LCD_to_XYZ,
    CAM02SCD_to_JMh_CIECAM02,
    CAM02SCD_to_XYZ,
    CAM02UCS_to_JMh_CIECAM02,
    CAM02UCS_to_XYZ,
    CAM16LCD_to_JMh_CAM16,
    CAM16LCD_to_XYZ,
    CAM16SCD_to_JMh_CAM16,
    CAM16SCD_to_XYZ,
    CAM16UCS_to_JMh_CAM16,
    CAM16UCS_to_XYZ,
    CIE1960UCS_to_XYZ,
    CIE1976UCS_to_XYZ,
    CMY_to_CMYK,
    CMY_to_RGB,
    CMYK_to_CMY,
    CV_range,
    DIN99_to_Lab,
    DIN99_to_XYZ,
    HCL_to_RGB,
    HSL_to_RGB,
    HSV_to_RGB,
    Hunter_Lab_to_XYZ,
    Hunter_Rdab_to_XYZ,
    ICaCb_to_XYZ,
    ICtCp_to_RGB,
    ICtCp_to_XYZ,
    IgPgTg_to_XYZ,
    IHLS_to_RGB,
    IPT_Ragoo2021_to_XYZ,
    IPT_to_XYZ,
    JMh_CAM16_to_CAM16LCD,
    JMh_CAM16_to_CAM16SCD,
    JMh_CAM16_to_CAM16UCS,
    JMh_CIECAM02_to_CAM02LCD,
    JMh_CIECAM02_to_CAM02SCD,
    JMh_CIECAM02_to_CAM02UCS,
    Jzazbz_to_XYZ,
    Lab_to_DIN99,
    Lab_to_XYZ,
    Luv_to_uv,
    Luv_to_XYZ,
    Luv_uv_to_xy,
    Okhsl_to_Oklab,
    Okhsv_to_Oklab,
    Oklab_to_Okhsl,
    Oklab_to_Okhsv,
    Oklab_to_XYZ,
    OSA_UCS_to_XYZ,
    Prismatic_to_RGB,
    ProLab_to_XYZ,
    RGB_Colourspace,
    RGB_luminance,
    RGB_luminance_equation,
    RGB_to_CMY,
    RGB_to_HCL,
    RGB_to_HSL,
    RGB_to_HSV,
    RGB_to_ICtCp,
    RGB_to_IHLS,
    RGB_to_oRGB,
    RGB_to_Prismatic,
    RGB_to_RGB,
    RGB_to_XYZ,
    RGB_to_YCbCr,
    RGB_to_YcCbcCrc,
    RGB_to_YCgCo_R,
    RGB_to_YCoCg,
    UCS_to_uv,
    UCS_to_XYZ,
    UCS_uv_to_xy,
    UVW_to_XYZ,
    XYB_to_XYZ,
    XYZ_to_CAM02LCD,
    XYZ_to_CAM02SCD,
    XYZ_to_CAM02UCS,
    XYZ_to_CAM16LCD,
    XYZ_to_CAM16SCD,
    XYZ_to_CAM16UCS,
    XYZ_to_CIE1960UCS,
    XYZ_to_CIE1976UCS,
    XYZ_to_DIN99,
    XYZ_to_hdr_CIELab,
    XYZ_to_hdr_IPT,
    XYZ_to_Hunter_Lab,
    XYZ_to_Hunter_Rdab,
    XYZ_to_ICaCb,
    XYZ_to_ICtCp,
    XYZ_to_IgPgTg,
    XYZ_to_IPT,
    XYZ_to_IPT_Ragoo2021,
    XYZ_to_Jzazbz,
    XYZ_to_K_ab_HunterLab1966,
    XYZ_to_Lab,
    XYZ_to_Luv,
    XYZ_to_Oklab,
    XYZ_to_OSA_UCS,
    XYZ_to_ProLab,
    XYZ_to_RGB,
    XYZ_to_sRGB,
    XYZ_to_sUCS,
    XYZ_to_UCS,
    XYZ_to_UVW,
    XYZ_to_xy,
    XYZ_to_XYB,
    XYZ_to_xyY,
    XYZ_to_Yrg,
    YCbCr_to_RGB,
    YcCbcCrc_to_RGB,
    YCgCo_R_to_RGB,
    YCoCg_to_RGB,
    Yrg_to_XYZ,
    cctf_decoding,
    cctf_encoding,
    chromatically_adapted_primaries,
    eetf,
    eetf_inverse,
    eotf,
    eotf_inverse,
    full_to_legal,
    gamma_function,
    hdr_CIELab_to_XYZ,
    hdr_IPT_to_XYZ,
    legal_to_full,
    linear_function,
    log_decoding,
    log_encoding,
    matrix_RGB_to_RGB,
    matrix_YCbCr,
    normalised_primary_matrix,
    oetf,
    oetf_inverse,
    offset_YCbCr,
    ootf,
    ootf_inverse,
    oRGB_to_RGB,
    primaries_whitepoint,
    sRGB_to_XYZ,
    sUCS_to_XYZ,
    uv_to_Luv,
    uv_to_UCS,
    xy_to_Luv_uv,
    xy_to_UCS_uv,
    xy_to_xyY,
    xy_to_XYZ,
    xyY_to_xy,
    xyY_to_XYZ,
)
from .notation import (
    MUNSELL_COLOUR_TO_XYY_METHODS,
    MUNSELL_COLOURS,
    MUNSELL_SPECIFICATION_TO_XYY_METHODS,
    MUNSELL_VALUE_METHODS,
    XYY_TO_MUNSELL_COLOUR_METHODS,
    XYY_TO_MUNSELL_SPECIFICATION_METHODS,
    munsell_colour_to_xyY,
    munsell_specification_to_xyY,
    munsell_value,
    xyY_to_munsell_colour,
    xyY_to_munsell_specification,
)
from .phenomena import (
    rayleigh_scattering,
    scattering_cross_section,
    sd_rayleigh_scattering,
)
from .quality import (
    COLOUR_FIDELITY_INDEX_METHODS,
    COLOUR_QUALITY_SCALE_METHODS,
    COLOUR_RENDERING_INDEX_METHODS,
    ColourQuality_Specification_TLCI2012,
    ColourQuality_Specification_TLMF2013,
    colour_fidelity_index,
    colour_quality_scale,
    colour_rendering_index,
    spectral_similarity_index,
    television_lighting_consistency_index,
    television_luminaire_matching_factor,
)
from .recovery import XYZ_TO_MSDS_METHODS, XYZ_TO_SD_METHODS, XYZ_to_msds, XYZ_to_sd
from .temperature import (
    CCT_TO_UV_METHODS,
    CCT_TO_XY_METHODS,
    UV_TO_CCT_METHODS,
    XY_TO_CCT_METHODS,
    CCT_to_uv,
    CCT_to_xy,
    uv_to_CCT,
    xy_to_CCT,
)
from .utilities.array import (
    domain_range_scale,
    get_domain_range_scale,
    get_domain_range_scale_metadata,
    set_domain_range_scale,
)
from .volume import (
    OPTIMAL_COLOUR_STIMULI_ILLUMINANTS,
    RGB_colourspace_limits,
    RGB_colourspace_pointer_gamut_coverage_MonteCarlo,
    RGB_colourspace_visible_spectrum_coverage_MonteCarlo,
    RGB_colourspace_volume_coverage_MonteCarlo,
    RGB_colourspace_volume_MonteCarlo,
    is_within_macadam_limits,
    is_within_mesh_volume,
    is_within_pointer_gamut,
    is_within_visible_spectrum,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "CHROMATIC_ADAPTATION_METHODS",
    "CHROMATIC_ADAPTATION_TRANSFORMS",
    "VIEWING_CONDITIONS_CMCCAT2000",
    "chromatic_adaptation",
]
__all__ += [
    "TABLE_INTERPOLATION_METHODS",
    "CubicSplineInterpolator",
    "Extrapolator",
    "KernelInterpolator",
    "LinearInterpolator",
    "NearestNeighbourInterpolator",
    "NullInterpolator",
    "PchipInterpolator",
    "SpragueInterpolator",
    "kernel_cardinal_spline",
    "kernel_lanczos",
    "kernel_linear",
    "kernel_nearest_neighbour",
    "kernel_sinc",
    "lagrange_coefficients",
    "table_interpolation",
]
__all__ += [
    "HKE_NAYATANI1997_METHODS",
    "MEDIA_PARAMETERS_KIM2009",
    "VIEWING_CONDITIONS_CAM16",
    "VIEWING_CONDITIONS_CIECAM02",
    "VIEWING_CONDITIONS_CIECAM16",
    "VIEWING_CONDITIONS_HELLWIG2022",
    "VIEWING_CONDITIONS_HUNT",
    "VIEWING_CONDITIONS_KIM2009",
    "VIEWING_CONDITIONS_LLAB",
    "VIEWING_CONDITIONS_RLAB",
    "VIEWING_CONDITIONS_ZCAM",
    "CAM16_to_XYZ",
    "CAM_Specification_ATD95",
    "CAM_Specification_CAM16",
    "CAM_Specification_CIECAM02",
    "CAM_Specification_CIECAM16",
    "CAM_Specification_Hellwig2022",
    "CAM_Specification_Hunt",
    "CAM_Specification_Kim2009",
    "CAM_Specification_LLAB",
    "CAM_Specification_Nayatani95",
    "CAM_Specification_RLAB",
    "CAM_Specification_sCAM",
    "CAM_Specification_ZCAM",
    "CIECAM02_to_XYZ",
    "CIECAM16_to_XYZ",
    "Hellwig2022_to_XYZ",
    "HelmholtzKohlrausch_effect_luminous_Nayatani1997",
    "HelmholtzKohlrausch_effect_object_Nayatani1997",
    "Kim2009_to_XYZ",
    "VIEWING_CONDITIONS_sCAM",
    "XYZ_to_ATD95",
    "XYZ_to_CAM16",
    "XYZ_to_CIECAM02",
    "XYZ_to_CIECAM16",
    "XYZ_to_Hellwig2022",
    "XYZ_to_Hunt",
    "XYZ_to_Kim2009",
    "XYZ_to_LLAB",
    "XYZ_to_Nayatani95",
    "XYZ_to_RLAB",
    "XYZ_to_sCAM",
    "XYZ_to_ZCAM",
    "ZCAM_to_XYZ",
    "sCAM_to_XYZ",
]
__all__ += [
    "CVD_MATRICES_MACHADO2010",
    "matrix_anomalous_trichromacy_Machado2009",
    "matrix_cvd_Machado2009",
    "msds_cmfs_anomalous_trichromacy_Machado2009",
]
__all__ += [
    "APPLY_MATRIX_COLOUR_CORRECTION_METHODS",
    "CCS_COLOURCHECKERS",
    "COLOUR_CORRECTION_METHODS",
    "MATRIX_COLOUR_CORRECTION_METHODS",
    "MSDS_CAMERA_SENSITIVITIES",
    "MSDS_DISPLAY_PRIMARIES",
    "POLYNOMIAL_EXPANSION_METHODS",
    "SDS_COLOURCHECKERS",
    "SDS_FILTERS",
    "SDS_LENSES",
    "apply_matrix_colour_correction",
    "camera_RGB_to_ACES2065_1",
    "colour_correction",
    "matrix_colour_correction",
    "matrix_idt",
    "polynomial_expansion",
    "sd_to_ACES2065_1",
    "sd_to_aces_relative_exposure_values",
]
__all__ += [
    "BANDPASS_CORRECTION_METHODS",
    "CCS_ILLUMINANTS",
    "CCS_LIGHT_SOURCES",
    "LIGHTNESS_METHODS",
    "LUMINANCE_METHODS",
    "MSDS_CMFS",
    "MSDS_TO_XYZ_METHODS",
    "SD_GAUSSIAN_METHODS",
    "SD_MULTI_LEDS_METHODS",
    "SD_SINGLE_LED_METHODS",
    "SD_TO_XYZ_METHODS",
    "SDS_ILLUMINANTS",
    "SDS_LEFS",
    "SDS_LIGHT_SOURCES",
    "SPECTRAL_SHAPE_ASTME308",
    "SPECTRAL_SHAPE_DEFAULT",
    "TVS_ILLUMINANTS",
    "TVS_ILLUMINANTS_HUNTERLAB",
    "WHITENESS_METHODS",
    "YELLOWNESS_METHODS",
    "CIE_illuminant_D_series",
    "MultiSpectralDistributions",
    "SpectralDistribution",
    "SpectralShape",
    "bandpass_correction",
    "colorimetric_purity",
    "complementary_wavelength",
    "dominant_wavelength",
    "excitation_purity",
    "lightness",
    "luminance",
    "luminous_efficacy",
    "luminous_efficiency",
    "luminous_flux",
    "msds_blackbody",
    "msds_CIE_illuminant_D_series",
    "msds_constant",
    "msds_ones",
    "msds_rayleigh_jeans",
    "msds_to_XYZ",
    "msds_zeros",
    "sd_blackbody",
    "sd_CIE_illuminant_D_series",
    "sd_CIE_standard_illuminant_A",
    "sd_constant",
    "sd_gaussian",
    "sd_mesopic_luminous_efficiency_function",
    "sd_multi_leds",
    "sd_ones",
    "sd_rayleigh_jeans",
    "sd_single_led",
    "sd_to_XYZ",
    "sd_zeros",
    "spectral_uniformity",
    "wavelength_to_XYZ",
    "whiteness",
    "yellowness",
]
__all__ += [
    "CONTRAST_SENSITIVITY_METHODS",
    "contrast_sensitivity_function",
]
__all__ += [
    "BRENEMAN_EXPERIMENT_PRIMARIES_CHROMATICITIES",
    "BRENEMAN_EXPERIMENTS",
    "CORRESPONDING_CHROMATICITIES_PREDICTION_MODELS",
    "CorrespondingChromaticitiesPrediction",
    "CorrespondingColourDataset",
    "corresponding_chromaticities_prediction",
]
__all__ += [
    "DELTA_E_METHODS",
    "INDEX_STRESS_METHODS",
    "delta_E",
    "index_stress",
]
__all__ += [
    "PRIMITIVE_METHODS",
    "PRIMITIVE_VERTICES_METHODS",
    "primitive",
    "primitive_vertices",
]
__all__ += [
    "convert",
    "describe_conversion_path",
]
__all__ += [
    "Any",
]
__all__ += [
    "LUT1D",
    "LUT3D",
    "READ_IMAGE_METHODS",
    "WRITE_IMAGE_METHODS",
    "Header_IESTM2714",
    "LUT3x1D",
    "LUTOperatorMatrix",
    "LUTSequence",
    "Specification_Fichet2021",
    "SpectralDistribution_IESTM2714",
    "SpectralDistribution_Sekonic",
    "SpectralDistribution_UPRTek",
    "read_image",
    "read_LUT",
    "read_sds_from_csv_file",
    "read_sds_from_xrite_file",
    "read_spectral_data_from_csv_file",
    "read_spectral_image_Fichet2021",
    "write_image",
    "write_LUT",
    "write_sds_to_csv_file",
    "write_spectral_image_Fichet2021",
]
__all__ += [
    "CCTF_DECODINGS",
    "CCTF_ENCODINGS",
    "COLOUR_PRIMARIES_ITUTH273",
    "COLOURSPACE_MODELS",
    "COLOURSPACE_MODELS_POLAR_CONVERSIONS",
    "DATA_MACADAM_1942_ELLIPSES",
    "EETF_INVERSES",
    "EETFS",
    "EOTF_INVERSES",
    "EOTFS",
    "HDR_CIELAB_METHODS",
    "HDR_IPT_METHODS",
    "LOG_DECODINGS",
    "LOG_ENCODINGS",
    "MATRIX_COEFFICIENTS_ITUTH273",
    "OETF_INVERSES",
    "OETFS",
    "OOTF_INVERSES",
    "OOTFS",
    "RGB_COLOURSPACES",
    "SCALES_YCBCR",
    "TRANSFER_CHARACTERISTICS_ITUTH273",
    "WEIGHTS_YCBCR",
    "CAM02LCD_to_JMh_CIECAM02",
    "CAM02LCD_to_XYZ",
    "CAM02SCD_to_JMh_CIECAM02",
    "CAM02SCD_to_XYZ",
    "CAM02UCS_to_JMh_CIECAM02",
    "CAM02UCS_to_XYZ",
    "CAM16LCD_to_JMh_CAM16",
    "CAM16LCD_to_XYZ",
    "CAM16SCD_to_JMh_CAM16",
    "CAM16SCD_to_XYZ",
    "CAM16UCS_to_JMh_CAM16",
    "CAM16UCS_to_XYZ",
    "CIE1960UCS_to_XYZ",
    "CIE1976UCS_to_XYZ",
    "CMY_to_CMYK",
    "CMY_to_RGB",
    "CMYK_to_CMY",
    "CV_range",
    "DIN99_to_Lab",
    "DIN99_to_XYZ",
    "HCL_to_RGB",
    "HSL_to_RGB",
    "HSV_to_RGB",
    "Hunter_Lab_to_XYZ",
    "Hunter_Rdab_to_XYZ",
    "ICaCb_to_XYZ",
    "ICtCp_to_RGB",
    "ICtCp_to_XYZ",
    "IgPgTg_to_XYZ",
    "IHLS_to_RGB",
    "IPT_Ragoo2021_to_XYZ",
    "IPT_to_XYZ",
    "JMh_CAM16_to_CAM16LCD",
    "JMh_CAM16_to_CAM16SCD",
    "JMh_CAM16_to_CAM16UCS",
    "JMh_CIECAM02_to_CAM02LCD",
    "JMh_CIECAM02_to_CAM02SCD",
    "JMh_CIECAM02_to_CAM02UCS",
    "Jzazbz_to_XYZ",
    "Lab_to_DIN99",
    "Lab_to_XYZ",
    "Luv_to_uv",
    "Luv_to_XYZ",
    "Luv_uv_to_xy",
    "Okhsl_to_Oklab",
    "Okhsv_to_Oklab",
    "Oklab_to_Okhsl",
    "Oklab_to_Okhsv",
    "Oklab_to_XYZ",
    "OSA_UCS_to_XYZ",
    "Prismatic_to_RGB",
    "ProLab_to_XYZ",
    "RGB_Colourspace",
    "RGB_luminance",
    "RGB_luminance_equation",
    "RGB_to_CMY",
    "RGB_to_HCL",
    "RGB_to_HSL",
    "RGB_to_HSV",
    "RGB_to_ICtCp",
    "RGB_to_IHLS",
    "RGB_to_Prismatic",
    "RGB_to_RGB",
    "RGB_to_XYZ",
    "RGB_to_YCbCr",
    "RGB_to_YcCbcCrc",
    "RGB_to_YCgCo_R",
    "RGB_to_YCoCg",
    "RGB_to_oRGB",
    "UCS_to_uv",
    "UCS_to_XYZ",
    "UCS_uv_to_xy",
    "UVW_to_XYZ",
    "XYB_to_XYZ",
    "XYZ_to_CAM02LCD",
    "XYZ_to_CAM02SCD",
    "XYZ_to_CAM02UCS",
    "XYZ_to_CAM16LCD",
    "XYZ_to_CAM16SCD",
    "XYZ_to_CAM16UCS",
    "XYZ_to_CIE1960UCS",
    "XYZ_to_CIE1976UCS",
    "XYZ_to_DIN99",
    "XYZ_to_hdr_CIELab",
    "XYZ_to_hdr_IPT",
    "XYZ_to_Hunter_Lab",
    "XYZ_to_Hunter_Rdab",
    "XYZ_to_ICaCb",
    "XYZ_to_ICtCp",
    "XYZ_to_IgPgTg",
    "XYZ_to_IPT",
    "XYZ_to_IPT_Ragoo2021",
    "XYZ_to_Jzazbz",
    "XYZ_to_K_ab_HunterLab1966",
    "XYZ_to_Lab",
    "XYZ_to_Luv",
    "XYZ_to_Oklab",
    "XYZ_to_OSA_UCS",
    "XYZ_to_ProLab",
    "XYZ_to_RGB",
    "XYZ_to_sRGB",
    "XYZ_to_sUCS",
    "XYZ_to_UCS",
    "XYZ_to_UVW",
    "XYZ_to_xy",
    "XYZ_to_XYB",
    "XYZ_to_xyY",
    "XYZ_to_Yrg",
    "YCbCr_to_RGB",
    "YcCbcCrc_to_RGB",
    "YCgCo_R_to_RGB",
    "YCoCg_to_RGB",
    "Yrg_to_XYZ",
    "cctf_decoding",
    "cctf_encoding",
    "chromatically_adapted_primaries",
    "eetf",
    "eetf_inverse",
    "eotf",
    "eotf_inverse",
    "full_to_legal",
    "gamma_function",
    "hdr_CIELab_to_XYZ",
    "hdr_IPT_to_XYZ",
    "legal_to_full",
    "linear_function",
    "log_decoding",
    "log_encoding",
    "matrix_RGB_to_RGB",
    "matrix_YCbCr",
    "normalised_primary_matrix",
    "oRGB_to_RGB",
    "oetf",
    "oetf_inverse",
    "offset_YCbCr",
    "ootf",
    "ootf_inverse",
    "primaries_whitepoint",
    "sRGB_to_XYZ",
    "sUCS_to_XYZ",
    "uv_to_Luv",
    "uv_to_UCS",
    "xy_to_Luv_uv",
    "xy_to_UCS_uv",
    "xy_to_xyY",
    "xy_to_XYZ",
    "xyY_to_xy",
    "xyY_to_XYZ",
]
__all__ += [
    "MUNSELL_COLOUR_TO_XYY_METHODS",
    "MUNSELL_COLOURS",
    "MUNSELL_SPECIFICATION_TO_XYY_METHODS",
    "MUNSELL_VALUE_METHODS",
    "XYY_TO_MUNSELL_COLOUR_METHODS",
    "XYY_TO_MUNSELL_SPECIFICATION_METHODS",
    "munsell_colour_to_xyY",
    "munsell_specification_to_xyY",
    "munsell_value",
    "xyY_to_munsell_colour",
    "xyY_to_munsell_specification",
]
__all__ += [
    "rayleigh_scattering",
    "scattering_cross_section",
    "sd_rayleigh_scattering",
]
__all__ += [
    "COLOUR_FIDELITY_INDEX_METHODS",
    "COLOUR_QUALITY_SCALE_METHODS",
    "COLOUR_RENDERING_INDEX_METHODS",
    "ColourQuality_Specification_TLCI2012",
    "ColourQuality_Specification_TLMF2013",
    "colour_fidelity_index",
    "colour_quality_scale",
    "colour_rendering_index",
    "spectral_similarity_index",
    "television_lighting_consistency_index",
    "television_luminaire_matching_factor",
]
__all__ += [
    "XYZ_TO_MSDS_METHODS",
    "XYZ_TO_SD_METHODS",
    "XYZ_to_msds",
    "XYZ_to_sd",
]
__all__ += [
    "CCT_TO_UV_METHODS",
    "CCT_TO_XY_METHODS",
    "UV_TO_CCT_METHODS",
    "XY_TO_CCT_METHODS",
    "CCT_to_uv",
    "CCT_to_xy",
    "uv_to_CCT",
    "xy_to_CCT",
]
__all__ += [
    "domain_range_scale",
    "get_domain_range_scale",
    "get_domain_range_scale_metadata",
    "set_domain_range_scale",
]
__all__ += [
    "OPTIMAL_COLOUR_STIMULI_ILLUMINANTS",
    "RGB_colourspace_limits",
    "RGB_colourspace_pointer_gamut_coverage_MonteCarlo",
    "RGB_colourspace_visible_spectrum_coverage_MonteCarlo",
    "RGB_colourspace_volume_coverage_MonteCarlo",
    "RGB_colourspace_volume_MonteCarlo",
    "is_within_macadam_limits",
    "is_within_mesh_volume",
    "is_within_pointer_gamut",
    "is_within_visible_spectrum",
]

# Programmatically defining the colourspace models polar conversions.
for _Jab, _JCh in COLOURSPACE_MODELS_POLAR_CONVERSIONS:
    for name in (f"{_Jab}_to_{_JCh}", f"{_JCh}_to_{_Jab}"):
        _module = sys.modules["colour"]
        _sub_module = sys.modules["colour.models"]
        setattr(_module, name, getattr(_sub_module, name))
        __all__.append(name)

del _JCh, _Jab, _module, _sub_module


__application_name__ = "Colour"

__major_version__ = "0"
__minor_version__ = "4"
__change_version__ = "7"
__version__ = f"{__major_version__}.{__minor_version__}.{__change_version__}"


# ----------------------------------------------------------------------------#
# ---                API Changes and Deprecation Management                ---#
# ----------------------------------------------------------------------------#
from .utilities.deprecation import ModuleAPI, build_API_changes
from .utilities.documentation import is_documentation_building


class colour(ModuleAPI):
    """Define a class acting like the *colour* module."""

    def __getattr__(self, attribute: str) -> Any:
        """Return the value from the attribute with given name."""

        return super().__getattr__(attribute)


colour.__application_name__ = __application_name__  # pyright: ignore

colour.__major_version__ = __major_version__  # pyright: ignore
colour.__minor_version__ = __minor_version__  # pyright: ignore
colour.__change_version__ = __change_version__  # pyright: ignore
colour.__version__ = __version__  # pyright: ignore

colour.__disable_lazy_load__ = True  # pyright: ignore
__disable_lazy_load__ = colour.__disable_lazy_load__  # pyright: ignore
"""
Ensures that the lazy loaded datasets are not transformed during import.
See :class:`colour.utilities.LazyCanonicalMapping` for more information.
"""


# v0.4.7
API_CHANGES = {
    "ObjectFutureAccessChange": [
        [
            "colour.IPT_hue_angle",
            "colour.models.IPT_hue_angle",
        ],
    ]
}
"""
Defines *colour* package API changes.

API_CHANGES : dict
"""

if not is_documentation_building():
    sys.modules["colour"] = colour(  # pyright: ignore
        sys.modules["colour"], build_API_changes(API_CHANGES)
    )

    del ModuleAPI, is_documentation_building, build_API_changes

# NOTE: We are solving the clash with https://github.com/vaab/colour by loading
# a known subset of the objects given by vaab/colour-0.1.5 into our namespace
# if the *COLOUR_SCIENCE__COLOUR__IMPORT_VAAB_COLOUR=True* environment variable
# is defined.
#
# See the following issues for more information:
# - https://github.com/colour-science/colour/issues/958
# - https://github.com/colour-science/colour/issues/1221
# - https://github.com/vaab/colour/issues/62
for _path in sys.path:  # pragma: no cover
    _module_path = os.path.join(_path, "colour.py")
    if os.path.exists(_module_path):
        import colour  # pyright: ignore
        from colour.utilities import as_bool

        if as_bool(
            os.environ.get("COLOUR_SCIENCE__COLOUR__IMPORT_VAAB_COLOUR", "False")
        ):
            colour.utilities.runtime_warning(  # pyright: ignore
                '"vaab/colour" was detected in "sys.path", please define a '
                '"COLOUR_SCIENCE__COLOUR__IMPORT_VAAB_COLOUR=True" environment '
                'variable to import its objects into "colour" namespace!'
            )
            break

        import importlib.machinery

        _module = importlib.machinery.SourceFileLoader(
            "__vaab_colour__", _module_path
        ).load_module()

        for name in [
            "COLOR_NAME_TO_RGB",
            "C_HEX",
            "C_HSL",
            "C_RGB",
            "Color",
            "HEX",
            "HSL",
            "HSL_equivalence",
            "LONG_HEX_COLOR",
            "RGB",
            "RGB_TO_COLOR_NAMES",
            "RGB_color_picker",
            "RGB_equivalence",
            "SHORT_HEX_COLOR",
            "color_scale",
            "hash_or_str",
            "hex2hsl",
            "hex2rgb",
            "hex2web",
            "hsl2hex",
            "hsl2rgb",
            "hsl2web",
            "make_color_factory",
            "rgb2hex",
            "rgb2hsl",
            "rgb2web",
            "web2hex",
            "web2hsl",
            "web2rgb",
        ]:
            if name in dir(_module):
                colour.utilities.runtime_warning(  # pyright: ignore
                    f'Importing "vaab/colour" "{name}" object into '
                    f'"Colour"\'s namespace!'
                )
                setattr(sys.modules["colour"], name, getattr(_module, name))

        del importlib, _module

        break

    del _module_path, _path

del os, sys
