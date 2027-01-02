"""
Blackmagic Design Colourspaces
==============================

Define the *Blackmagic Design* *RGB* colourspaces:

-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_WIDE_GAMUT`.
-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_FILM_GENERATION_1`.
-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_1`.
-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_3`.
-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_3`.
-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_1`.
-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_POCKET_4K_FILM_GENERATION_4`.
-   :attr:`colour.models.RGB_COLOURSPACE_BLACKMAGIC_POCKET_6K_FILM_GENERATION_4`.

References
----------
-   :cite:`BlackmagicDesign2021` : Blackmagic Design. (2021). Blackmagic
    Generation 5 Color Science. https://drive.google.com/file/d/\
1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view
-   :cite:`Vegdahl2022` : Vegdahl, N. (2022). Blackmagic Design's Color Spaces.
    https://psychopath.io/post/2022_04_23_blackmagic_design_color_spaces
-   :cite:`Zenth2020` : Zenth, T. (2020). DaVinci Resolve CIE Chromaticity
    scope showing BMD 4K Film Gen 3. ACESCentral.
    https://community.acescentral.com/t/aces-idt-dctl-generator/2566/41
-   :cite:`ResolveScopeBMD46KFilm` : DaVinci Resolve CIE Chromaticity scope
    showing BMD 4.6K Film (D65). Blackmagic Design Forum.
    https://i.imgur.com/lZFoYWt.jpg
-   :cite:`Toru2024` : Toru. (2024). DaVinci Resolve の Scripting (Python API)
    を使ってクリップの Input Color Space を設定する.
    https://trev16.hatenablog.com/entry/2024/12/07/153700
"""

from __future__ import annotations

import typing
from functools import partial

import numpy as np

from colour.colorimetry import CCS_ILLUMINANTS

if typing.TYPE_CHECKING:
    from colour.hints import NDArrayFloat

from colour.models.rgb import (
    RGB_Colourspace,
    oetf_BlackmagicFilm,
    oetf_BlackmagicFilmGeneration5,
    oetf_inverse_BlackmagicFilm,
    oetf_inverse_BlackmagicFilmGeneration5,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "PRIMARIES_BLACKMAGIC_WIDE_GAMUT",
    "WHITEPOINT_NAME_BLACKMAGIC_WIDE_GAMUT",
    "CCS_WHITEPOINT_BLACKMAGIC_WIDE_GAMUT",
    "MATRIX_BLACKMAGIC_WIDE_GAMUT_TO_XYZ",
    "MATRIX_XYZ_TO_BLACKMAGIC_WIDE_GAMUT",
    "RGB_COLOURSPACE_BLACKMAGIC_WIDE_GAMUT",
    "RGB_COLOURSPACE_BLACKMAGIC_FILM_GENERATION_1",
    "RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_1",
    "RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_3",
    "RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_3",
    "RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_1",
    "RGB_COLOURSPACE_BLACKMAGIC_POCKET_4K_FILM_GENERATION_4",
    "RGB_COLOURSPACE_BLACKMAGIC_POCKET_6K_FILM_GENERATION_4",
]

PRIMARIES_BLACKMAGIC_WIDE_GAMUT: NDArrayFloat = np.array(
    [
        [0.7177215, 0.3171181],
        [0.2280410, 0.8615690],
        [0.1005841, -0.0820452],
    ]
)
"""*Blackmagic Wide Gamut* colourspace primaries."""

WHITEPOINT_NAME_BLACKMAGIC_WIDE_GAMUT: str = "Blackmagic Wide Gamut"
"""
*Blackmagic Wide Gamut* colourspace whitepoint name.

Notes
-----
-   *Blackmagic Wide Gamut* colourspace whitepoint is an uncommonly rounded
    *D65* variant at 7 decimals: [0.3127170, 0.3290312]
"""

CCS_WHITEPOINT_BLACKMAGIC_WIDE_GAMUT: NDArrayFloat = CCS_ILLUMINANTS[
    "CIE 1931 2 Degree Standard Observer"
][WHITEPOINT_NAME_BLACKMAGIC_WIDE_GAMUT]
"""*Blackmagic Wide Gamut* colourspace whitepoint chromaticity coordinates."""

MATRIX_BLACKMAGIC_WIDE_GAMUT_TO_XYZ: NDArrayFloat = np.array(
    [
        [0.606530, 0.220408, 0.123479],
        [0.267989, 0.832731, -0.100720],
        [-0.029442, -0.086611, 1.204861],
    ]
)
"""*Blackmagic Wide Gamut* colourspace to *CIE XYZ* tristimulus values matrix."""

MATRIX_XYZ_TO_BLACKMAGIC_WIDE_GAMUT: NDArrayFloat = np.array(
    [
        [1.866382, -0.518397, -0.234610],
        [-0.600342, 1.378149, 0.176732],
        [0.002452, 0.086400, 0.836943],
    ]
)
"""*CIE XYZ* tristimulus values to *Blackmagic Wide Gamut* colourspace matrix."""

RGB_COLOURSPACE_BLACKMAGIC_WIDE_GAMUT: RGB_Colourspace = RGB_Colourspace(
    "Blackmagic Wide Gamut",
    PRIMARIES_BLACKMAGIC_WIDE_GAMUT,
    CCS_WHITEPOINT_BLACKMAGIC_WIDE_GAMUT,
    WHITEPOINT_NAME_BLACKMAGIC_WIDE_GAMUT,
    MATRIX_BLACKMAGIC_WIDE_GAMUT_TO_XYZ,
    MATRIX_XYZ_TO_BLACKMAGIC_WIDE_GAMUT,
    oetf_BlackmagicFilmGeneration5,
    oetf_inverse_BlackmagicFilmGeneration5,
    use_derived_matrix_RGB_to_XYZ=True,
    use_derived_matrix_XYZ_to_RGB=True,
)
RGB_COLOURSPACE_BLACKMAGIC_WIDE_GAMUT.__doc__ = """
*Blackmagic Wide Gamut* colourspace.

References
----------
:cite:`BlackmagicDesign2021`
"""


RGB_COLOURSPACE_BLACKMAGIC_FILM_GENERATION_1: RGB_Colourspace = RGB_Colourspace(
    "Blackmagic Film Generation 1",
    [[0.917258, 0.250238], [0.283328, 1.707231], [0.085572, -0.07078]],
    [0.313538, 0.330465],
    "Blackmagic Film Generation 1",
    cctf_encoding=partial(oetf_BlackmagicFilm, method="Blackmagic Film Generation 1"),
    cctf_decoding=partial(
        oetf_inverse_BlackmagicFilm, method="Blackmagic Film Generation 1"
    ),
    use_derived_matrix_RGB_to_XYZ=True,
    use_derived_matrix_XYZ_to_RGB=True,
)
RGB_COLOURSPACE_BLACKMAGIC_FILM_GENERATION_1.__doc__ = """
*Blackmagic Film Generation 1* colourspace.

References
----------
:cite:`Vegdahl2022`
"""


RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_1: RGB_Colourspace = RGB_Colourspace(
    "Blackmagic 4K Film Generation 1",
    [[0.742225, 0.285898], [0.414011, 1.303536], [0.034208, -0.083318]],
    [0.313544, 0.330476],
    "Blackmagic 4K Film Generation 1",
    cctf_encoding=partial(oetf_BlackmagicFilm, method="Blackmagic 4K Film"),
    cctf_decoding=partial(oetf_inverse_BlackmagicFilm, method="Blackmagic 4K Film"),
    use_derived_matrix_RGB_to_XYZ=True,
    use_derived_matrix_XYZ_to_RGB=True,
)
RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_1.__doc__ = """
*Blackmagic 4K Film Generation 1* colourspace.

References
----------
:cite:`Vegdahl2022`
"""


RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_3: RGB_Colourspace = RGB_Colourspace(
    "Blackmagic 4K Film Generation 3",
    [[1.062492, 0.394762], [0.368934, 0.777492], [0.095603, 0.033224]],
    [0.313544, 0.330476],
    "Blackmagic 4K Film Generation 3",
    cctf_encoding=partial(oetf_BlackmagicFilm, method="Blackmagic 4K Film"),
    cctf_decoding=partial(oetf_inverse_BlackmagicFilm, method="Blackmagic 4K Film"),
    use_derived_matrix_RGB_to_XYZ=True,
    use_derived_matrix_XYZ_to_RGB=True,
)
RGB_COLOURSPACE_BLACKMAGIC_4K_FILM_GENERATION_3.__doc__ = """
*Blackmagic 4K Film Generation 3* colourspace.

References
----------
:cite:`Vegdahl2022`, :cite:`Zenth2020`
"""


RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_1: RGB_Colourspace = RGB_Colourspace(
    "Blackmagic 4.6K Film Generation 1",
    [[0.9175, 0.2983], [0.2982, 1.2835], [0.0756, -0.0860]],
    CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"],
    "D65",
    cctf_encoding=partial(
        oetf_BlackmagicFilm, method="Blackmagic 4.6K Film Generation 1"
    ),
    cctf_decoding=partial(
        oetf_inverse_BlackmagicFilm, method="Blackmagic 4.6K Film Generation 1"
    ),
    use_derived_matrix_RGB_to_XYZ=True,
    use_derived_matrix_XYZ_to_RGB=True,
)
RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_1.__doc__ = """
*Blackmagic 4.6K Film Generation 1* colourspace.

Notes
-----
The primaries describe the reference gamut shown in the *DaVinci Resolve* CIE
Chromaticity scope to four decimal places. Vegdahl's attempt to reproduce the
*DaVinci Resolve* conversion using a single matrix was inconclusive.

References
----------
:cite:`ResolveScopeBMD46KFilm`, :cite:`Vegdahl2022`
"""


RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_3: RGB_Colourspace = RGB_Colourspace(
    "Blackmagic 4.6K Film Generation 3",
    [[0.860829, 0.368869], [0.328213, 0.615591], [0.078252, -0.023256]],
    CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"],
    "D65",
    cctf_encoding=partial(
        oetf_BlackmagicFilm, method="Blackmagic 4.6K Film Generation 3"
    ),
    cctf_decoding=partial(
        oetf_inverse_BlackmagicFilm, method="Blackmagic 4.6K Film Generation 3"
    ),
    use_derived_matrix_RGB_to_XYZ=True,
    use_derived_matrix_XYZ_to_RGB=True,
)
RGB_COLOURSPACE_BLACKMAGIC_46K_FILM_GENERATION_3.__doc__ = """
*Blackmagic 4.6K Film Generation 3* colourspace.

References
----------
:cite:`Vegdahl2022`
"""


RGB_COLOURSPACE_BLACKMAGIC_POCKET_4K_FILM_GENERATION_4: RGB_Colourspace = (
    RGB_Colourspace(
        "Blackmagic Pocket 4K Film Generation 4",
        [[0.717722, 0.317118], [0.228041, 0.861569], [0.100584, -0.082045]],
        CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"],
        "D65",
        cctf_encoding=partial(
            oetf_BlackmagicFilm, method="Blackmagic Pocket 4K Film Generation 4"
        ),
        cctf_decoding=partial(
            oetf_inverse_BlackmagicFilm, method="Blackmagic Pocket 4K Film Generation 4"
        ),
        use_derived_matrix_RGB_to_XYZ=True,
        use_derived_matrix_XYZ_to_RGB=True,
    )
)
RGB_COLOURSPACE_BLACKMAGIC_POCKET_4K_FILM_GENERATION_4.__doc__ = """
*Blackmagic Pocket 4K Film Generation 4* colourspace.

References
----------
:cite:`Vegdahl2022`
"""


RGB_COLOURSPACE_BLACKMAGIC_POCKET_6K_FILM_GENERATION_4: RGB_Colourspace = (
    RGB_Colourspace(
        "Blackmagic Pocket 6K Film Generation 4",
        PRIMARIES_BLACKMAGIC_WIDE_GAMUT,
        CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"],
        "D65",
        cctf_encoding=partial(
            oetf_BlackmagicFilm, method="Blackmagic Pocket 6K Film Generation 4"
        ),
        cctf_decoding=partial(
            oetf_inverse_BlackmagicFilm, method="Blackmagic Pocket 6K Film Generation 4"
        ),
        use_derived_matrix_RGB_to_XYZ=True,
        use_derived_matrix_XYZ_to_RGB=True,
    )
)
RGB_COLOURSPACE_BLACKMAGIC_POCKET_6K_FILM_GENERATION_4.__doc__ = """
*Blackmagic Pocket 6K Film Generation 4* colourspace.

References
----------
:cite:`BlackmagicDesign2021`, :cite:`Toru2024`
"""
