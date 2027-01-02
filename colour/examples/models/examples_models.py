"""
Demonstrate colour models computations.

This module provides examples of various colour model transformations
and conversions between different colourspaces.
"""

import numpy as np

import colour
from colour.utilities import message_box

message_box("Colour Models Computations")

XYZ = np.array([0.20654008, 0.12197225, 0.05136952])
message_box(
    f'Converting to the "CIE xyY" colourspace from given "CIE XYZ" '
    f"tristimulus values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_xyY(XYZ))

print("\n")

message_box(
    "The default illuminant if X == Y == Z == 0 is "
    '"CIE Standard Illuminant D Series D65".'
)
print(colour.XYZ_to_xyY(np.array([0.00000000, 0.00000000, 0.00000000])))

print("\n")

print("\n")

xyY = np.array([0.26414772, 0.37770001, 0.10080000])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "CIE xyY" '
    f"colourspace values:\n\n\t{xyY}"
)
print(colour.xyY_to_XYZ(xyY))

print("\n")

message_box(
    f'Converting to "xy" chromaticity coordinates from given "CIE XYZ" '
    f"tristimulus values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_xy(XYZ))

print("\n")

xy = np.array([0.26414772, 0.37770001])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "xy" chromaticity '
    f"coordinates:\n\n\t{xy}"
)
print(colour.xy_to_XYZ(xy))

print("\n")

message_box(
    f'Converting to "RGB" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
D65 = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
print(colour.XYZ_to_RGB(XYZ, colour.RGB_COLOURSPACES["sRGB"], D65, "Bradford", True))

print("\n")

RGB = np.array([0.45620519, 0.03081071, 0.04091952])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "RGB" colourspace '
    f"values:\n\n\t{RGB}"
)
print(colour.RGB_to_XYZ(RGB, colour.RGB_COLOURSPACES["sRGB"], D65, "Bradford", True))

print("\n")

message_box(
    f'Converting to "sRGB" colourspace from given "CIE XYZ" tristimulus '
    f"values using convenient definition:\n\n\t{XYZ}"
)
print(colour.XYZ_to_sRGB(XYZ, D65))

print("\n")

message_box(
    f'Converting to "CIE 1960 UCS" colourspace from given "CIE XYZ" '
    f"tristimulus values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_UCS(XYZ))

print("\n")

UCS = np.array([0.07049533, 0.10080000, 0.09558313])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "CIE 1960 UCS" '
    f"colourspace values:\n\n\t{UCS}"
)
print(colour.UCS_to_XYZ(UCS))

print("\n")

message_box(
    f'Converting to "uv" chromaticity coordinates from given "CIE UCS" '
    f"colourspace values:\n\n\t{UCS}"
)
print(colour.UCS_to_uv(UCS))

print("\n")

uv = np.array([0.15085309, 0.32355314])
message_box(
    f'Converting to "xy" chromaticity coordinates from given "CIE UCS" '
    f'colourspace "uv" chromaticity coordinates:\n\n\t{uv}'
)
print(colour.UCS_uv_to_xy(uv))

print("\n")

xy = np.array([0.26414771, 0.37770001])
message_box(
    f'Converting to "CIE UCS" colourspace "uv" chromaticity coordinates from '
    f'given "xy" chromaticity coordinates:\n\n\t{xy}'
)
print(colour.xy_to_UCS_uv(xy))

print("\n")

message_box(
    f'Converting to "CIE 1964 U*V*W*" colourspace from given"CIE XYZ" '
    f"tristimulus values:\n\n\t{XYZ * 100}"
)
print(colour.XYZ_to_UVW(XYZ * 100))

print("\n")

UVW = np.array([-22.59840563, 5.45505477, 37.00411491])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given"CIE 1964 U*V*W*" '
    f"colourspace values:\n\n\t{UVW}"
)
print(colour.UVW_to_XYZ(UVW) / 100)

print("\n")

message_box(
    f'Converting to "CIE L*u*v*" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_Luv(XYZ))

print("\n")

Luv = np.array([37.9856291, -23.19781615, 8.39962073])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "CIE L*u*v*" '
    f"colourspace values:\n\n\t{Luv}"
)
print(colour.Luv_to_XYZ(Luv))

print("\n")

message_box(
    f'Converting to "u"v"" chromaticity coordinates from given "CIE L*u*v*" '
    f"colourspace values:\n\n\t{Luv}"
)
print(colour.Luv_to_uv(Luv))

print("\n")

uv = np.array([0.1508531, 0.48532971])
message_box(
    f'Converting to "xy" chromaticity coordinates from given "CIE L*u*v*" '
    f'colourspace "u"v"" chromaticity coordinates:\n\n\t{uv}'
)
print(colour.Luv_uv_to_xy(uv))

print("\n")

xy = np.array([0.26414771, 0.37770001])
message_box(
    f'Converting to "CIE L*u*v*" colourspace "u"v"" chromaticity coordinates '
    f'from given "xy" chromaticity coordinates:\n\n\t{xy}'
)
print(colour.xy_to_Luv_uv(xy))

print("\n")

message_box(
    f'Converting to "CIE L*C*Huv" colourspace from given "CIE L*u*v*" '
    f"colourspace values:\n\n\t{Luv}"
)
print(colour.Luv_to_LCHuv(Luv))  # pyright: ignore

print("\n")

LCHuv = np.array([37.9856291, 24.67169031, 160.09535205])
message_box(
    f'Converting to "CIE L*u*v*" colourspace from given "CIE L*C*Huv" '
    f"colourspace values:\n\n\t{LCHuv}"
)
print(colour.LCHuv_to_Luv(LCHuv))  # pyright: ignore

print("\n")

message_box(
    f'Converting to "CIE L*a*b*" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_Lab(XYZ))

print("\n")

Lab = np.array([37.9856291, -22.61920654, 4.19811236])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "CIE L*a*b*" '
    f"colourspace values:\n\n\t{Lab}"
)
print(colour.Lab_to_XYZ(Lab))

print("\n")

message_box(
    f'Converting to "CIE L*C*Hab" colourspace from given "CIE L*a*b*" '
    f"colourspace values:\n\n\t{Lab}"
)
print(colour.Lab_to_LCHab(Lab))  # pyright: ignore

print("\n")

LCHab = np.array([37.9856291, 23.00549178, 169.48557589])
message_box(
    f'Converting to "CIE L*a*b*" colourspace from given "CIE L*C*Hab" '
    f"colourspace values:\n\n\t{LCHab}"
)
print(colour.LCHab_to_Lab(LCHab))  # pyright: ignore

print("\n")

XYZ = np.array([0.20654008, 0.12197225, 0.05136952]) * 100
message_box(
    f'Converting to "Hunter L,a,b" colour scale from given "CIE XYZ" '
    f"tristimulus values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_Hunter_Lab(XYZ))

print("\n")

Lab = np.array([31.74901573, -14.44108591, 2.74396261])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "Hunter L,a,b" '
    f"colour scale values:\n\n\t{Lab}"
)
print(colour.Hunter_Lab_to_XYZ(Lab))

print("\n")

message_box(
    f'Converting to "Hunter Rd,a,b" colour scale from given "CIE XYZ" '
    f"tristimulus values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_Hunter_Rdab(XYZ))

print("\n")

R_d_ab = np.array([10.08000000, -17.8442708, 3.39060457])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given"Hunter Rd,a,b" '
    f"colour scale values:\n\n\t{R_d_ab}"
)
print(colour.Hunter_Rdab_to_XYZ(R_d_ab))

print("\n")

XYZ = np.array([0.20654008, 0.12197225, 0.05136952])
message_box(
    f'Converting to "ICaCb" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_ICaCb(XYZ))

ICaCb = np.array([0.06875297, 0.05753352, 0.02081548])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "ICaCb" '
    f"colourspace values:\n\n\t{ICaCb}"
)
print(colour.ICaCb_to_XYZ(ICaCb))

message_box(
    f'Converting to "IgPgTg" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_IgPgTg(XYZ))

print("\n")

IgPgTg = np.array([0.42421258, 0.18632491, 0.10689223])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "IgPgTg" '
    f"colourspace values:\n\n\t{IgPgTg}"
)
print(colour.IgPgTg_to_XYZ(IgPgTg))

print("\n")

message_box(
    f'Converting to "IPT" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_IPT(XYZ))

print("\n")

IPT = np.array([0.36571124, -0.11114798, 0.01594746])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "IPT" colourspace '
    f"values:\n\n\t{IPT}"
)
print(colour.IPT_to_XYZ(IPT))

print("\n")

message_box(
    f'Converting to "Ragoo and Farup (2021)" "Optimised IPT" '
    f'colourspace from given "CIE XYZ" tristimulus values:\n\n\t{XYZ}'
)
print(colour.XYZ_to_IPT_Ragoo2021(XYZ))

print("\n")

IPT = np.array([0.42248243, 4.05710276, 0.20410663])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given'
    f'"Ragoo and Farup (2021)" "Optimised IPT" colourspace '
    f"values:\n\n\t{IPT}"
)
print(colour.IPT_Ragoo2021_to_XYZ(IPT))

print("\n")

message_box(
    f'Converting to "hdr-CIELab" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_hdr_CIELab(XYZ))

print("\n")

Lab_hdr = np.array([48.26598942, -26.97517728, 4.99243377])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "hdr-CIELab" '
    f"colourspace values:\n\n\t{Lab_hdr}"
)
print(colour.hdr_CIELab_to_XYZ(Lab_hdr))

print("\n")

message_box(
    f'Converting to "hdr-IPT" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_hdr_IPT(XYZ))

print("\n")

IPT_hdr = np.array([46.4993815, -12.82251566, 1.85029518])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "hdr-IPT" '
    f"colourspace values:\n\n\t{IPT_hdr}"
)
print(colour.hdr_IPT_to_XYZ(IPT_hdr))

print("\n")

message_box(
    f'Converting to "Jzazbz" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_Jzazbz(XYZ))

print("\n")

Jzazbz = np.array([0.00357804, -0.00295507, 0.00038998])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from given "Jzazbz" '
    f"colourspace values:\n\n\t{Jzazbz}"
)
print(colour.Jzazbz_to_XYZ(Jzazbz))

print("\n")

message_box(
    f'Converting to "OSA UCS" colourspace from given "CIE XYZ" tristimulus '
    f'values under the "CIE 1964 10 Degree Standard Observer":\n\n'
    f"\t{XYZ * 100}"
)
print(colour.XYZ_to_OSA_UCS(XYZ * 100))

print("\n")

Ljg = np.array([-4.4900683, 0.70305936, 3.03463664])
message_box(
    f'Converting to "CIE XYZ" tristimulus values under the '
    f'"CIE 1964 10 Degree Standard Observer" from "OSA UCS" colourspace:\n\n'
    f"\t{Ljg}"
)
print(colour.OSA_UCS_to_XYZ(Ljg))

print("\n")

message_box(
    f'Converting to "Oklab" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_Oklab(XYZ))

print("\n")

Lab = np.array([0.51634019, 0.15469500, 0.06289579])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from "Oklab" colourspace:\n\n\t{Lab}'
)
print(colour.Oklab_to_XYZ(Lab))

print("\n")

message_box(
    f'Converting to "Okhsl" colourspace from given "Oklab" colourspace:\n\n\t{Lab}'
)
print(colour.Oklab_to_Okhsl(Lab))

print("\n")

HSL = np.array([0.06146012, 0.83084546, 0.43980783])
message_box(
    f'Converting to "Oklab" colourspace from given "Okhsl" colourspace:\n\n\t{HSL}'
)
print(colour.Okhsl_to_Oklab(HSL))

print("\n")

message_box(
    f'Converting to "Okhsv" colourspace from given "Oklab" colourspace:\n\n\t{Lab}'
)
print(colour.Oklab_to_Okhsv(Lab))

print("\n")

HSV = np.array([0.06146012, 0.84950111, 0.71686519])
message_box(
    f'Converting to "Oklab" colourspace from given "Okhsv" colourspace:\n\n\t{HSV}'
)
print(colour.Okhsv_to_Oklab(HSV))

print("\n")

XYZ = np.array([0.20654008, 0.12197225, 0.05136952])
message_box(
    'Converting to the "ProLab" colourspace from given "CIE XYZ" '
    "tristimulus values:\n\n"
    f"\t{XYZ}"
)
print(colour.XYZ_to_ProLab(XYZ))

print("\n")

ProLab = np.array([0.36571124, -0.11114798, 0.01594746])
message_box(
    'Converting to "CIE XYZ" tristimulus values from given "ProLab" '
    "colourspace values:\n\n"
    f"\t{ProLab}"
)
print(colour.ProLab_to_XYZ(ProLab))

print("\n")

XYZ = np.array([0.20654008, 0.12197225, 0.05136952])
message_box(
    'Converting to the "Simple Uniform Colourspace" from given "CIE XYZ" '
    "tristimulus values:\n\n"
    f"\t{XYZ}"
)
print(colour.XYZ_to_sUCS(XYZ))

print("\n")

Iab = np.array([42.62923653, 36.97646831, 14.12301358])
message_box(
    'Converting to "CIE XYZ" tristimulus values from given '
    '"Simple Uniform Colourspace" values:\n\n'
    f"\t{Iab}"
)
print(colour.sUCS_to_XYZ(Iab))

print("\n")

XYZ = np.array([19.01, 20.00, 21.78])
XYZ_w = np.array([95.05, 100.00, 108.88])
L_A = 318.31
Y_b = 20.0
specification_CIECAM02 = colour.XYZ_to_CIECAM02(
    XYZ, XYZ_w, L_A, Y_b, colour.VIEWING_CONDITIONS_CIECAM02["Average"]
)
JMh = np.array(
    [
        specification_CIECAM02.J,
        specification_CIECAM02.M,
        specification_CIECAM02.h,
    ]
)
message_box(
    f'Converting to "CAM02-UCS" colourspace from given "CIECAM02" colour '
    f'appearance model "JMh" correlates:\n\n\t{JMh}'
)
print(colour.JMh_CIECAM02_to_CAM02UCS(JMh))

print("\n")

message_box(
    f'Converting to "CAM02-UCS" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{JMh}"
)
print(colour.XYZ_to_CAM02UCS(XYZ / 100, XYZ_w=XYZ_w / 100, L_A=L_A, Y_b=Y_b))

print("\n")

specification_CAM16 = colour.XYZ_to_CAM16(
    XYZ, XYZ_w, L_A, Y_b, colour.VIEWING_CONDITIONS_CAM16["Average"]
)
JMh = np.array([specification_CAM16.J, specification_CAM16.M, specification_CAM16.h])
message_box(
    f'Converting to "CAM16-UCS" colourspace from given "CAM16" colour '
    f'appearance model "JMh" correlates:\n\n\t{JMh}'
)
print(colour.JMh_CAM16_to_CAM16UCS(JMh))

message_box(
    f'Converting to "CAM16-UCS" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{JMh}"
)
print(colour.XYZ_to_CAM16UCS(XYZ / 100, XYZ_w=XYZ_w / 100, L_A=L_A, Y_b=Y_b))

print("\n")

XYZ = np.array([0.20654008, 0.12197225, 0.05136952])
message_box(
    f'Converting to "XYB" colourspace from given "CIE XYZ" tristimulus '
    f"values:\n\n\t{XYZ}"
)
print(colour.XYZ_to_XYB(XYZ))

print("\n")

XYB = np.array([0.01776702, 0.37252982, 0.36786461])
message_box(
    f'Converting to "CIE XYZ" tristimulus values from "XYB" colourspace:\n\n\t{XYB}'
)
print(colour.XYB_to_XYZ(XYB))


print("\n")

RGB = np.array([0.45620519, 0.03081071, 0.04091952])
message_box(
    f'Converting to "oRGB" colourspace from given "R\'G\'B\'" values:\n\n\t{RGB}'
)
print(colour.RGB_to_oRGB(RGB))

print("\n")

oRGB = np.array([0.15915606, -0.00656202, 0.42037055])
message_box(
    f'Converting to "R\'G\'B\'" colourspace from given "oRGB" values:\n\n\t{oRGB}'
)
print(colour.oRGB_to_RGB(oRGB))
