"""
Demonstrate *YCoCg* colour encoding computations.

This module provides examples of conversions between RGB colourspaces
and *YCoCg* colour encoding.
"""

import numpy as np

import colour
from colour.utilities import message_box

message_box('"YCoCg" Colour Encoding Computations')

RGB = np.array([0.45620519, 0.03081071, 0.04091952])
message_box(
    f'Converting to the "YCoCg" colour encoding from given "RGB" colourspace '
    f"values:\n\n\t{RGB}"
)
print(colour.RGB_to_YCoCg(RGB))

print("\n")

YCoCg = np.array([0.13968653, 0.20764283, -0.10887582])
message_box(
    f'Converting to the "RGB" colourspace values from "YCoCg" colour encoding '
    f"values:\n\n\t{YCoCg}"
)
print(colour.YCoCg_to_RGB(YCoCg))

print("\n")

RGB = np.array([255, 128, 0])
message_box(
    f'Converting to the reversible "YCgCo-Re" colour encoding from given 8-bit '
    f'"RGB" code values:\n\n\t{RGB}'
)
print(colour.RGB_to_YCgCo_R(RGB, bits=8, method="YCgCo-Re"))

print("\n")

YCgCo = np.array([127, 513, 767])
message_box(
    f'Converting to 8-bit "RGB" code values from given reversible "YCgCo-Re" '
    f"colour encoding code values:\n\n\t{YCgCo}"
)
print(colour.YCgCo_R_to_RGB(YCgCo, bits=8, method="YCgCo-Re"))
