"""
Demonstrate colour component transfer functions (CCTF) computations.

This module provides examples of colour component transfer functions
encoding and decoding operations.
"""

import colour
from colour.utilities import message_box

message_box("Colour Component Transfer Functions (CCTF) Computations")

C = 18 / 100

message_box(
    f'Encoding to video component signal value using "BT.709" OETF and given '
    f"linear-light value:\n\n\t{C}"
)
print(colour.oetf(C, function="ITU-R BT.709"))
print(colour.models.oetf_BT709(C))

print("\n")

N = 0.40900773
message_box(
    f'Decoding to linear-light value using "BT.1886" EOTF and given video '
    f"component signal value:\n\n\t{N}"
)
print(colour.eotf(N, function="ITU-R BT.1886"))
print(colour.models.eotf_BT1886(N))

print("\n")

message_box(f'Encoding to "Cineon" using given linear-light value:\n\n\t{C}')
print(colour.log_encoding(C, function="Cineon"))
print(colour.models.log_encoding_Cineon(C))

print("\n")

N = 0.45731961
message_box(f'Decoding to linear-light using given "Cineon" code value:\n\n\t{N}')
print(colour.log_decoding(N, function="Cineon"))
print(colour.models.log_decoding_Cineon(N))

print("\n")

message_box(f'Encoding to "PLog" using given linear-light value:\n\n\t{C}')
print(colour.log_encoding(C, function="PLog"))
print(colour.models.log_encoding_PivotedLog(C))

print("\n")

N = 0.43499511
message_box(f'Decoding to linear-light value using given "PLog" code value:\n\n\t{N}')
print(colour.log_decoding(N, function="PLog"))
print(colour.models.log_decoding_PivotedLog(N))

print("\n")

message_box(
    f"Encoding to video component signal value using a pure gamma function "
    f"and given linear-light value:\n\n\t{C}"
)
print(colour.gamma_function(C, 1 / 2.2))

print("\n")

N = 0.45865645
message_box(
    f"Decoding to linear-light value using a pure gamma function and given "
    f"video component signal value:\n\n\t{N}"
)
print(colour.gamma_function(N, 2.2))

print("\n")

E_p = 0.75
message_box(
    f'Mapping a "PQ" signal to a 1000 cd/m2 display using "BT.2408" EETF and '
    f"given signal value:\n\n\t{E_p}"
)
print(colour.eetf(E_p, function="ITU-R BT.2408", L_max=1000))
print(colour.models.eetf_BT2408(E_p, L_max=1000))

print("\n")

E_4 = 0.71424270
message_box(
    f'Recovering a "PQ" signal mapped to a 1000 cd/m2 display using "BT.2408" '
    f"inverse EETF and given signal value:\n\n\t{E_4}"
)
print(colour.eetf_inverse(E_4, function="ITU-R BT.2408", L_max=1000))
print(colour.models.eetf_inverse_BT2408(E_4, L_max=1000))
