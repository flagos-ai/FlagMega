# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dequantize individual lanes from the canonical row-major block ABI."""

from dataclasses import dataclass, replace

from flagmega.ir.types.quantized_type import quant_encoding


@dataclass(frozen=True)
class QuantDequantTrait:
    encoding: str
    body: str
    imports: tuple[str, ...] = ()
    physical_block: tuple[int, int] | None = None
    symbol_suffix: str = ""

    @property
    def helper(self) -> str:
        return f"load_{self.encoding}{self.symbol_suffix}"

    def definition(self) -> str:
        if self.physical_block is None:
            block = quant_encoding(self.encoding)
            elements, nbytes = block.block_elements, block.block_bytes
        else:
            elements, nbytes = self.physical_block
        return (
            f"@triton.jit\ndef {self.helper}(weight, row, k, live, K: tl.constexpr):\n"
            f"    row_bytes: tl.constexpr = triton.cdiv(K, {elements}) * {nbytes}\n"
            f"    base = weight + row * row_bytes + k // {elements} * {nbytes}\n"
            f"    lane = k % {elements}\n"
            + "".join(f"    {line}\n" for line in self.body.strip().splitlines())
        )

    def load(self, pointer: str, row: str, k: str, mask: str, width: int) -> str:
        return f"{self.helper}({pointer}, {row}, {k}, {mask}, {width})"


_HALF = """bits = tl.load(base, live, 0).to(tl.int16) | (tl.load(base + 1, live, 0).to(tl.int16) << 8)
scale = bits.to(tl.float16, bitcast=True).to(tl.float32)
"""

_K_SCALE = """minimum_bits = (tl.load(base + 2, live, 0).to(tl.int16)
                | (tl.load(base + 3, live, 0).to(tl.int16) << 8))
minimum = minimum_bits.to(tl.float16, bitcast=True).to(tl.float32)
group = lane // 32
low_scale = tl.load(base + 4 + group % 4, live, 0).to(tl.int32)
low_min = tl.load(base + 8 + group % 4, live, 0).to(tl.int32)
upper = tl.load(base + 12 + group % 4, live, 0).to(tl.int32)
s = tl.where(group < 4, low_scale & 63, (upper & 15) | ((low_scale >> 6) << 4))
m = tl.where(group < 4, low_min & 63, (upper >> 4) | ((low_min >> 6) << 4))
"""

_NIBBLE = """packed = tl.load(base + 2 + lane % 16, live, 0).to(tl.int32)
code = (packed >> (4 * (lane // 16))) & 15
"""

_QK_CODES = """low = tl.load(base + LOW_OFFSET + lane // 64 * 32 + lane % 32, live, 0).to(tl.int32)
code = (low >> (4 * (group % 2))) & 15
"""

_IQ4_IMPORT = (
    "from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import iq4_value",
)
_NVFP4_IMPORT = (
    "from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.fp4_dequant import decode_e2m1",
)

_TRAITS = {
    "q4_0": QuantDequantTrait("q4_0", _HALF + _NIBBLE + "return scale * (code - 8)"),
    "q4_1": QuantDequantTrait("q4_1", _HALF + _NIBBLE.replace("base + 2", "base + 4") + """\
minimum = (tl.load(base + 2, live, 0).to(tl.int16) | (tl.load(base + 3, live, 0).to(tl.int16) << 8))
return scale * code + minimum.to(tl.float16, bitcast=True).to(tl.float32)
"""),
    "q4_0x8": QuantDequantTrait("q4_0x8", """\
group = lane // 32
low = tl.load(base + group * 2, live, 0).to(tl.int16)
high = tl.load(base + group * 2 + 1, live, 0).to(tl.int16)
scale = (low | (high << 8)).to(tl.float16, bitcast=True).to(tl.float32)
packed = tl.load(base + 16 + (group // 2) * 32 + lane % 32, live, 0).to(tl.int32)
return scale * (((packed >> (4 * (group % 2))) & 15) - 8)
""", physical_block=(256, 144)),
    "q5_0": QuantDequantTrait("q5_0", _HALF + _NIBBLE.replace("base + 2", "base + 6") + """\
upper = tl.load(base + 2 + lane // 8, live, 0).to(tl.int32)
return scale * ((code | (((upper >> (lane % 8)) & 1) << 4)) - 16)
"""),
    "iq4_nl": QuantDequantTrait("iq4_nl", _HALF + _NIBBLE + "return scale * iq4_value(code)", _IQ4_IMPORT),
    "q8_0": QuantDequantTrait("q8_0", _HALF + """\
code = tl.load((base + 2 + lane).to(tl.pointer_type(tl.int8)), live, 0)
return scale * code.to(tl.float32)
"""),
    "q4_k": QuantDequantTrait("q4_k", _HALF + _K_SCALE + _QK_CODES.replace("LOW_OFFSET", "16")
                              + "return scale * s * code - minimum * m"),
    "q5_k": QuantDequantTrait("q5_k", _HALF + _K_SCALE + _QK_CODES.replace("LOW_OFFSET", "48") + """\
high = tl.load(base + 16 + lane % 32, live, 0).to(tl.int32)
code |= ((high >> group) & 1) << 4
return scale * s * code - minimum * m
"""),
    "q6_k": QuantDequantTrait("q6_k", """quarter = (lane % 128) // 32
low_offset = (lane // 128) * 64 + (quarter % 2) * 32 + lane % 32
low = tl.load(base + low_offset, live, 0).to(tl.int32)
high = tl.load(base + 128 + (lane // 128) * 32 + lane % 32, live, 0).to(tl.int32)
code = (((low >> (4 * (quarter // 2))) & 15) | (((high >> (2 * quarter)) & 3) << 4)) - 32
bits = tl.load(base + 208, live, 0).to(tl.int16) | (tl.load(base + 209, live, 0).to(tl.int16) << 8)
scale = bits.to(tl.float16, bitcast=True).to(tl.float32)
factor = tl.load(base + 192 + lane // 16, live, 0).to(tl.int8, bitcast=True).to(tl.float32)
return scale * factor * code
"""),
    "iq4_xs": QuantDequantTrait("iq4_xs", _HALF + """group = lane // 32
low = tl.load(base + 4 + group // 2, live, 0).to(tl.int32)
high = tl.load(base + 2 + group // 4, live, 0).to(tl.int32)
factor = (((high >> (2 * (group % 4))) & 3) << 4) | ((low >> (4 * (group % 2))) & 15)
packed = tl.load(base + 8 + group * 16 + lane % 16, live, 0).to(tl.int32)
code = (packed >> (4 * ((lane % 32) // 16))) & 15
return scale * (factor - 32) * iq4_value(code)
""", _IQ4_IMPORT),
    "q8_1": QuantDequantTrait("q8_1", _HALF + """code = tl.load((base + 4 + lane).to(tl.pointer_type(tl.int8)), live, 0)
return scale * code.to(tl.float32)
"""),
    "nvfp4": QuantDequantTrait("nvfp4", """scale = tl.load(base, live, 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
packed = tl.load(base + 1 + lane // 2, live, 0).to(tl.int32)
return scale * decode_e2m1((packed >> (4 * (lane % 2))) & 15)
""", _NVFP4_IMPORT),
    "block_fp8": QuantDequantTrait("block_fp8", """scale = tl.load(base.to(tl.pointer_type(tl.float32)), live, 0)
code = tl.load(base + 4 + lane, live, 0).to(tl.float8e4nv, bitcast=True)
return scale * code.to(tl.float32)
"""),
    "int4_gs32": QuantDequantTrait("int4_gs32", _HALF + """packed = tl.load(base + 2 + lane // 2, live, 0).to(tl.int32)
code = (packed >> (4 * (lane % 2))) & 15
return scale * ((code ^ 8) - 8)
"""),
}


def quant_dequant_trait(encoding: str) -> QuantDequantTrait:
    name = encoding.lower()
    return _TRAITS["int4_gs32" if name == "int4" else name]


def quant_affine_minimum_trait(encoding: str) -> QuantDequantTrait:
    trait = _TRAITS[encoding]
    if encoding not in {"q4_k", "q5_k"}:
        raise KeyError(encoding)
    return replace(trait, body=_K_SCALE + "return minimum * m", symbol_suffix="_minimum")
