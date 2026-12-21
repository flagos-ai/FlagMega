# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest

from flagmega.errors import ImporterError
from flagmega.importer.formats.onnx_int4 import OnnxInt4Checkpoint, _decode, pack_q4_0, read_initializers

np = pytest.importorskip("numpy")


def _varint(value):
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes([*out, value])


def _field(number, payload):
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    payload = payload.encode() if isinstance(payload, str) else payload
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _model(*tensors):
    return _field(7, b"".join(_field(5, tensor) for tensor in tensors))


def _external(location, offset, length):
    return b"".join(_field(13, _field(1, key) + _field(2, str(value)))
                    for key, value in (("location", location), ("offset", offset), ("length", length)))


def test_initializers_are_located_inline_and_in_external_data(tmp_path):
    values = np.arange(6, dtype="<f4")
    (tmp_path / "model.data").write_bytes(b"\0" * 300 + values.tobytes())
    (tmp_path / "model.onnx").write_bytes(_model(
        _field(1, 300) + _field(1, 1) + _field(2, 2) + _field(8, "inline") + _field(9, bytes(range(200)) + b"\1" * 100),
        _field(1, _varint(2) + _varint(3)) + _field(2, 1) + _field(8, "external") + _external("model.data", 300, 24),
    ))
    found = read_initializers(tmp_path / "model.onnx")
    assert found["inline"].shape == (300, 1)
    assert found["inline"].array()[5, 0] == 5
    assert found["external"].array().tolist() == values.reshape(2, 3).tolist()


def test_external_data_must_stay_beside_the_model(tmp_path):
    (tmp_path / "model.onnx").write_bytes(_model(
        _field(1, 1) + _field(2, 2) + _field(8, "x") + _external("../secret", 0, 1)))
    with pytest.raises(ImporterError, match="outside"):
        read_initializers(tmp_path / "model.onnx")


def test_packed_blocks_decode_to_the_same_values_as_q4_0():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 256, (3, 4, 16), dtype=np.uint8)
    scales = rng.normal(size=(3, 4)).astype("<f2")
    blocks = pack_q4_0(codes, scales).reshape(3, 4, 18)
    scale = blocks[..., :2].copy().view("<f2").astype(np.float32)
    body = blocks[..., 2:]
    q4_0 = np.concatenate([body & 15, body >> 4], -1).astype(np.float32) - 8
    np.testing.assert_array_equal((q4_0 * scale).reshape(3, 128), _decode(codes, scales))


def test_only_the_complete_release_is_accepted(tmp_path):
    assert not OnnxInt4Checkpoint.accepts(tmp_path)
    for name in ("text.onnx", "embedding.onnx", "engram.onnx"):
        (tmp_path / name).touch()
    with pytest.raises(ImporterError, match="genai_config.json"):
        OnnxInt4Checkpoint(tmp_path)
    (tmp_path / "genai_config.json").touch()
    assert OnnxInt4Checkpoint.accepts(tmp_path)
    assert OnnxInt4Checkpoint.accepts(tmp_path / "text.onnx")
