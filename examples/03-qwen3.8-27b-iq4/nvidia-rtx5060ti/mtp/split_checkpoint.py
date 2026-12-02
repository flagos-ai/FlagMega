"""Representation-preserving offline K split; no dequantization or repacking."""
import hashlib
import json
from pathlib import Path

import numpy as np
from flagmega.importer import GGUFCheckpoint
from flagmega.importer.checkpoint import TensorByteRange, TensorInfo

PREFIX = 'model.language_model.layers.64.nextn.'
PARENT = PREFIX + 'eh_proj.weight'

def sha(data):
    return hashlib.sha256(memoryview(data).cast('B')).hexdigest()

class SplitCheckpoint:
    def __init__(self, checkpoint, output, *, mode='image'):
        self.parent = GGUFCheckpoint(checkpoint)
        self.mode = mode
        self.config = self.parent.config
        self.keys = (*self.parent.keys, *(PREFIX + 'eh_' + r + '.weight' for r in ('e', 'h')))
        info = self.parent.tensor_info(PARENT)
        assert info.shape == (5120, 10240) and info.quant_type == 'IQ4_XS'
        assert 5120 % 256 == 0
        raw = self.parent._raw['blk.64.nextn.eh_proj.weight']
        original = np.asarray(raw.data).view(np.uint8).reshape(5120, 40, 136)
        self.parts = {PREFIX + 'eh_' + role + '.weight': original[:, start:start+20].copy().reshape(5120, 2720)
                      for role, start in [('e', 0), ('h', 20)]}
        Path(output).joinpath('weights').mkdir(parents=True, exist_ok=True)
        self.paths = {}
        records = []
        for key, part in self.parts.items():
            path = Path(output) / 'weights' / (key.rsplit('.', 2)[1] + '.iq4_xs.bin')
            if not path.exists() or sha(path.read_bytes()) != sha(part):
                path.write_bytes(part.tobytes())
            assert path.stat().st_size == 13_926_400
            self.paths[key] = path
            records.append(dict(key=key, path=str(path), logical_shape=[5120, 5120],
                                physical_shape=[5120, 2720], nbytes=part.nbytes,
                                sha256=sha(part), quantization_blocks_per_row=20))
        reassembled = np.concatenate([p.reshape(5120, 20, 136) for p in self.parts.values()], axis=1)
        assert np.array_equal(reassembled, original)
        proof = dict(schema='flagmega.r078-k-split/v1', checkpoint=str(checkpoint),
                     original_key='blk.64.nextn.eh_proj.weight', quantization_block_elements=256,
                     quantization_block_bytes=136, split_k=5120, split_block=20,
                     original_nbytes=original.nbytes, original_sha256=sha(original),
                     reassembled_nbytes=reassembled.nbytes, reassembled_sha256=sha(reassembled),
                     byte_equal=True, halves=records)
        (Path(output)/'split-proof.json').write_text(json.dumps(proof, indent=2)+'\n')

    def tensor_info(self, key):
        if key in self.parts:
            info = self.parent.tensor_info(PARENT)
            return TensorInfo(key, info.dtype, (5120, 5120), str(self.paths[key]),
                              quant_type='IQ4_XS', physical_shape=(5120, 2720))
        return self.parent.tensor_info(key)

    def tensor_byte_range(self, key):
        if key in self.parts:
            if self.mode == 'image':
                return TensorByteRange(self.paths[key], 0, 13_926_400, 'IQ4_XS')
            return None
        return self.parent.tensor_byte_range(key)

    def load_tensor(self, key, *, device='cpu'):
        if key in self.parts:
            import torch
            return torch.from_numpy(self.parts[key]).to(device=device)
        return self.parent.load_tensor(key, device=device)

    def quantization_of(self, key):
        return self.tensor_info(key).quant_type

    def cache_identity(self, keys):
        keys = tuple(keys)
        return dict(schema='flagmega.r078-split-checkpoint/v1',
                    parent=self.parent.cache_identity(k for k in keys if k not in self.parts),
                    halves=[dict(key=k, sha256=sha(self.parts[k]), nbytes=self.parts[k].nbytes)
                            for k in sorted(keys) if k in self.parts])

