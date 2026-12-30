# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate the stateless Pi0.5 FP32 oracle directly from LeRobot safetensors."""

import argparse
import math
from pathlib import Path

import numpy as np
import sentencepiece
import torch
import torch.nn.functional as F
from safetensors import safe_open

REFERENCE_DIR = Path(__file__).resolve().parents[1] / ".local" / "sota-reference"
CHECKPOINT = Path("/mnt/home-nas/resource/ml/models/pi05_libero_finetuned_v044")
PROMPT = "pick up the black bowl and place it on the plate"
SEED = 2026
STEPS = 10
FRAMES = 8
MODEL = "paligemma_with_expert.paligemma."
VISION = MODEL + "model.vision_tower.vision_model."
LANGUAGE = MODEL + "model.language_model."
EXPERT = "paligemma_with_expert.gemma_expert.model."


def load_observations(path):
    with np.load(path, allow_pickle=False) as data:
        if int(data["n"]) != FRAMES:
            raise ValueError(f"Expected {FRAMES} LIBERO frames in {path}")
        observations = [
            {"image": data[f"img_{i}"], "wrist_image": data[f"wrist_{i}"], "state": data[f"state_{i}"]}
            for i in range(FRAMES)
        ]
    for observation in observations:
        for name in ("image", "wrist_image"):
            image = observation[name]
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError(f"Invalid LIBERO {name}: {image.shape}, {image.dtype}")
    return observations


def tokenize(checkpoint):
    tokenizer = sentencepiece.SentencePieceProcessor(
        model_file=str(checkpoint / "paligemma_tokenizer.model")
    )
    # Pi0.5's stateless prompt includes BOS and PaliGemma's newline separator.
    ids = np.asarray([*tokenizer.encode(PROMPT, add_bos=True), 108], dtype=np.int64)
    if ids.shape != (13,):
        raise ValueError(f"Expected 13 prompt tokens, got {ids}")
    return ids


def load_action_stats(checkpoint):
    postprocessor = checkpoint / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    with safe_open(postprocessor, framework="np") as weights:
        return {
            f"action_{name}": weights.get_tensor(f"action.{name}").astype(np.float32).reshape(7)
            for name in ("q01", "q99", "mean", "std")
        }


def robot_actions(raw, stats):
    low = stats["action_q01"]
    high = stats["action_q99"]
    return (raw[..., :7] + 1.0) / 2.0 * (high - low + 1e-6) + low


def rope(x, first=0):
    frequency = 1e4 ** -(torch.arange(0, 256, 2, device=x.device).double() / 256)
    positions = first + torch.arange(x.shape[-2], device=x.device).double()
    angle = (positions[:, None] * frequency).float()
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()), dim=-1)


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


class Reference:
    """Pi0.5 forward pass matching FlashRT's _Reference with ten Euler steps."""

    def __init__(self, weights, prompt_ids):
        self.weights = weights
        self.fp32_weights = {}
        table = weights.get_slice("model." + MODEL + "lm_head.weight")
        rows = torch.cat([table[int(token):int(token) + 1] for token in prompt_ids])
        self.words = rows.to("cuda", torch.float32) * math.sqrt(2048)

    def weight(self, name):
        if name not in self.fp32_weights:
            self.fp32_weights[name] = self.weights.get_tensor("model." + name).to("cuda", torch.float32)
        return self.fp32_weights[name]

    def linear(self, x, name, bias=True):
        return F.linear(x, self.weight(name + ".weight"), self.weight(name + ".bias") if bias else None)

    def gated_mlp(self, x, layer):
        gate = F.gelu(self.linear(x, layer + "mlp.gate_proj", False), approximate="tanh")
        up = self.linear(x, layer + "mlp.up_proj", False)
        return self.linear(gate * up, layer + "mlp.down_proj", False)

    @staticmethod
    def attend(q, k, v):
        out = F.scaled_dot_product_attention(q, k, v).transpose(-2, -3)
        return out.reshape(*out.shape[:-2], -1)

    def vision_norm(self, x, name):
        return F.layer_norm(x, (1152,), self.weight(name + ".weight"), self.weight(name + ".bias"), 1e-6)

    def image_tokens(self, observation):
        pictures = np.stack((observation["image"], observation["wrist_image"]))
        x = (torch.from_numpy(pictures).cuda().float() / 127.5 - 1).permute(0, 3, 1, 2)
        patch = VISION + "embeddings.patch_embedding."
        x = F.conv2d(x, self.weight(patch + "weight"), self.weight(patch + "bias"), stride=14)
        x = x.flatten(2).transpose(1, 2) + self.weight(VISION + "embeddings.position_embedding.weight")
        for i in range(27):
            layer = f"{VISION}encoder.layers.{i}."
            h = self.vision_norm(x, layer + "layer_norm1")
            q, k, v = (
                self.linear(h, f"{layer}self_attn.{part}_proj").view(2, -1, 16, 72).transpose(1, 2)
                for part in "qkv"
            )
            x = x + self.linear(self.attend(q, k, v).view(x.shape), layer + "self_attn.out_proj")
            up = self.linear(self.vision_norm(x, layer + "layer_norm2"), layer + "mlp.fc1")
            x = x + self.linear(F.gelu(up, approximate="tanh"), layer + "mlp.fc2")
        h = self.vision_norm(x, VISION + "post_layernorm")
        return self.linear(h, MODEL + "model.multi_modal_projector.linear").view(512, 2048)

    def gemma_qkv(self, x, layer):
        return (
            self.linear(x, f"{layer}self_attn.{part}_proj", False).view(len(x), -1, 256).transpose(0, 1)
            for part in "qkv"
        )

    def keys_values(self, image_tokens):
        x = torch.cat((image_tokens, self.words))
        keys = []
        values = []
        for i in range(18):
            layer = f"{LANGUAGE}layers.{i}."
            h = rms(x) * (1 + self.weight(layer + "input_layernorm.weight"))
            q, k, v = self.gemma_qkv(h, layer)
            q, k = rope(q), rope(k)
            keys.append(k[0])
            values.append(v[0])
            attn = self.attend(q, k.expand_as(q), v.expand_as(q))
            x = x + self.linear(attn, layer + "self_attn.o_proj", False)
            h = rms(x) * (1 + self.weight(layer + "post_attention_layernorm.weight"))
            x = x + self.gated_mlp(h, layer)
        return torch.stack(keys), torch.stack(values)

    def step_time(self, periods, step):
        angle = (1 - step / STEPS) * 2 * math.pi / periods
        t = torch.cat((angle.sin(), angle.cos())).float()
        t = F.silu(self.linear(t, "time_mlp_in"))
        return F.silu(self.linear(t, "time_mlp_out"))

    def adaptive_parameters(self, time, name):
        return self.linear(time, name + ".dense").chunk(3)

    def denoise(self, keys, values, noise):
        x = torch.from_numpy(noise).cuda()
        periods = 4e-3 * 1e3 ** torch.linspace(0, 1, 512, device=x.device).double()
        rows = keys.shape[1]
        for step in range(STEPS):
            t = self.step_time(periods, step)
            h = self.linear(x, "action_in_proj")
            for i in range(18):
                layer = f"{EXPERT}layers.{i}."
                scale, shift, gate = self.adaptive_parameters(t, layer + "input_layernorm")
                q, k, v = self.gemma_qkv(rms(h) * (1 + scale) + shift, layer)
                q, k = rope(q, rows), rope(k, rows)
                k = torch.cat((keys[i], k[0])).expand(8, -1, -1)
                v = torch.cat((values[i], v[0])).expand(8, -1, -1)
                h = h + gate * self.linear(self.attend(q, k, v), layer + "self_attn.o_proj", False)
                scale, shift, gate = self.adaptive_parameters(t, layer + "post_attention_layernorm")
                h = h + gate * self.gated_mlp(rms(h) * (1 + scale) + shift, layer)
            scale, shift, _ = self.adaptive_parameters(t, EXPERT + "norm")
            x = x - self.linear(rms(h) * (1 + scale) + shift, "action_out_proj") / STEPS
        return x


def require_fp32(name, array, shape):
    if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite float32 {shape}, got {array.shape}, {array.dtype}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--observations", type=Path, default=REFERENCE_DIR / "pi05_libero.npz")
    parser.add_argument("--output", type=Path, default=REFERENCE_DIR / "reference_fp32.npz")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    observations = load_observations(args.observations)
    ids = tokenize(args.checkpoint)
    noise = torch.randn(10, 32, generator=torch.Generator().manual_seed(SEED)).numpy()
    stats = load_action_stats(args.checkpoint)
    output = {"prompt_ids": ids, "prompt_text": np.asarray(PROMPT), "noise": noise, **stats}
    raw = []
    with safe_open(args.checkpoint / "model.safetensors", framework="pt") as weights:
        reference = Reference(weights, ids)
        for i, observation in enumerate(observations):
            image = reference.image_tokens(observation)
            keys, values = reference.keys_values(image)
            if i == 0:
                output["frame0_vision_tokens"] = image.cpu().numpy()
                output["frame0_prefix_k"] = keys.cpu().numpy()
                output["frame0_prefix_v"] = values.cpu().numpy()
            raw.append(reference.denoise(keys, values, noise).cpu().numpy())
            print(f"Generated FP32 frame {i + 1}/{FRAMES}", flush=True)

    output["raw_actions"] = np.stack(raw)
    output["robot_actions"] = robot_actions(output["raw_actions"], stats)
    shapes = {
        "noise": (10, 32),
        "frame0_vision_tokens": (512, 2048),
        "frame0_prefix_k": (18, 525, 256),
        "frame0_prefix_v": (18, 525, 256),
        "raw_actions": (FRAMES, 10, 32),
        "robot_actions": (FRAMES, 10, 7),
        **dict.fromkeys(stats, (7,)),
    }
    for name, shape in shapes.items():
        require_fp32(name, output[name], shape)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez(stream, **output)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
