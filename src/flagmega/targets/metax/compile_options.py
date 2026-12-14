# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C550-local lowering controls; not part of the generic CLI options."""

from dataclasses import dataclass


@dataclass(frozen=True)
class C550LoweringOptions:
    metax_readonly_layout: bool = False
    fuse_native_bf16_inputs: bool = False
    packed_linear_row_tiles: bool = False
    ordered_pool_walk: bool = False
    packed_q5k_header_words: bool = False
    packed_routed_q4k_header_words: bool = False
    packed_routed_iq4xs_header_words: bool = False
    metax_add_mul_regions: bool = False
    metax_compact_rhs: bool = False
    metax_compact_rhs_replan: bool = False
    metax_add_register_edge: bool = False
    packed_q8_scale_blocks: bool = False
    packed_q8_two_rows: bool = False
    packed_q6_tail_scale: bool = False
    packed_q6_halfwords: bool = False
    metax_rope_kv_write: bool = False
    packed_q5_nibble_pairs: bool = False
    packed_q4_nibble_pairs: bool = False
    metax_iq4_byteperm: bool = False
    metax_prepare_group4: bool = False
    metax_routed_pair: bool = False
    metax_soa_batch_pair: bool = False
    metax_soa_mma: bool = False
    metax_register_capped: bool = False
    metax_independent_launches: bool = False
    metax_q8_virtual_pair: bool = False
    metax_q5_mtile: bool = False
    metax_head_xpose: bool = False
    metax_dense_xpose: bool = False
    metax_wide_q5_xpose: bool = False
    metax_q5_bounded: bool = False
    metax_grouped_xpose: bool = False
    metax_q8_xpose_pair: bool = False
    metax_soa_panel16: bool = False
    metax_head_partials: int = 416
    metax_dense_q8_pair: bool = False
    metax_gated_prepare: bool = False
    metax_compact_q8: bool = False
    metax_compact_q8_integer: bool = False
    metax_compact_q8_cuda_round: bool = False
    metax_prepare_fuse: bool = False

    def validate(self, options):
        if type(self.metax_compact_rhs_replan) is not bool or (self.metax_compact_rhs_replan and not self.metax_compact_rhs):
            raise ValueError("Compact RHS replan requires the existing ordinary C550 folding path.")
        if type(self.metax_compact_rhs) is not bool or (self.metax_compact_rhs and options.target != 'metax-c550'):
            raise ValueError('Compact RHS folding requires ordinary C550.')
        if type(self.metax_add_register_edge) is not bool or self.metax_add_register_edge and not self.metax_add_mul_regions:
            raise ValueError('The private add register edge requires proved ordinary add/mul regions.')
        if type(self.metax_add_mul_regions) is not bool or (self.metax_add_mul_regions and (
                options.target != 'metax-c550' or options.target_options is not None)):
            raise ValueError('Local add/mul grouping requires ordinary C550 without a separate target preset.')
        if type(self.packed_q8_scale_blocks) is not bool or (self.packed_q8_scale_blocks and (
                options.target != 'metax-c550' or self.packed_linear_row_tiles)):
            raise ValueError('Q8_0 block scales require ordinary C550 without row-panel tiling.')
        if type(self.packed_q8_two_rows) is not bool or self.packed_q8_two_rows and not self.packed_q8_scale_blocks:
            raise ValueError('Q8_0 two rows requires the independent C550 block-scale policy.')
        if type(self.packed_q6_tail_scale) is not bool or (self.packed_q6_tail_scale and (
                options.target != 'metax-c550' or self.packed_linear_row_tiles)):
            raise ValueError('Q6_K tail scale requires ordinary C550 without row panels.')
        packed_word_options = (self.packed_q5k_header_words, self.packed_routed_q4k_header_words,
                               self.packed_routed_iq4xs_header_words)
        if any(type(option) is not bool for option in packed_word_options) or (any(packed_word_options) and (
                options.target != 'metax-c550' or self.packed_linear_row_tiles)):
            raise ValueError('Packed GGML word loads require C550 and are independent of row panel tiling.')
        if type(self.packed_linear_row_tiles) is not bool or (self.packed_linear_row_tiles and options.target != 'metax-c550'):
            raise ValueError('Packed linear row tiles require an explicit boolean and the C550 backend.')
        if type(self.fuse_native_bf16_inputs) is not bool or (self.fuse_native_bf16_inputs and options.target!='metax-c550'):
            raise ValueError('Native BF16 load fusion requires an explicit boolean and the reviewed C550 backend.')
        if type(self.ordered_pool_walk) is not bool or (self.ordered_pool_walk and options.target != 'metax-c550'):
            raise ValueError('Ordered pool walk requires an explicit boolean and the C550 backend.')
        if type(self.metax_readonly_layout) is not bool or (self.metax_readonly_layout
                and options.codegen_backend != "triton-tle"):
            raise ValueError("MetaX read-only layout requires an explicit boolean and the triton-tle backend.")
        for name in ('metax_head_xpose', 'metax_dense_xpose', 'metax_wide_q5_xpose',
                     'metax_grouped_xpose', 'metax_q8_xpose_pair', 'metax_q5_bounded', 'metax_soa_panel16'):
            enabled = getattr(self, name)
            if type(enabled) is not bool or (enabled and not (
                    options.codegen_backend == 'triton-tle' and options.target == 'metax-c550'
                    and self.metax_readonly_layout and self.metax_iq4_byteperm
                    and self.metax_compact_q8 and self.metax_compact_q8_integer)):
                raise ValueError(f'{name} requires sealed compact C550 TLE SoA.')
        if self.metax_soa_panel16 and not any((self.metax_head_xpose, self.metax_dense_xpose,
                                               self.metax_grouped_xpose, self.metax_q8_xpose_pair)):
            raise ValueError('Panel16 needs at least one compatible transpose reader.')
        if self.metax_grouped_xpose and not self.metax_soa_mma:
            raise ValueError('Grouped transpose requires selective SoA MMA.')
        if self.metax_q8_xpose_pair and (not self.metax_soa_batch_pair or self.metax_q8_virtual_pair):
            raise ValueError('Q8 transpose pair requires SoA pairing and excludes virtual pairing.')

    @property
    def head_partials(self):
        return 832 if self.metax_head_xpose and self.metax_head_partials == 416 else self.metax_head_partials
