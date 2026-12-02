# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Four-row native consumer, embedded in ordinary compiler-owned Triton entries.

NVCC lowers the bounded CUDA schedule to PTX at artifact generation time. The
renderer substitutes only entry parameters and return instructions. The normal
Triton compiler assembles and launches it with the existing physical pool ABI.
There is no runtime installer, shared library, or report dependency.
"""
from functools import lru_cache
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from . import iq4_q8_renderer as accepted
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import CodegenError
from flagmega.ir.launch_recipe import TaskLaunchRecipe

VARIANT = 'four_rows_native_v1'
SCHEMA = 'flagmega.iq4-q8-four-rows/v1'
ABI = 'H003ConsumerPartial-f32-4x4x32/native-four-rows/v1'
SHAPES = {'in_proj_qkv': ('iq4_q8_projection', 10240, 5120),
          'in_proj_z': ('iq4_q8_projection', 6144, 5120),
          'out_proj': ('iq4_q8_projection', 5120, 6144),
          'mlp_down': ('iq4_q8_projection', 5120, 17408),
          'logits': ('iq4_q8_projection', 248320, 5120)}


def qualify(family, n, k):
    return next((q for q, shape in SHAPES.items() if shape == (family, n, k)), None)


def parameters(family):
    return {**accepted.implementation_parameters(family), 'tile_n': 2,
            'num_stages': 1, 'maxnreg': 80, 'ptx_options': '--minnctapersm=6'}


def implementation(qualification):
    family, n, _ = SHAPES[qualification]
    return TritonImplementation(
        'tir.' + family + '.' + VARIANT + '.' + qualification, family, VARIANT,
        parameters=parameters(family),
        facts={'internal_grid_barriers': 0, 'required_codegen_backend': 'triton'},
        contract={'mapping_identity': VARIANT,
                  'row_epoch_recipe': TaskLaunchRecipe(n, 2, 'ordinary').to_data()})


def validate_raw(raw):
    attrs = raw['semantic_attrs']
    if (raw['variant'] != VARIANT or
            qualify(raw['family'], attrs['logical_n'], attrs['logical_k']) is None):
        raise CodegenError('Four-row consumer requires a qualified projection.')
    rows = accepted._shape(accepted._bindings(raw, 'inputs', 'q8')[0]['abi'], 'logical_shape')[0]
    if rows != 4:
        raise CodegenError('Four-row native consumer requires exactly four token rows.')
    for key, value in parameters(raw['family']).items():
        if accepted._canonical(raw['parameters'].get(key)) != accepted._canonical(value):
            raise CodegenError('Four-row native parameter mismatch: ' + key)
    mapping = TaskLaunchRecipe(attrs['logical_n'], 2, 'ordinary').to_data()
    if accepted._canonical(raw['parameters'].get('task_mapping')) != accepted._canonical(mapping):
        raise CodegenError('Four-row native task mapping mismatch.')
    accepted.validate_raw({**raw, 'variant': accepted.VARIANT,
                          'parameters': accepted.implementation_parameters(raw['family'])})


@lru_cache(maxsize=None)
def inline_ptx(n, k, mode, f32):
    nvcc = shutil.which('nvcc')
    if nvcc is None:
        raise CodegenError('Four-row native code generation requires nvcc on PATH.')
    source = Path(__file__).with_name('iq4_q8_four_rows.cu')
    with tempfile.TemporaryDirectory(prefix='flagmega-four-rows-') as directory:
        output = Path(directory) / 'consumer.ptx'
        result = subprocess.run([nvcc, '-ptx', '-O3', '-arch=sm_120',
                                 '-DFM_N=' + str(n), '-DFM_K=' + str(k),
                                 '-DFM_MODE=' + str(mode), '-DFM_F32=' + str(f32),
                                 str(source), '-o', str(output)], capture_output=True, text=True)
        if result.returncode:
            raise CodegenError('Four-row CUDA lowering failed: ' + result.stderr)
        ptx = output.read_text()
    start = ptx.index('{', ptx.index('.entry four_rows'))
    body = ptx[start:ptx.rindex('}') + 1].replace('$', 'FM_')
    # Inline operand registers belong to the outer LLVM-generated entry. Give
    # every NVCC virtual register a separate namespace so scoped declarations
    # cannot shadow the substituted pointer operands (for example %rd1).
    body = re.sub(r'%(rd|rs|r|p)(?=[0-9<])', r'%fm_\1', body)
    # Shared declarations inside the entry become scoped inline-PTX storage.
    # NVCC emits one load per used pointer; unused Z is legitimately absent.
    for index in range(4):
        body = re.sub(r'ld\.param\.[ub]64\s+(%\w+),\s*\[four_rows_param_' + str(index) + r'\];',
                      lambda m: 'mov.u64 ' + m[1] + ', $' + str(index + 1) + ';', body)
    if 'ld.param' in body or re.search(r'\bcall(?:\.|\s)', body):
        raise CodegenError('Four-row PTX contains an unresolved parameter or device call.')
    body = re.sub(r'\bret;', 'bra FM_DONE;', body)
    body = body[:-1] + '\nFM_DONE:\nmov.u32 $0, 0;\n}'
    return repr(body)


def materialize(raw):
    validate_raw(raw)
    result = accepted.materialize({**raw, 'variant': accepted.VARIANT,
                                   'parameters': accepted.implementation_parameters(raw['family'])})
    c = result['constexprs']
    options = {key: parameters(raw['family'])[key] for key in result['compile_options']}
    options['consumer_barrier_abi'] = ABI
    return {**result, 'schema': SCHEMA, 'grid': [c['N'] // 2, 1, 1],
            'jit_module': '', 'jit_entry': '', 'compile_options': options,
            'constexprs': {**c, 'COLS': 2},
            'native_ptx': inline_ptx(c['N'], c['K'], c['MODE'],
                                     int(raw['semantic_attrs']['output_data_type'] == 'float32'))}
