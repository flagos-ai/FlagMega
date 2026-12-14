# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from flagmega.codegen.triton.programs.metax_scalar_rematerialization import FLAG, _prove, transformed_instances
from flagmega.errors import CodegenError
from flagmega.ir import MemoryAccessMode as M


def acc(name, start, size, mode, stride=0, *, scope='chip', reference=False):
    return NS(physical_id='workspace:@caller', buffer=name, offset=start, nbytes=size,
              sharing_scope=NS(value=scope), storage='workspace', effect=NS(physical_mode=mode),
              owner_stride_bytes=stride, is_reference=reference)


@pytest.mark.parametrize('bad', [None,'scratch-alias','wrong-scalar','read-write','foreign','block-scope','large'])
def test_physical_scalar_footprint_rejects_unsafe_aliases(bad):
    leaf = acc('partials',4352,1024,M.READ,4)
    pub = acc('scalar',4096,4,M.WRITE)
    read = acc('scalar',4096,4,M.READ)
    store = acc('out',0,4096,M.WRITE)
    if bad == 'scratch-alias': store.offset = 4352
    elif bad == 'wrong-scalar': read.buffer='other'
    elif bad == 'read-write': read.effect.physical_mode=M.READ|M.WRITE
    elif bad == 'foreign': read.is_reference=True
    elif bad == 'block-scope': pub.sharing_scope.value='block'
    elif bad == 'large': leaf.nbytes=2048
    assert _prove((leaf,pub),(read,store)) == (bad is None)


def test_host_envelope_exactly_replaces_an_adjacent_pair():
    a=['f','call-a','call-b']
    instances=[('f',('frame',),k) for k in a]
    rows=[{'call_path':['frame'],'metax_rematerialized_programs':a[1:]}]
    assert transformed_instances(NS(metadata={FLAG:True}),instances,rows) == [
        ('f',('frame',),('f',)),('f',('frame',),('call-a','call-b'))]
    with pytest.raises(CodegenError):
        transformed_instances(NS(metadata={}),instances,rows)
    with pytest.raises(CodegenError):
        transformed_instances(NS(metadata={FLAG:True}),instances[::-1],rows)
