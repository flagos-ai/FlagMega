# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Consume a load-time-verified ordinary C550 host region plan."""
from flagmega.errors import RuntimeContractError


def launch_regions(plan, prepared, torch, device, arguments, descriptors, *, stream):
    # A raw stream handle does not identify the stream to Torch's capture
    # query: certify the current stream only and use that same handle below.
    if stream is not None:
        raise RuntimeContractError('C550 no-Graph regions require the current stream (stream=None).')
    if len(prepared) != plan['launch_count']:
        raise RuntimeContractError('C550 no-Graph region launch count changed.')
    cursor = 0
    for region in plan['regions']:
        if (region['mode'] != 'ordinary' or region['start'] != cursor
                or not cursor < region['stop'] <= len(prepared)
                or len(region['launches']) != region['stop'] - cursor):
            raise RuntimeContractError('C550 no-Graph regions do not cover the prepared sequence.')
        cursor = region['stop']
    if cursor != len(prepared):
        raise RuntimeContractError('C550 no-Graph regions do not cover the prepared sequence.')
    with torch.cuda.device(device):
        try:
            active = torch.cuda.is_current_stream_capturing()
            sid = torch.cuda.current_stream(device).cuda_stream
        except (AttributeError, RuntimeError) as error:
            raise RuntimeContractError('C550 no-Graph regions require a known noncapturing stream.') from error
        if active is not False:
            raise RuntimeContractError('C550 no-Graph regions require a known noncapturing stream.')
        if type(sid) is not int or sid < 0:
            raise RuntimeContractError('C550 no-Graph regions require a verified stream handle.')
        for region in plan['regions']:
            for kernel in prepared[region['start']:region['stop']]:
                kernel.launch(*arguments, *descriptors, stream=sid)
