from flagmega.dialects.ftt.ops._pattern_match_ops_ftt_1 import _ftt_dialect_1
from flagmega.dialects.hardware.spacemit.k3.ops._pattern_match_ops_spacemit_k3_1 import _spacemit_k3_dialect_1

class _ftt(_ftt_dialect_1): ...
class _spacemit_k3(_spacemit_k3_dialect_1): ...


class DialectNamespaces:
    ftt: type[_ftt]
    spacemit_k3: type[_spacemit_k3]
