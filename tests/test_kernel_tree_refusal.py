"""A refused include tree stays a compiler fallback without repeated scans."""
import pytest
from gpuwm.kernel_dependencies import include_tree_dependencies


def test_refused_tree_is_scanned_once_and_stays_refused(tmp_path, monkeypatch):
    root = tmp_path / 'include'; root.mkdir()
    # A COMPUTED include naming a file outside the roots is what is refused. A literal quoted
    # one ('#include "../outside.h"') is bound by its bytes since d5dc758cf8 (TEMPO's headers
    # include ../glibc_flt64.cuh), so this fixture used to raise nothing and the test failed.
    (root / 'escape.h').write_text('#define OUTSIDE "../outside.h"\n#include OUTSIDE\n')
    (tmp_path / 'outside.h').write_text('int outside;\n')
    scans = []
    from gpuwm import kernel_dependencies
    original = kernel_dependencies._tree_rows
    def counted(folder, *rest):
        scans.append(folder)
        return original(folder, *rest)
    monkeypatch.setattr(kernel_dependencies, '_tree_rows', counted)
    snapshots = {}
    for _ in range(3):
        with pytest.raises(ValueError, match='escape include roots'):
            include_tree_dependencies(['-I' + str(root)], snapshots)
    assert scans == [root]
    # A different allowed-root set must be evaluated independently.
    assert len(include_tree_dependencies(['-I' + str(root), '-I' + str(tmp_path)], snapshots)) == 2
    # A fresh compiler session sees repaired contents, not a durable refusal.
    (root / 'escape.h').write_text('int local;\n')
    assert include_tree_dependencies(['-I' + str(root)], {})
