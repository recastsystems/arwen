"""The spectral bin scheme's program is built once and kept on disk (it was built again in every run: 167 s)."""
import re

import pytest

from gpuwm.core import fast_sbm_cuda as sbm
from gpuwm.core.fast_sbm_condense import ROUND
from gpuwm.nvrtc_ptx_cache import _external_dependencies

LAUNCHED = {"fsbm_grid_fields_f32", "fsbm_prepare_columns_f32", "fsbm_columns_f32"}
#: Outside strict numerics the walk over whole columns is cut into parts (kernels/fast_sbm_cells.cuh).
PARTS = {"fsbm_fixed_f32", "fsbm_fields_f32", "fsbm_entry_f32", "fsbm_forcing_f32", "fsbm_growth_tables_f32", "fsbm_growth_open_f32", *ROUND, "fsbm_collide_key_f32", "fsbm_collide_f32", "fsbm_collide_sure_f32", "fsbm_finish_f32", "fsbm_finish_open_f32",
         "fsbm_fall_f32", "fsbm_sums_f32", "fsbm_ground_f32"}


@pytest.mark.parametrize("oracle", [False, True])
def test_the_program_text_stands_alone_so_the_store_keeps_it(oracle):
    assert not _external_dependencies(sbm.module_source(oracle), sbm.CUDA_OPTIONS)


def test_the_old_way_of_reading_the_headers_is_not_kept():
    source = (sbm.KERNEL_DIR / "fast_sbm.cu").read_text(encoding="utf-8")
    assert _external_dependencies(source, sbm.CUDA_OPTIONS)
    assert _external_dependencies(sbm.module_source(), (*sbm.CUDA_OPTIONS, f"-I{sbm.KERNEL_DIR}"))


def test_every_header_is_written_out_once_and_unchanged():
    from gpuwm.core.pass_bound import bounded
    text = sbm.module_source(oracle=True)
    source = (sbm.KERNEL_DIR / "fast_sbm.cu").read_text(encoding="utf-8")
    names = re.findall(r'^#include "([^"]+)"$', source, re.MULTILINE)
    assert "fast_sbm_core.cuh" in names or "fast_sbm_driver.cuh" in names
    for name in names:
        header = (sbm.KERNEL_DIR / name).read_text(encoding="utf-8")
        for form in (header, bounded(header)):
            for line in sbm._HOST_INCLUDES:
                form = form.replace(line, "")
            form = re.sub(r"^#pragma once[^\n]*$", "", form, flags=re.MULTILINE).strip()
            if '#include "' not in form and text.count(form) == 1:
                break
        else:
            parts = re.split(r'^#include "[^"]+"[^\n]*$', form, flags=re.MULTILINE)
            assert all(text.count(part.strip()) == 1 for part in parts if part.strip()), name


@pytest.mark.parametrize("parts", [False, True])
def test_the_forecast_program_has_the_launched_entries_only(monkeypatch, parts):
    monkeypatch.setattr(sbm, "by_cells", lambda: parts)
    entries = lambda text: set(re.findall(r'^extern "C" __global__ (?:__maxnreg__\(\d+\) )?void (\w+)\(', text, re.MULTILINE))
    whole, kept = sbm.module_source(oracle=True), sbm.module_source()
    launched = LAUNCHED - {"fsbm_columns_f32", "fsbm_prepare_columns_f32"} | PARTS if parts else LAUNCHED
    short = {"fsbm_short_fill_f32", "fsbm_collide_short_f32", "fsbm_collide_left_f32"} if sbm.in_32_bits() else set()
    assert entries(kept) == launched | short and len(entries(whole)) == 10
    for name in launched - PARTS:      # what is launched keeps its text
        body = re.search(r'^extern "C" __global__ void ' + name + r'\(.*?^\}\n', whole, re.S | re.M)[0]
        assert body in kept


def test_a_second_start_reads_the_program_from_disk(tmp_path, monkeypatch):
    from gpuwm import nvrtc_ptx_cache as cache

    class Compiler:
        built = 0

        def get_cache_dir(self):
            return str(tmp_path)

        def compile_using_nvrtc(self, source, options, arch, filename, **kwargs):
            Compiler.built += 1
            return b"image", None

    monkeypatch.setattr(cache, "_compiler_runtime", lambda: (None, Compiler()))
    monkeypatch.setattr(cache, "_cache_identity", lambda cupy, owner, source, options, arch, filename:
                        {"source": source, "options": list(options), "filename": filename})
    monkeypatch.setattr("gpuwm.local_gpu.no_local_gpu", lambda: False)
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    cache.cache_events(clear=True)
    for _ in range(2):
        cache.compile_using_nvrtc(sbm.module_source(), sbm.CUDA_OPTIONS, None, "fast_sbm.cu")
    assert Compiler.built == 1 and [e["status"] for e in cache.cache_events()] == ["miss", "hit"]
