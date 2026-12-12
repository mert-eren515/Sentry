"""gpu.enable() with stand-in torch and onnxruntime modules.

The real libraries are swapped out so the test controls which platform
features exist, e.g. that os.add_dll_directory is Windows-only.
"""
import os
import sys
from types import ModuleType

import pytest

from sentry import gpu


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    torch = ModuleType("torch")
    (tmp_path / "torch" / "lib").mkdir(parents=True)
    torch.__file__ = str(tmp_path / "torch" / "__init__.py")

    ort = ModuleType("onnxruntime")
    ort.preloaded = []
    ort.preload_dlls = lambda: ort.preloaded.append(True)
    ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return tmp_path / "torch" / "lib", ort


def test_windows_adds_the_torch_dll_folder(fakes, monkeypatch):
    lib, ort = fakes
    added = []
    monkeypatch.setattr(os, "add_dll_directory", added.append, raising=False)
    providers = gpu.enable()
    assert added == [str(lib)]
    assert ort.preloaded == [True]
    assert "CUDAExecutionProvider" in providers


def test_platforms_without_dll_directories_do_not_crash(fakes, monkeypatch):
    # Linux and macOS have no os.add_dll_directory; the loader finds CUDA
    # libraries by other means there.
    monkeypatch.delattr(os, "add_dll_directory", raising=False)
    assert "CUDAExecutionProvider" in gpu.enable()


def test_without_torch_it_still_runs(fakes, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)   # import torch -> ImportError
    added = []
    monkeypatch.setattr(os, "add_dll_directory", added.append, raising=False)
    gpu.enable()
    assert added == []


def test_warns_when_cuda_is_missing(fakes, monkeypatch, capsys):
    _, ort = fakes
    ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    monkeypatch.setattr(os, "add_dll_directory", lambda path: None, raising=False)
    gpu.enable()
    assert "CUDA not available" in capsys.readouterr().out
