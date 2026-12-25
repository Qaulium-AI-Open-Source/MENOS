"""Regression tests for zero-copy statevector export from menos._core.Result."""

from __future__ import annotations

import gc
import math
import os
import sys

import numpy as np
import psutil
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from menos._core import Backend, Circuit, Opcode, RunOptions
from menos._core import run as menos_run


def _make_non_clifford_ghz(num_qubits: int, theta: float = 0.7) -> Circuit:
    c = Circuit(num_qubits, 0)
    c.append(Opcode.RY, [0], [theta])
    for i in range(num_qubits - 1):
        c.append(Opcode.CX, [i, i + 1], [])
    return c


def _sv_options() -> RunOptions:
    opts = RunOptions()
    opts.shots = 0
    opts.want_statevector = True
    opts.backend = Backend.Cpu
    opts.seed = 42
    return opts


def test_statevector_is_none_when_not_requested():
    c = Circuit(4, 1)
    c.append(Opcode.RY, [0], [0.7])
    c.append_measure(0, 0)
    opts = RunOptions()
    opts.shots = 16
    opts.want_statevector = False
    opts.seed = 42
    res = menos_run(c, opts)
    assert res.statevector is None


def test_zero_copy_repeated_access_and_owner():
    res = menos_run(_make_non_clifford_ghz(12), _sv_options())
    base_refcount = sys.getrefcount(res)

    sv1 = res.statevector
    sv2 = res.statevector

    assert sv1 is not None and sv2 is not None
    assert sv1.dtype == np.complex128
    assert sv1.shape == (1 << 12,)
    assert sv1.base is not None
    assert sys.getrefcount(res) >= base_refcount + 2
    assert np.shares_memory(sv1, sv2)
    assert sv1.__array_interface__["data"][0] == sv2.__array_interface__["data"][0]

    del sv1, sv2
    gc.collect()
    assert sys.getrefcount(res) == base_refcount


def test_numpy_array_survives_result_deletion():
    res = menos_run(_make_non_clifford_ghz(12, theta=0.7), _sv_options())
    sv = res.statevector
    expected_0 = math.cos(0.35)
    expected_last = math.sin(0.35)

    del res
    gc.collect()

    assert math.isclose(abs(sv[0] - expected_0), 0.0, abs_tol=1e-12)
    assert math.isclose(abs(sv[-1] - expected_last), 0.0, abs_tol=1e-12)

    del sv
    gc.collect()


def test_numpy_view_keeps_native_buffer_alive():
    res = menos_run(_make_non_clifford_ghz(10, theta=0.7), _sv_options())
    sv = res.statevector
    view = sv[::2]

    del sv
    del res
    gc.collect()

    assert math.isclose(abs(view[0] - math.cos(0.35)), 0.0, abs_tol=1e-12)

    del view
    gc.collect()


def test_statevector_is_readonly_and_copy_is_writable():
    res = menos_run(_make_non_clifford_ghz(8), _sv_options())
    sv = res.statevector
    assert sv.flags.writeable is False

    with pytest.raises(ValueError, match="read-only"):
        sv[0] = 0.0

    writable = sv.copy()
    assert writable.flags.writeable is True
    assert not np.shares_memory(sv, writable)
    orig = sv[0]
    writable[0] = 123.0 + 456.0j
    assert sv[0] == orig


def test_zero_copy_avoids_duplicate_rss_allocation():
    # 22 qubits = 64 MiB statevector: zero-copy export must not allocate a
    # second 64 MiB buffer on the Python side.
    proc = psutil.Process(os.getpid())
    c = _make_non_clifford_ghz(22)
    opts = _sv_options()

    res = menos_run(c, opts)
    gc.collect()
    rss_before = proc.memory_info().wset
    sv = res.statevector
    rss_after = proc.memory_info().wset

    assert sv.shape == (1 << 22,)
    assert rss_after - rss_before < 8 * 1024 * 1024

    del sv, res
    gc.collect()


def test_no_memory_leak_across_repeated_runs():
    proc = psutil.Process(os.getpid())
    c = _make_non_clifford_ghz(18)  # 4 MiB per run
    opts = _sv_options()

    # Warmup
    for _ in range(3):
        r = menos_run(c, opts)
        _ = r.statevector[0]
        del r
    gc.collect()
    rss_start = proc.memory_info().wset

    for _ in range(15):
        r = menos_run(c, opts)
        sv = r.statevector
        _ = sv[-1]
        del sv, r
    gc.collect()
    rss_end = proc.memory_info().wset

    # 15 * 4 MiB = 60 MiB if leaked; allow small allocator jitter (< 16 MiB).
    assert rss_end - rss_start < 16 * 1024 * 1024


def test_factorized_statevector_zero_copy_and_accuracy():
    # Two disconnected qubit pairs -> Factorized strategy -> recombined statevector
    qc = QuantumCircuit(4)
    qc.ry(0.4, 0)
    qc.cx(0, 1)
    qc.rx(0.9, 2)
    qc.cx(2, 3)

    c = Circuit(4, 0)
    c.append(Opcode.RY, [0], [0.4])
    c.append(Opcode.CX, [0, 1], [])
    c.append(Opcode.RX, [2], [0.9])
    c.append(Opcode.CX, [2, 3], [])

    res = menos_run(c, _sv_options())
    base_refcount = sys.getrefcount(res)
    sv = res.statevector
    assert sv.base is not None
    assert sys.getrefcount(res) >= base_refcount + 1
    assert sv.flags.writeable is False
    expected = Statevector(qc).data
    assert np.allclose(sv, expected, atol=1e-12, rtol=0)


def test_qiskit_backend_get_statevector_backward_compatible(backend):
    qc = QuantumCircuit(5)
    qc.h(0)
    qc.ry(0.5, 1)
    for i in range(4):
        qc.cx(i, i + 1)

    qiskit_res = backend.run(qc, shots=0, want_statevector=True).result()
    actual = np.asarray(qiskit_res.get_statevector(qc))
    expected = Statevector(qc).data
    assert np.allclose(actual, expected, atol=1e-12, rtol=0)
