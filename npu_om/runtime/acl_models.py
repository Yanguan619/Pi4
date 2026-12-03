"""Minimal ACL runtime for Ascend offline models (.om), numpy I/O only.

Design notes
------------
* No torch / torch_npu dependency: this is the OM path described in
  docs/npu-ada, where the model glue stays on CPU and the accelerator only
  executes the compiled subgraphs.
* Shapes and dtypes are supplied by the caller (``run(inputs, out_specs)``)
  because every graph in this port is exported by us and its contract is
  known; ACL is still asked for the authoritative buffer sizes so a contract
  mismatch fails loudly instead of corrupting memory.
* If another runtime (torch_npu) is used in the same process, wrap calls in
  ``OMSession.sandbox()`` so the ACL context is restored afterwards.
"""

from __future__ import annotations

import contextlib

import numpy as np

try:  # CANN's python bindings
    import acl  # type: ignore
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise ImportError(
        "pyACL not importable. Add CANN's site-packages to PYTHONPATH, e.g.\n"
        "  export PYTHONPATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:$PYTHONPATH"
    ) from exc


ACL_SUCCESS = 0
_MALLOC_HUGE_FIRST = 0
_MEMCPY_HOST_TO_DEVICE = 1
_MEMCPY_DEVICE_TO_HOST = 2


def _code(ret):
    return ret[-1] if isinstance(ret, tuple) else ret


def _check(ret, what):
    code = _code(ret)
    if code != ACL_SUCCESS:
        raise RuntimeError(f"{what} failed, ret={code}")
    return ret[0] if isinstance(ret, tuple) else None


class OMSession:
    """Loads one `.om` and executes it with numpy arrays."""

    _device_ready = False

    def __init__(self, model_path, device_id=0, init_device=True):
        self.model_path = str(model_path)
        self.device_id = device_id
        if init_device:
            self._ensure_device()

        model_id = _check(acl.mdl.load_from_file(self.model_path), "load_from_file")
        self.model_id = int(model_id)
        self.desc = acl.mdl.create_desc()
        _check(acl.mdl.get_desc(self.desc, self.model_id), "get_desc")

        self.input_num = acl.mdl.get_num_inputs(self.desc)
        self.output_num = acl.mdl.get_num_outputs(self.desc)
        self.input_sizes = [
            int(acl.mdl.get_input_size_by_index(self.desc, i)) for i in range(self.input_num)
        ]
        self.output_sizes = [
            int(acl.mdl.get_output_size_by_index(self.desc, i)) for i in range(self.output_num)
        ]
        self.input_names = [
            acl.mdl.get_input_name_by_index(self.desc, i) for i in range(self.input_num)
        ]
        self.output_names = [
            acl.mdl.get_output_name_by_index(self.desc, i) for i in range(self.output_num)
        ]

        self._dev_in = [self._malloc(size) for size in self.input_sizes]
        self._dev_out = [self._malloc(size) for size in self.output_sizes]
        self._in_ds = self._make_dataset(self._dev_in, self.input_sizes)
        self._out_ds = self._make_dataset(self._dev_out, self.output_sizes)

    # ---- device / context ------------------------------------------------
    @classmethod
    def _ensure_device(cls, device_id=0):
        if cls._device_ready:
            return
        _check(acl.init(), "acl.init")
        _check(acl.rt.set_device(device_id), "acl.rt.set_device")
        cls._device_ready = True

    @staticmethod
    def _malloc(size):
        return int(_check(acl.rt.malloc(size, _MALLOC_HUGE_FIRST), "rt.malloc"))

    @staticmethod
    def _make_dataset(pointers, sizes):
        dataset = acl.mdl.create_dataset()
        for pointer, size in zip(pointers, sizes):
            buffer = acl.create_data_buffer(pointer, size)
            _check(acl.mdl.add_dataset_buffer(dataset, buffer), "add_dataset_buffer")
        return dataset

    @contextlib.contextmanager
    def sandbox(self):
        """Restore the surrounding ACL context after this session runs."""
        ctx, ret = acl.rt.get_context()
        try:
            yield self
        finally:
            if ret == ACL_SUCCESS and ctx:
                acl.rt.set_context(ctx)

    # ---- inference -------------------------------------------------------
    def run(self, inputs, out_specs, skip_upload=()):
        """inputs: list[np.ndarray]; out_specs: list[(dtype, shape)].

        ``skip_upload`` lists input indices whose device buffer already holds
        the right bytes (e.g. a feature table reused across output chunks);
        they are counted but not copied again.
        """
        if len(inputs) != self.input_num:
            raise ValueError(
                f"{self.model_path}: expected {self.input_num} inputs "
                f"({self.input_names}), got {len(inputs)}"
            )
        if len(out_specs) != self.output_num:
            raise ValueError(
                f"{self.model_path}: expected {self.output_num} outputs, got {len(out_specs)}"
            )

        for index, (array, size) in enumerate(zip(inputs, self.input_sizes)):
            if index in skip_upload:
                continue
            array = np.ascontiguousarray(array)
            if array.nbytes != size:
                raise ValueError(
                    f"{self.model_path} input {index} ({self.input_names[index]}): "
                    f"{array.dtype}{array.shape} is {array.nbytes} B, graph wants {size} B"
                )
            _check(
                acl.rt.memcpy(
                    self._dev_in[index], size, array.ctypes.data, size,
                    _MEMCPY_HOST_TO_DEVICE,
                ),
                f"memcpy H2D input {index}",
            )

        _check(acl.mdl.execute(self.model_id, self._in_ds, self._out_ds), "mdl.execute")

        outputs = []
        for index, (dtype, shape) in enumerate(out_specs):
            dtype = np.dtype(dtype)
            size = self.output_sizes[index]
            wanted = int(np.prod(shape)) * dtype.itemsize
            if wanted != size:
                raise ValueError(
                    f"{self.model_path} output {index} ({self.output_names[index]}): "
                    f"spec {dtype}{shape} is {wanted} B, graph emits {size} B"
                )
            host = np.empty(shape, dtype=dtype)
            _check(
                acl.rt.memcpy(
                    host.ctypes.data, size, self._dev_out[index], size,
                    _MEMCPY_DEVICE_TO_HOST,
                ),
                f"memcpy D2H output {index}",
            )
            outputs.append(host)
        return outputs

    def release(self):
        for pointer in self._dev_in + self._dev_out:
            acl.rt.free(pointer)
        acl.mdl.destroy_dataset(self._in_ds)
        acl.mdl.destroy_dataset(self._out_ds)
        acl.mdl.destroy_desc(self.desc)
        acl.mdl.unload(self.model_id)


class OMRunner:
    """Small wrapper that keeps device/context handling in one place."""

    def __init__(self, device_id=0):
        self.device_id = device_id
        self.sessions = {}

    def load(self, key, model_path, **kwargs):
        self.sessions[key] = OMSession(model_path, self.device_id, **kwargs)
        return self.sessions[key]

    def __getitem__(self, key):
        return self.sessions[key]

    def close(self):
        for session in self.sessions.values():
            session.release()
        self.sessions.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
