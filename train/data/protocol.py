"""Simplified data transfer protocol for single-GPU RL training.

Provides DataProto: a dataclass wrapping a TensorDict (batch tensors),
numpy arrays (non_tensor_batch), and a dict (meta_info).
"""

import copy
import io
import logging
import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import tensordict
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader

__all__ = ["DataProto", "DataProtoItem", "pad_dataproto_to_divisor", "unpad_dataproto"]

with __import__("contextlib").suppress(Exception):
    tensordict.set_lazy_legacy(False).set()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_padding_size_key = "_padding_size_key_x123d"


def _union_two_dict(dict1: dict, dict2: dict) -> dict:
    for key, val in dict2.items():
        if key in dict1:
            assert dict2[key] == dict1[key], f"{key} in meta_dict1 and meta_dict2 are not the same object"
        dict1[key] = val
    return dict1


def _union_tensor_dict(td1: TensorDict, td2: TensorDict) -> TensorDict:
    assert td1.batch_size == td2.batch_size, f"Batch size mismatch: {td1.batch_size} vs {td2.batch_size}"
    for key in td2.keys():
        if key not in td1.keys():
            td1[key] = td2[key]
        else:
            assert td1[key].equal(td2[key]), f"{key} in tensor_dict1 and tensor_dict2 are not the same"
    return td1


def _union_numpy_dict(d1: dict[str, np.ndarray], d2: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    for key, val in d2.items():
        if key in d1:
            assert isinstance(d1[key], np.ndarray) and isinstance(val, np.ndarray)
            assert pd.DataFrame(val).equals(pd.DataFrame(d1[key])), f"{key} mismatch"
        d1[key] = val
    return d1


def _list_of_dict_to_dict_of_list(list_of_dict: list[dict]) -> dict:
    if not list_of_dict:
        return {}
    keys = list_of_dict[0].keys()
    output = {key: [] for key in keys}
    for data in list_of_dict:
        for key, item in data.items():
            output[key].append(item)
    return output


def pad_dataproto_to_divisor(data: "DataProto", size_divisor: int):
    """Pad a DataProto so its length is divisible by *size_divisor*."""
    assert isinstance(data, DataProto)
    if len(data) % size_divisor != 0:
        pad_size = size_divisor - len(data) % size_divisor
        padding_protos = []
        remaining = pad_size
        while remaining > 0:
            take = min(remaining, len(data))
            padding_protos.append(data[:take])
            remaining -= take
        data_padded = DataProto.concat([data] + padding_protos)
    else:
        pad_size = 0
        data_padded = data
    return data_padded, pad_size


def unpad_dataproto(data: "DataProto", pad_size: int):
    if pad_size != 0:
        data = data[:-pad_size]
    return data


# ---------------------------------------------------------------------------
# DataProtoItem
# ---------------------------------------------------------------------------

@dataclass
class DataProtoItem:
    batch: TensorDict = None
    non_tensor_batch: Dict = field(default_factory=dict)
    meta_info: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# DataProto
# ---------------------------------------------------------------------------

@dataclass
class DataProto:
    """Standard data container for RL training.

    - ``batch``: a :class:`TensorDict` of tensors sharing the same batch dim.
    - ``non_tensor_batch``: a dict of :class:`numpy.ndarray` (object arrays).
    - ``meta_info``: arbitrary metadata dict.
    """

    batch: TensorDict = None
    non_tensor_batch: Dict = field(default_factory=dict)
    meta_info: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.check_consistency()

    # -- len / getitem -------------------------------------------------------

    def __len__(self):
        if self.batch is not None:
            return self.batch.batch_size[0]
        if self.non_tensor_batch:
            return next(iter(self.non_tensor_batch.values())).shape[0]
        return 0

    def __getitem__(self, item):
        if isinstance(item, slice):
            return self.slice(item.start, item.stop, item.step)
        if isinstance(item, (list, np.ndarray, torch.Tensor)):
            return self.select_idxs(item)
        if isinstance(item, (int, np.integer)):
            tensor_data = self.batch[item] if self.batch is not None else None
            non_tensor_data = {k: v[item] for k, v in self.non_tensor_batch.items()}
            return DataProtoItem(batch=tensor_data, non_tensor_batch=non_tensor_data, meta_info=self.meta_info)
        raise TypeError(f"Indexing with {type(item)} is not supported")

    # -- pickling (efficient TensorDict serialisation) -----------------------

    def __getstate__(self):
        buf = io.BytesIO()
        if self.batch is not None:
            td = self.batch.contiguous()
            try:
                td = td.consolidate()
            except Exception:
                pass
            torch.save(td, buf)
        return buf.getvalue(), self.non_tensor_batch, self.meta_info

    def __setstate__(self, state):
        buf_bytes, non_tensor_batch, meta_info = state
        if buf_bytes:
            self.batch = torch.load(io.BytesIO(buf_bytes), weights_only=False, map_location="cpu")
        else:
            self.batch = None
        self.non_tensor_batch = non_tensor_batch
        self.meta_info = meta_info

    # -- disk I/O ------------------------------------------------------------

    def save_to_disk(self, filepath: str):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load_from_disk(filepath: str) -> "DataProto":
        with open(filepath, "rb") as f:
            return pickle.load(f)

    # -- consistency ---------------------------------------------------------

    def check_consistency(self):
        if self.batch is not None:
            assert len(self.batch.batch_size) == 1, "only support num_batch_dims=1"
        if self.non_tensor_batch:
            for key, val in self.non_tensor_batch.items():
                assert isinstance(val, np.ndarray), f"{key} must be np.ndarray, got {type(val)}"
        if self.batch is not None and self.non_tensor_batch:
            bsz = self.batch.batch_size[0]
            for key, val in self.non_tensor_batch.items():
                assert val.shape[0] == bsz, f"{key} length {val.shape[0]} != batch_size {bsz}"

    # -- factory methods -----------------------------------------------------

    @classmethod
    def from_single_dict(cls, data: Dict[str, Union[torch.Tensor, np.ndarray]], meta_info=None):
        tensors, non_tensors = {}, {}
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key] = val
            elif isinstance(val, np.ndarray):
                non_tensors[key] = val
            else:
                raise ValueError(f"Unsupported type {type(val)} for key {key}")
        return cls.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta_info)

    @classmethod
    def from_dict(
        cls,
        tensors: Optional[Dict[str, torch.Tensor]] = None,
        non_tensors=None,
        meta_info=None,
        num_batch_dims=1,
    ):
        assert num_batch_dims > 0
        if non_tensors is not None:
            assert num_batch_dims == 1
        tensors = tensors or {}
        meta_info = meta_info or {}
        non_tensors = non_tensors or {}

        batch_size = None
        for key, tensor in tensors.items():
            if batch_size is None:
                batch_size = tensor.shape[:num_batch_dims]
            else:
                assert tensor.shape[:num_batch_dims] == batch_size, f"Batch dim mismatch on key {key}"

        for key, val in non_tensors.items():
            if not isinstance(val, np.ndarray):
                non_tensors[key] = np.array(val, dtype=object)

        td = TensorDict(source=tensors, batch_size=batch_size) if tensors else None
        return cls(batch=td, non_tensor_batch=non_tensors, meta_info=meta_info)

    # -- device transfer -----------------------------------------------------

    def to(self, device) -> "DataProto":
        if self.batch is not None:
            self.batch = self.batch.to(device)
        return self

    # -- select / pop / rename -----------------------------------------------

    def select(self, batch_keys=None, non_tensor_batch_keys=None, meta_info_keys=None, deepcopy=False) -> "DataProto":
        sub_batch = self.batch.select(*batch_keys) if batch_keys is not None else self.batch
        non_tensor_batch = (
            {k: v for k, v in self.non_tensor_batch.items() if k in non_tensor_batch_keys}
            if non_tensor_batch_keys is not None
            else self.non_tensor_batch
        )
        sub_meta = (
            {k: v for k, v in self.meta_info.items() if k in meta_info_keys}
            if meta_info_keys is not None
            else self.meta_info
        )
        if deepcopy:
            non_tensor_batch = copy.deepcopy(non_tensor_batch)
            sub_meta = copy.deepcopy(sub_meta)
        return type(self)(batch=sub_batch, non_tensor_batch=non_tensor_batch, meta_info=sub_meta)

    def select_idxs(self, idxs):
        if isinstance(idxs, list):
            idxs = torch.tensor(idxs, dtype=torch.int32)
        if isinstance(idxs, np.ndarray):
            idxs_np, idxs_torch = idxs, torch.from_numpy(idxs)
        else:
            idxs_torch, idxs_np = idxs, idxs.detach().cpu().numpy()

        batch_size = int(idxs_np.sum()) if idxs_np.dtype == bool else idxs_np.shape[0]
        selected_batch = None
        if self.batch is not None:
            selected_batch = TensorDict(
                source={k: t[idxs_torch] for k, t in self.batch.items()},
                batch_size=(batch_size,),
                device=self.batch.device,
            )
        selected_non = {k: v[idxs_np] for k, v in self.non_tensor_batch.items()}
        return type(self)(batch=selected_batch, non_tensor_batch=selected_non, meta_info=self.meta_info)

    def slice(self, start=None, end=None, step=None):
        s = slice(start, end, step)
        sliced_batch = self.batch[s] if self.batch is not None else None
        sliced_non = {k: v[s] for k, v in self.non_tensor_batch.items()}
        return type(self)(batch=sliced_batch, non_tensor_batch=sliced_non, meta_info=self.meta_info)

    def pop(self, batch_keys=None, non_tensor_batch_keys=None, meta_info_keys=None) -> "DataProto":
        batch_keys = batch_keys or []
        non_tensor_batch_keys = non_tensor_batch_keys or []
        meta_info_keys = meta_info_keys or []
        tensors = {k: self.batch.pop(k) for k in batch_keys}
        non_tensors = {k: self.non_tensor_batch.pop(k) for k in non_tensor_batch_keys}
        meta = {k: self.meta_info.pop(k) for k in meta_info_keys}
        return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta)

    def rename(self, old_keys=None, new_keys=None) -> "DataProto":
        if isinstance(old_keys, str):
            old_keys = [old_keys]
        if isinstance(new_keys, str):
            new_keys = [new_keys]
        assert len(old_keys) == len(new_keys)
        self.batch.rename_key_(tuple(old_keys), tuple(new_keys))
        return self

    # -- concat / chunk / repeat ---------------------------------------------

    @staticmethod
    def concat(data: List["DataProto"]) -> "DataProto":
        batch_lst = [d.batch for d in data]
        new_batch = torch.cat(batch_lst, dim=0) if batch_lst[0] is not None else None
        non_tensor = _list_of_dict_to_dict_of_list([d.non_tensor_batch for d in data])
        for key, val in non_tensor.items():
            non_tensor[key] = np.concatenate(val, axis=0)
        cls = type(data[0]) if data else DataProto
        return cls(batch=new_batch, non_tensor_batch=non_tensor, meta_info=data[0].meta_info)

    def chunk(self, chunks: int) -> List["DataProto"]:
        assert len(self) % chunks == 0, f"len {len(self)} not divisible by {chunks}"
        if self.batch is not None:
            batch_lst = self.batch.chunk(chunks=chunks, dim=0)
            bsz_arr = np.array([b.batch_size[0] for b in batch_lst])
            cum = np.cumsum(bsz_arr)[:-1]
        else:
            batch_lst = [None] * chunks
            cum = None

        non_lst = [{} for _ in range(chunks)]
        for key, val in self.non_tensor_batch.items():
            parts = np.array_split(val, cum.tolist() if cum is not None else chunks)
            for i in range(chunks):
                non_lst[i][key] = parts[i]

        return [type(self)(batch=batch_lst[i], non_tensor_batch=non_lst[i], meta_info=self.meta_info) for i in range(chunks)]

    def repeat(self, repeat_times=2, interleave=True):
        if self.batch is not None:
            if interleave:
                rep = {k: t.repeat_interleave(repeat_times, dim=0) for k, t in self.batch.items()}
            else:
                rep = {k: t.unsqueeze(0).expand(repeat_times, *t.shape).reshape(-1, *t.shape[1:]) for k, t in self.batch.items()}
            rep_batch = TensorDict(source=rep, batch_size=(self.batch.batch_size[0] * repeat_times,))
        else:
            rep_batch = None

        rep_non = {}
        for key, val in self.non_tensor_batch.items():
            rep_non[key] = np.repeat(val, repeat_times, axis=0) if interleave else np.tile(val, (repeat_times,) + (1,) * (val.ndim - 1))
        return type(self)(batch=rep_batch, non_tensor_batch=rep_non, meta_info=self.meta_info)

    def sample_level_repeat(self, repeat_times):
        if isinstance(repeat_times, (tuple, list)):
            repeat_times = list(repeat_times)
        elif isinstance(repeat_times, (torch.Tensor, np.ndarray)):
            repeat_times = repeat_times.tolist()
        repeat_times_t = torch.tensor(repeat_times)

        if self.batch is not None:
            rep = {k: t.repeat_interleave(repeat_times_t, dim=0) for k, t in self.batch.items()}
            rep_batch = TensorDict(source=rep, batch_size=(repeat_times_t.sum().item(),), device=self.batch.device)
        else:
            rep_batch = None
        rep_non = {k: np.repeat(v, repeat_times_t.numpy(), axis=0) for k, v in self.non_tensor_batch.items()}
        return type(self)(batch=rep_batch, non_tensor_batch=rep_non, meta_info=self.meta_info)

    # -- union ---------------------------------------------------------------

    def union(self, other: "DataProto") -> "DataProto":
        self.batch = _union_tensor_dict(self.batch, other.batch)
        self.non_tensor_batch = _union_numpy_dict(self.non_tensor_batch, other.non_tensor_batch)
        self.meta_info = _union_two_dict(self.meta_info, other.meta_info)
        return self

    # -- iterator ------------------------------------------------------------

    def make_iterator(self, mini_batch_size, epochs, seed=None, dataloader_kwargs=None):
        assert self.batch.batch_size[0] % mini_batch_size == 0
        dataloader_kwargs = dataloader_kwargs or {}
        generator = torch.Generator().manual_seed(seed) if seed is not None else None

        def _collate(x: list[DataProtoItem]):
            batch = torch.stack([d.batch for d in x]).contiguous()
            non = _list_of_dict_to_dict_of_list([d.non_tensor_batch for d in x])
            for key, val in non.items():
                non[key] = np.array(val, dtype=object)
            return DataProto(batch=batch, non_tensor_batch=non)

        loader = DataLoader(dataset=self, batch_size=mini_batch_size, collate_fn=_collate, generator=generator, **dataloader_kwargs)

        def _gen():
            for _ in range(epochs):
                for d in loader:
                    d.meta_info = self.meta_info
                    yield d

        return iter(_gen())

    # -- reorder -------------------------------------------------------------

    def reorder(self, indices):
        indices_np = indices.detach().numpy()
        self.batch = self.batch[indices]
        self.non_tensor_batch = {k: v[indices_np] for k, v in self.non_tensor_batch.items()}

    # -- fold / unfold (for grouped tensors) ---------------------------------

    def fold_batch_dim(self, new_batch_size):
        batch_size = self.batch.batch_size[0]
        assert batch_size % new_batch_size == 0
        tensor = self.batch.view(new_batch_size, -1)
        tensor.auto_batch_size_(batch_dims=1)
        non = {k: np.reshape(v, (new_batch_size, -1, *v.shape[1:])) for k, v in self.non_tensor_batch.items()}
        return type(self)(batch=tensor, non_tensor_batch=non, meta_info=self.meta_info)

    def unfold_batch_dim(self, batch_dims=2):
        tensor = self.batch
        tensor.auto_batch_size_(batch_dims=batch_dims)
        tensor = tensor.view(-1)
        bsz = tensor.batch_size[0]
        non = {k: np.reshape(v, (bsz, *v.shape[batch_dims:])) for k, v in self.non_tensor_batch.items()}
        return type(self)(batch=tensor, non_tensor_batch=non, meta_info=self.meta_info)
