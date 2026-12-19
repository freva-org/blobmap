"""Cross-check against stores written by zarr-python itself.

The rest of the suite uses tests/zarrgen.py, which writes metadata by hand
so that the fixtures do not depend on the library they imitate. That only
works while zarrgen imitates correctly: it once put v3 dimension names in
`attributes`, where zarr-python never does, and the coordinate-detection bug
that hid was invisible to every other test. These tests catch that kind of
drift, the same way jsonschema cross-checks the schema walker.

Skipped when zarr-python 3 is not installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import obstore as obs
import pytest
from obstore.store import LocalStore, MemoryStore

from blobmap import Policy, Trie, partition, read_arrays
from tests.zarrgen import ArraySpec, write_store

zarr = pytest.importorskip("zarr", minversion="3")

NT, NCELL = 64, 12 * 4**3      # hourly, HEALPix zoom 3


def write_real(root: Path, *, sharded: bool) -> None:
    """A small HEALPix-shaped store, written by zarr-python."""
    group = zarr.open_group(str(root / "s.zarr"), mode="w", zarr_format=3)

    def array(name: str, data: np.ndarray, dims: list[str],
              chunks: tuple[int, ...], shards: tuple[int, ...]) -> None:
        arr = group.create_array(name, shape=data.shape, dtype=data.dtype,
                                 chunks=chunks, shards=shards if sharded else None,
                                 dimension_names=dims)
        arr[...] = data

    array("time", np.arange(NT, dtype="i8"), ["time"], (16,), (64,))
    array("cell", np.arange(NCELL, dtype="i8"), ["cell"], (192,), (768,))
    array("tas", np.random.default_rng(0).random((NT, NCELL), dtype="f4"),
          ["time", "cell"], (4, NCELL), (16, NCELL))


@pytest.mark.parametrize("sharded", [True, False])
def test_real_store_coordinates_and_blobs(tmp_path: Path, sharded: bool) -> None:
    write_real(tmp_path, sharded=sharded)
    store = LocalStore(str(tmp_path))
    arrays = {a.path: a for a in read_arrays(store, "s.zarr")}

    assert arrays["time"].is_coordinate and arrays["cell"].is_coordinate
    assert not arrays["tas"].is_coordinate
    tas = arrays["tas"]
    if sharded:
        assert tas.shards == (16, NCELL) and tas.chunks == (4, NCELL)
        assert tas.nobjects == tas.nobjects_seen == NT // 16
    else:
        assert tas.shards is None and tas.nobjects == NT // 4

    manifest = partition("s.zarr", list(arrays.values()),
                         policy=Policy(t_max_bytes=40_000, t_hot_bytes=0))
    trie = Trie()
    trie.add(manifest)
    keys = [e["path"] for batch in obs.list(store, "s.zarr") for e in batch]
    for key in keys:
        res = trie.lookup(key)
        if key.endswith("zarr.json") or "/time/" in key or "/cell/" in key:
            assert not res.archivable, key
        else:
            assert res.archivable, key


def test_zarrgen_puts_dimension_names_where_zarr_python_does(tmp_path: Path) -> None:
    """If this fails, zarrgen has drifted from real v3 metadata."""
    write_real(tmp_path, sharded=True)
    real = json.loads((tmp_path / "s.zarr" / "tas" / "zarr.json").read_text())

    fake_store = MemoryStore()
    write_store(fake_store, "s", [ArraySpec("tas", (NT, NCELL), (16, NCELL),
                                            inner_chunks=(4, NCELL),
                                            dimensions=["time", "cell"])])
    fake = json.loads(bytes(obs.get(fake_store, "s/tas/zarr.json").bytes()))

    assert fake["dimension_names"] == real["dimension_names"]
    assert "_ARRAY_DIMENSIONS" not in real.get("attributes", {})
    assert "_ARRAY_DIMENSIONS" not in fake["attributes"]
    real_shard = real["codecs"][0]
    fake_shard = fake["codecs"][0]
    assert real_shard["name"] == fake_shard["name"] == "sharding_indexed"
    assert real_shard["configuration"]["chunk_shape"] == \
        fake_shard["configuration"]["chunk_shape"]
