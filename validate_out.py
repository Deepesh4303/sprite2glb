import json, pathlib, struct, numpy as np
out = pathlib.Path(r"D:\DBZ Recomp\sprite2glb\out")
for name in ["kid_buu_voxel", "trunks_base_voxel", "fat_buu_voxel"]:
    p = out / f"{name}_animated.glb"
    d = p.read_bytes()
    magic, ver, total = struct.unpack_from("<4sII", d, 0)
    jlen, _ = struct.unpack_from("<II", d, 12)
    j = json.loads(d[20 : 20 + jlen])
    blen, _ = struct.unpack_from("<II", d, 20 + jlen)
    buf = d[28 + jlen : 28 + jlen + blen]
    def rd(ai):
        acc = j["accessors"][ai]
        bv = j["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        return np.frombuffer(buf, dtype=dt, count=acc["count"] * nc, offset=off).reshape(acc["count"], nc)
    nan_inf = sum(1 for ai, a in enumerate(j["accessors"]) if a["componentType"] == 5126 and not np.all(np.isfinite(rd(ai))))
    bad_q = sum(1 for an in j["animations"] for s in an["samplers"] if rd(s["output"]).shape[1] == 4 and np.any(np.abs(np.linalg.norm(rd(s["output"]), axis=1) - 1.0) > 1e-2))
    bad_w = sum(1 for m in j["meshes"] for pr in m["primitives"] if np.any(np.abs(rd(pr["attributes"]["WEIGHTS_0"]).sum(axis=1) - 1.0) > 1e-3))
    ext_uri = [im.get("uri") for im in j["images"] if im.get("uri")]
    print(f"{name:18s} bytes={len(d):>9,} size_ok={total==len(d)} bin_ok={blen==j['buffers'][0]['byteLength']} anims={len(j['animations'])} joints={len(j['skins'][0]['joints'])} nan_inf={nan_inf} bad_q={bad_q} bad_w={bad_w} ext={ext_uri}")
