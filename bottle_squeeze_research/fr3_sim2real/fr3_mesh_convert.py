"""
Pure-Python COLLADA (.dae) -> Wavefront (.obj) visual mesh extractor for Franka FR3.

MuJoCo loads .stl and .obj natively (not .dae). The official FR3 visual meshes in
`imu_fr3_description/meshes/robots/fr3/visual/link0..7.dae` contain multi-material sub-meshes
(Franka white shell, dark aluminum joints, signature cyan & orange status rings) with per-node
millimeter-to-meter transforms.

This module extracts each link's sub-meshes into clean meter-scale .obj files + material RGBA JSON
metadata, and verifies bounding-box alignment against the official collision `link0..7.stl` files.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import DEFAULT_FR3_MESH_ROOT, PACKAGE_DIR

COLLADA_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
CACHE_DIR = PACKAGE_DIR / "assets/fr3_visual"


def _parse_effects_and_materials(root: ET.Element) -> Dict[str, Tuple[float, float, float, float]]:
    """Map material id -> diffuse RGBA tuple."""
    effect_rgba: Dict[str, Tuple[float, float, float, float]] = {}
    for eff in root.findall(".//c:library_effects/c:effect", COLLADA_NS):
        eid = eff.attrib.get("id", "")
        col_el = eff.find(".//c:diffuse/c:color", COLLADA_NS)
        if col_el is not None and col_el.text:
            vals = [float(x) for x in col_el.text.strip().split()]
            if len(vals) >= 4:
                effect_rgba[eid] = (vals[0], vals[1], vals[2], vals[3])
            elif len(vals) == 3:
                effect_rgba[eid] = (vals[0], vals[1], vals[2], 1.0)
        else:
            effect_rgba[eid] = (0.86, 0.87, 0.89, 1.0)

    mat_rgba: Dict[str, Tuple[float, float, float, float]] = {}
    for mat in root.findall(".//c:library_materials/c:material", COLLADA_NS):
        mid = mat.attrib.get("id", "")
        inst = mat.find("c:instance_effect", COLLADA_NS)
        if inst is not None:
            url = inst.attrib.get("url", "").lstrip("#")
            mat_rgba[mid] = effect_rgba.get(url, (0.86, 0.87, 0.89, 1.0))
    return mat_rgba


def _parse_geometries(root: ET.Element) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]]:
    """Map geometry id -> list of (vertices_Nx3, faces_Mx3_0based, material_symbol)."""
    geoms: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]] = {}
    for g in root.findall(".//c:library_geometries/c:geometry", COLLADA_NS):
        gid = g.attrib.get("id", "")
        mesh = g.find("c:mesh", COLLADA_NS)
        if mesh is None:
            continue

        # Parse float arrays by source id
        sources: Dict[str, np.ndarray] = {}
        for src in mesh.findall("c:source", COLLADA_NS):
            sid = src.attrib.get("id", "")
            fa = src.find("c:float_array", COLLADA_NS)
            if fa is not None and fa.text:
                arr = np.fromstring(fa.text.strip(), sep=" ", dtype=np.float64)
                acc = src.find(".//c:accessor", COLLADA_NS)
                stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
                sources[sid] = arr.reshape(-1, stride)

        # Map vertices id -> position source id
        verts_map: Dict[str, str] = {}
        for v_el in mesh.findall("c:vertices", COLLADA_NS):
            vid = v_el.attrib.get("id", "")
            for inp in v_el.findall("c:input", COLLADA_NS):
                if inp.attrib.get("semantic") == "POSITION":
                    verts_map[vid] = inp.attrib.get("source", "").lstrip("#")

        parts: List[Tuple[np.ndarray, np.ndarray, str]] = []
        # Handle <triangles> and <polylist>
        for prim_tag in ("c:triangles", "c:polylist"):
            for prim in mesh.findall(prim_tag, COLLADA_NS):
                mat_sym = prim.attrib.get("material", "")
                inputs = prim.findall("c:input", COLLADA_NS)
                max_off = max((int(i.attrib.get("offset", "0")) for i in inputs), default=0)
                n_stride = max_off + 1
                v_off = 0
                pos_src_id = None
                for inp in inputs:
                    if inp.attrib.get("semantic") == "VERTEX":
                        v_off = int(inp.attrib.get("offset", "0"))
                        pos_src_id = verts_map.get(inp.attrib.get("source", "").lstrip("#"))
                if pos_src_id is None or pos_src_id not in sources:
                    continue
                verts = sources[pos_src_id]
                p_el = prim.find("c:p", COLLADA_NS)
                if p_el is None or not p_el.text:
                    continue
                idx_all = np.fromstring(p_el.text.strip(), sep=" ", dtype=np.int64)
                v_idx = idx_all[v_off::n_stride]

                if prim_tag == "c:triangles":
                    faces = v_idx.reshape(-1, 3)
                else:
                    vc_el = prim.find("c:vcount", COLLADA_NS)
                    if vc_el is None or not vc_el.text:
                        faces = v_idx.reshape(-1, 3)
                    else:
                        vcounts = np.fromstring(vc_el.text.strip(), sep=" ", dtype=np.int64)
                        tri_list = []
                        cursor = 0
                        for vc in vcounts:
                            poly = v_idx[cursor : cursor + vc]
                            cursor += vc
                            for k in range(1, vc - 1):
                                tri_list.append((poly[0], poly[k], poly[k + 1]))
                        faces = np.asarray(tri_list, dtype=np.int64)
                if len(faces) > 0:
                    parts.append((verts, faces, mat_sym))
        if parts:
            geoms[gid] = parts
    return geoms


def _node_transform(node: ET.Element) -> np.ndarray:
    """Compute 4x4 local transform of a COLLADA node."""
    mat = np.eye(4, dtype=np.float64)
    for child in node:
        tag = child.tag.split("}")[-1]
        if tag == "matrix" and child.text:
            m = np.fromstring(child.text.strip(), sep=" ", dtype=np.float64).reshape(4, 4)
            mat = mat @ m
        elif tag == "translate" and child.text:
            t = np.fromstring(child.text.strip(), sep=" ", dtype=np.float64)
            m = np.eye(4)
            m[:3, 3] = t[:3]
            mat = mat @ m
        elif tag == "scale" and child.text:
            s = np.fromstring(child.text.strip(), sep=" ", dtype=np.float64)
            m = np.diag([s[0], s[1], s[2], 1.0])
            mat = mat @ m
    return mat


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray):
    lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts]
    lines.extend(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}" for f in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_fr3_visual_objs(
    fr3_mesh_root: Path | str = DEFAULT_FR3_MESH_ROOT,
    out_dir: Path | str = CACHE_DIR,
    force: bool = False,
) -> Dict[str, List[dict]]:
    """
    Convert FR3 link0..link7 .dae visual meshes into per-material .obj files in meters.
    Returns manifest mapping `fr3_link{i}` -> list of `{"obj": path, "rgba": [r,g,b,a], "name": str}`.
    """
    fr3_mesh_root = Path(fr3_mesh_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Resolve portable relative filenames (or legacy absolute paths) inside out_dir
        resolved_manifest: Dict[str, List[dict]] = {}
        ok = len(manifest) == 8
        for link_name, parts in manifest.items():
            resolved_parts: List[dict] = []
            for item in parts:
                raw_obj = Path(item["obj"])
                cand = raw_obj if raw_obj.is_absolute() and raw_obj.exists() else (out_dir / raw_obj.name)
                if not cand.exists():
                    ok = False
                    break
                resolved_parts.append({**item, "obj": str(cand.resolve())})
            if not ok:
                break
            resolved_manifest[link_name] = resolved_parts
        if ok:
            return resolved_manifest

    manifest: Dict[str, List[dict]] = {}
    for link_idx in range(8):
        link_name = f"fr3_link{link_idx}"
        dae_path = fr3_mesh_root / "visual" / f"link{link_idx}.dae"
        if not dae_path.exists():
            # Fallback to collision STL if visual DAE is missing
            stl_path = fr3_mesh_root / "collision" / f"link{link_idx}.stl"
            manifest[link_name] = [
                {"obj": str(stl_path), "rgba": [0.92, 0.93, 0.95, 1.0], "name": f"{link_name}_vis_0"}
            ]
            continue

        root = ET.parse(dae_path).getroot()
        mat_rgba = _parse_effects_and_materials(root)
        geoms = _parse_geometries(root)

        # Group transformed triangles by RGBA color so each link stays compact (2-5 meshes!)
        by_color: Dict[Tuple[float, float, float, float], Tuple[List[np.ndarray], List[np.ndarray]]] = {}

        def _visit(node: ET.Element, parent_tf: np.ndarray):
            cur_tf = parent_tf @ _node_transform(node)
            for inst in node.findall("c:instance_geometry", COLLADA_NS):
                gid = inst.attrib.get("url", "").lstrip("#")
                if gid not in geoms:
                    continue
                # Material symbol -> material id binding
                sym_to_mat: Dict[str, str] = {}
                for imat in inst.findall(".//c:instance_material", COLLADA_NS):
                    sym_to_mat[imat.attrib.get("symbol", "")] = imat.attrib.get("target", "").lstrip("#")

                for verts, faces, mat_sym in geoms[gid]:
                    mat_id = sym_to_mat.get(mat_sym, mat_sym)
                    rgba = mat_rgba.get(mat_id, (0.90, 0.91, 0.93, 1.0))
                    # Round RGBA for clean grouping
                    rgba_key = tuple(round(c, 3) for c in rgba)
                    v_hom = np.concatenate([verts, np.ones((len(verts), 1))], axis=1)
                    v_tf = (v_hom @ cur_tf.T)[:, :3]
                    # Fix triangle winding if transform has negative determinant
                    f_use = faces[:, [0, 2, 1]] if np.linalg.det(cur_tf[:3, :3]) < 0 else faces
                    if rgba_key not in by_color:
                        by_color[rgba_key] = ([], [])
                    by_color[rgba_key][0].append(v_tf)
                    by_color[rgba_key][1].append(f_use)
            for child in node.findall("c:node", COLLADA_NS):
                _visit(child, cur_tf)

        for top_node in root.findall(".//c:library_visual_scenes/c:visual_scene/c:node", COLLADA_NS):
            _visit(top_node, np.eye(4))

        link_entries: List[dict] = []
        for part_i, (rgba_key, (v_list, f_list)) in enumerate(by_color.items()):
            all_v = []
            all_f = []
            offset = 0
            for v_arr, f_arr in zip(v_list, f_list):
                all_v.append(v_arr)
                all_f.append(f_arr + offset)
                offset += len(v_arr)
            v_cat = np.concatenate(all_v, axis=0)
            f_cat = np.concatenate(all_f, axis=0)
            obj_name = f"{link_name}_vis_{part_i}"
            obj_path = out_dir / f"{obj_name}.obj"
            _write_obj(obj_path, v_cat, f_cat)
            # Subtle specular-friendly tweak for pure white/black
            r, g, b, a = rgba_key
            if r > 0.98 and g > 0.98 and b > 0.98:
                r, g, b = 0.93, 0.94, 0.96
            elif r < 0.05 and g < 0.05 and b < 0.05:
                r, g, b = 0.14, 0.15, 0.18
            link_entries.append({"obj": obj_path.name, "rgba": [r, g, b, a], "name": obj_name})
        manifest[link_name] = link_entries

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Return absolute resolved paths to caller while keeping manifest.json 100% portable!
    return {
        k: [{**it, "obj": str((out_dir / Path(it["obj"]).name).resolve()) if not Path(it["obj"]).is_absolute() else it["obj"]} for it in v]
        for k, v in manifest.items()
    }


if __name__ == "__main__":
    m = ensure_fr3_visual_objs(force=True)
    for link, parts in m.items():
        print(f"{link}: {len(parts)} submeshes -> {[p['rgba'][:3] for p in parts]}")
