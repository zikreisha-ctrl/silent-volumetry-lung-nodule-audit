"""Phase 1 LIDC-IDRI lightweight cohort acquisition and consensus-mask reconstruction.

Acquires the public `tirandazdylan/lidc-nodule-slabs` dataset (1.12 GB compressed Parquet),
reconstructs multi-radiologist 50% consensus masks verbatim from TCIA LIDC XML annotations,
verifies DICOM physical voxel spacing and HU calibration, and exports 3D nodule crops plus
`results/cohort_manifest.csv` and `results/phase1_acquisition_stats.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pydicom
import yaml
from huggingface_hub import hf_hub_download
from matplotlib.path import Path as MplPath
from scipy.sparse.csgraph import connected_components

from src.metrics.geometry import (
    assign_size_bin,
    compute_equivalent_diameter_mm,
    compute_physical_volume_mm3,
    validate_physical_spacing,
)
from src.utils.seeding import collect_environment_info, seed_everything

PARQUET_FILES = [
    "data/train-00000-of-00004.parquet",
    "data/train-00001-of-00004.parquet",
    "data/train-00002-of-00004.parquet",
    "data/train-00003-of-00004.parquet",
    "data/test-00000-of-00001.parquet",
]


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_child(elem: ET.Element, name: str) -> Optional[ET.Element]:
    for child in elem:
        if _strip_ns(child.tag) == name:
            return child
    return None


def _find_children(elem: ET.Element, name: str) -> List[ET.Element]:
    return [child for child in elem if _strip_ns(child.tag) == name]


def _normalize_sessions_signature(root: ET.Element) -> bytes:
    sessions = _find_children(root, "readingSession")
    parts = [ET.tostring(s, encoding="utf-8") for s in sessions]
    return hashlib.sha256(b"||".join(parts)).digest()


def deduplicate_lidc_xml_files(xml_files: List[Dict[str, str]]) -> List[Tuple[str, ET.Element]]:
    """Apply exact LIDC XML correction & duplicate removal rules.

    1. A file containing `-resubmitted` replaces the original XML sharing its numeric prefix.
    2. Files whose ordered `readingSession` elements are byte-identical to an earlier file
       are skipped so readers are never double-counted.
    """
    ordered = sorted(xml_files, key=lambda x: x["name"])
    # Detect resubmitted replacements (e.g., 161-resubmitted-correction-3-9-12.xml replaces .../161.xml)
    resub_bases = set()
    for item in ordered:
        fname = os.path.basename(item["name"])
        m = re.match(r"^(\d+)-resubmitted", fname)
        if m:
            resub_bases.add(m.group(1))

    filtered: List[Dict[str, str]] = []
    for item in ordered:
        fname = os.path.basename(item["name"])
        if "-resubmitted" not in fname:
            stem = os.path.splitext(fname)[0]
            if stem in resub_bases:
                continue
        filtered.append(item)

    seen_sigs = set()
    parsed: List[Tuple[str, ET.Element]] = []
    for item in filtered:
        root = ET.fromstring(item["text"])
        sig = _normalize_sessions_signature(root)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        parsed.append((item["name"], root))
    return parsed


LIDC_POLYGON_CONTAINS_RADIUS = 0.0


def _rasterize_polygon_bbox(
    points_xy: List[Tuple[float, float]],
    height: int,
    width: int,
    radius: float = LIDC_POLYGON_CONTAINS_RADIUS,
) -> Tuple[int, int, int, int, np.ndarray]:
    """Rasterize a 2D polygon on pixel centers (x=col, y=row) within its tight bounding box."""
    xs = [p[0] for p in points_xy]
    ys = [p[1] for p in points_xy]
    x0 = max(0, int(math.floor(min(xs))))
    x1 = min(width - 1, int(math.ceil(max(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    y1 = min(height - 1, int(math.ceil(max(ys))))
    if x1 < x0 or y1 < y0:
        return 0, 0, 0, 0, np.zeros((0, 0), dtype=bool)

    grid_x, grid_y = np.meshgrid(
        np.arange(x0, x1 + 1, dtype=np.float64),
        np.arange(y0, y1 + 1, dtype=np.float64),
    )
    coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    poly = MplPath(np.asarray(points_xy, dtype=np.float64))
    inside = poly.contains_points(coords, radius=radius).reshape((y1 - y0 + 1, x1 - x0 + 1))
    return y0, y1 + 1, x0, x1 + 1, inside


def parse_series_reader_annotations(
    xml_files: List[Dict[str, str]],
    z_positions: np.ndarray,
    height: int,
    width: int,
    z_tol_mm: float = 0.01,
    polygon_radius: float = LIDC_POLYGON_CONTAINS_RADIUS,
) -> List[Dict[str, Any]]:
    """Parse and rasterize all valid reader nodule annotations (>=3 mm with characteristics)."""
    parsed_xmls = deduplicate_lidc_xml_files(xml_files)
    annotations: List[Dict[str, Any]] = []
    reader_idx = 0

    for xml_name, root in parsed_xmls:
        for session in _find_children(root, "readingSession"):
            current_reader = reader_idx
            reader_idx += 1
            for nodule in _find_children(session, "unblindedReadNodule"):
                char_elem = _find_child(nodule, "characteristics")
                if char_elem is None or len(list(char_elem)) == 0:
                    continue

                nid_elem = _find_child(nodule, "noduleID")
                xml_nodule_id = (nid_elem.text or "").strip() if nid_elem is not None else ""

                slice_polys: Dict[int, Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]] = {}
                valid_roi_count = 0
                for roi in _find_children(nodule, "roi"):
                    edge_maps = _find_children(roi, "edgeMap")
                    if len(edge_maps) < 3:
                        continue
                    z_elem = _find_child(roi, "imageZposition")
                    if z_elem is None or z_elem.text is None:
                        continue
                    z_val = float(z_elem.text.strip())
                    diffs = np.abs(z_positions - z_val)
                    best_k = int(np.argmin(diffs))
                    if diffs[best_k] > z_tol_mm:
                        continue

                    pts: List[Tuple[float, float]] = []
                    for em in edge_maps:
                        xe = _find_child(em, "xCoord")
                        ye = _find_child(em, "yCoord")
                        if xe is not None and ye is not None and xe.text and ye.text:
                            pts.append((float(xe.text.strip()), float(ye.text.strip())))
                    if len(pts) < 3:
                        continue

                    inc_elem = _find_child(roi, "inclusion")
                    is_incl = True
                    if inc_elem is not None and inc_elem.text is not None:
                        is_incl = inc_elem.text.strip().upper() == "TRUE"

                    if best_k not in slice_polys:
                        slice_polys[best_k] = ([], [])
                    if is_incl:
                        slice_polys[best_k][0].append(pts)
                    else:
                        slice_polys[best_k][1].append(pts)
                    valid_roi_count += 1

                if valid_roi_count == 0 or not slice_polys:
                    continue

                # Rasterize per-slice tight masks and store voxel coordinates compactly
                z_slices: Dict[int, Tuple[int, int, int, int, np.ndarray]] = {}
                voxel_count = 0
                for k, (incls, excls) in slice_polys.items():
                    if not incls:
                        continue
                    all_xs = [p[0] for poly in incls for p in poly]
                    all_ys = [p[1] for poly in incls for p in poly]
                    x0 = max(0, int(math.floor(min(all_xs))))
                    x1 = min(width - 1, int(math.ceil(max(all_xs))))
                    y0 = max(0, int(math.floor(min(all_ys))))
                    y1 = min(height - 1, int(math.ceil(max(all_ys))))
                    if x1 < x0 or y1 < y0:
                        continue
                    grid_x, grid_y = np.meshgrid(
                        np.arange(x0, x1 + 1, dtype=np.float64),
                        np.arange(y0, y1 + 1, dtype=np.float64),
                    )
                    coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])
                    mask2d = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=bool)
                    # Use identical boundary radius for both inclusion and exclusion polygons
                    # (LIDC edgeMap strict-interior convention: polygon_radius=0.0).
                    for poly_pts in incls:
                        mp = MplPath(np.asarray(poly_pts, dtype=np.float64))
                        mask2d |= mp.contains_points(coords, radius=polygon_radius).reshape(mask2d.shape)
                    for poly_pts in excls:
                        mp = MplPath(np.asarray(poly_pts, dtype=np.float64))
                        mask2d &= ~mp.contains_points(coords, radius=polygon_radius).reshape(mask2d.shape)

                    cnt = int(np.count_nonzero(mask2d))
                    if cnt > 0:
                        z_slices[k] = (y0, y1 + 1, x0, x1 + 1, mask2d)
                        voxel_count += cnt

                if voxel_count > 0:
                    annotations.append(
                        {
                            "reader_idx": current_reader,
                            "xml_name": xml_name,
                            "xml_nodule_id": xml_nodule_id,
                            "z_slices": z_slices,
                            "voxel_count": voxel_count,
                        }
                    )
    return annotations


def _annotations_overlap(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Return True if two rasterized 3D annotations share at least one voxel."""
    shared_z = set(a["z_slices"].keys()) & set(b["z_slices"].keys())
    for k in shared_z:
        ay0, ay1, ax0, ax1, am = a["z_slices"][k]
        by0, by1, bx0, bx1, bm = b["z_slices"][k]
        iy0, iy1 = max(ay0, by0), min(ay1, by1)
        ix0, ix1 = max(ax0, bx0), min(ax1, bx1)
        if iy1 > iy0 and ix1 > ix0:
            sub_a = am[iy0 - ay0 : iy1 - ay0, ix0 - ax0 : ix1 - ax0]
            sub_b = bm[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
            if np.any(sub_a & sub_b):
                return True
    return False


def group_reader_annotations(annotations: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group reader annotations into nodule clusters via 3D voxel-overlap connected components."""
    n = len(annotations)
    if n == 0:
        return []
    adj = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(i + 1, n):
            if annotations[i]["reader_idx"] != annotations[j]["reader_idx"]:
                if _annotations_overlap(annotations[i], annotations[j]):
                    adj[i, j] = 1
                    adj[j, i] = 1
    n_comp, labels = connected_components(adj, directed=False)
    groups: List[List[Dict[str, Any]]] = [[] for _ in range(n_comp)]
    for idx, lab in enumerate(labels):
        groups[int(lab)].append(annotations[idx])
    return groups


def decode_series_slices(slices_list: List[Dict[str, Any]], z_tol_mm: float = 0.05) -> Dict[str, Any]:
    """Decode verbatim DICOM slices, verify physical spacing, convert to HU, and identify contiguous runs."""
    datasets = []
    for s in slices_list:
        ds = pydicom.dcmread(io.BytesIO(s["dicom"]))
        z = float(ds.ImagePositionPatient[2])
        datasets.append((int(s["series_index"]), z, ds))

    datasets.sort(key=lambda item: item[1])
    n_slices = len(datasets)
    series_indices = np.array([d[0] for d in datasets], dtype=np.int32)
    z_positions = np.array([d[1] for d in datasets], dtype=np.float64)

    # Verify in-plane PixelSpacing across all slices
    row_spacings = []
    col_spacings = []
    for _, _, ds in datasets:
        ps = ds.PixelSpacing
        row_spacings.append(float(ps[0]))
        col_spacings.append(float(ps[1]))
    spacing_y_mm = float(np.median(row_spacings))
    spacing_x_mm = float(np.median(col_spacings))
    if max(abs(r - spacing_y_mm) for r in row_spacings) > 1e-4:
        raise ValueError("Inconsistent PixelSpacing row values within series.")
    if max(abs(c - spacing_x_mm) for c in col_spacings) > 1e-4:
        raise ValueError("Inconsistent PixelSpacing col values within series.")

    # Compute through-plane z spacing from contiguous slice pairs only
    contiguous_dz = []
    for i in range(n_slices - 1):
        if series_indices[i + 1] == series_indices[i] + 1:
            dz = float(z_positions[i + 1] - z_positions[i])
            if dz <= 0:
                raise ValueError(f"Non-positive z spacing dz={dz} between contiguous slices.")
            contiguous_dz.append(dz)
    if not contiguous_dz:
        raise ValueError("No contiguous slice pairs available to determine physical z spacing.")
    spacing_z_mm = float(np.median(contiguous_dz))
    if max(abs(dz - spacing_z_mm) for dz in contiguous_dz) > z_tol_mm:
        raise ValueError(
            f"Non-uniform contiguous z spacing (median={spacing_z_mm:.4f}, max_dev={max(abs(dz - spacing_z_mm) for dz in contiguous_dz):.4f})."
        )

    validate_physical_spacing((spacing_z_mm, spacing_y_mm, spacing_x_mm))

    # Build contiguous run ranges
    runs: List[Tuple[int, int]] = []
    run_start = 0
    for i in range(1, n_slices):
        if series_indices[i] != series_indices[i - 1] + 1:
            runs.append((run_start, i))
            run_start = i
    runs.append((run_start, n_slices))

    # Convert DICOM slices to Hounsfield Units (HU)
    rows = int(datasets[0][2].Rows)
    cols = int(datasets[0][2].Columns)
    volume_hu = np.empty((n_slices, rows, cols), dtype=np.float32)
    for i, (_, _, ds) in enumerate(datasets):
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        volume_hu[i] = ds.pixel_array.astype(np.float32) * slope + intercept

    return {
        "volume_hu": volume_hu,
        "z_positions": z_positions,
        "series_indices": series_indices,
        "runs": runs,
        "spacing_zyx_mm": (spacing_z_mm, spacing_y_mm, spacing_x_mm),
        "height": rows,
        "width": cols,
    }


def download_parquet_files(repo_id: str, raw_dir: Path, hard_cap_gb: float) -> Tuple[List[Path], int]:
    """Download the 5 Parquet files from Hugging Face and enforce the compressed hard cap."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_paths: List[Path] = []
    total_bytes = 0
    for rel_path in PARQUET_FILES:
        dst = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
        p = Path(dst)
        size_b = p.stat().st_size
        total_bytes += size_b
        local_paths.append(p)
        if total_bytes > hard_cap_gb * (1024**3):
            raise RuntimeError(
                f"ABORT: Compressed download exceeded hard cap ({total_bytes / 1e9:.3f} GB > {hard_cap_gb} GB)."
            )
    return local_paths, total_bytes


def run_acquisition(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["splits"]["seed"])
    repo_root = config_path.resolve().parent.parent
    raw_dir = repo_root / cfg["paths"]["raw_dir"]
    processed_dir = repo_root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    parquet_paths, compressed_bytes = download_parquet_files(
        repo_id=cfg["dataset"]["repo_id"],
        raw_dir=raw_dir,
        hard_cap_gb=float(cfg["dataset"]["hard_cap_compressed_gb"]),
    )

    min_readers = int(cfg["consensus"]["min_readers"])
    consensus_frac = float(cfg["consensus"]["voxel_consensus_fraction"])
    z_tol = float(cfg["consensus"]["z_match_tolerance_mm"])
    z_unif_tol = float(cfg["consensus"]["z_spacing_uniformity_tol_mm"])

    manifest_rows: List[Dict[str, Any]] = []
    skipped_log: List[Dict[str, Any]] = []
    total_series_processed = 0
    total_dicom_bytes_streamed = 0
    total_groups_all = 0
    reader_count_hist: Dict[int, int] = defaultdict(int)

    for pq_path in parquet_paths:
        pf = pq.ParquetFile(pq_path)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx)
            rows_dict = table.to_pylist()
            for row in rows_dict:
                total_series_processed += 1
                patient_id = str(row["patient_id"])
                series_uid = str(row["series_uid"])
                vendor = str(row["vendor"])
                slices_list = row["slices"]
                xml_files = row["xml_files"]

                for s in slices_list:
                    total_dicom_bytes_streamed += len(s["dicom"])

                decoded = decode_series_slices(slices_list, z_tol_mm=z_unif_tol)
                vol_hu = decoded["volume_hu"]
                z_pos = decoded["z_positions"]
                runs = decoded["runs"]
                sz, sy, sx = decoded["spacing_zyx_mm"]
                height, width = decoded["height"], decoded["width"]

                annotations = parse_series_reader_annotations(
                    xml_files=xml_files,
                    z_positions=z_pos,
                    height=height,
                    width=width,
                    z_tol_mm=z_tol,
                )
                groups = group_reader_annotations(annotations)
                total_groups_all += len(groups)

                # Deterministic ordering of groups within series by 3D centroid
                group_records = []
                for grp in groups:
                    distinct_readers = sorted({a["reader_idx"] for a in grp})
                    k_readers = len(distinct_readers)
                    reader_count_hist[k_readers] += 1
                    if k_readers < min_readers:
                        continue

                    # Determine contiguous run containing this group
                    all_z = sorted({k for a in grp for k in a["z_slices"].keys()})
                    z_min_g, z_max_g = min(all_z), max(all_z)
                    run_match = None
                    for rs, re_idx in runs:
                        if rs <= z_min_g and z_max_g < re_idx:
                            run_match = (rs, re_idx)
                            break
                    if run_match is None:
                        skipped_log.append(
                            {
                                "patient_id": patient_id,
                                "series_uid": series_uid,
                                "reason": "group_spans_non_contiguous_runs",
                                "k_readers": k_readers,
                            }
                        )
                        continue

                    rs, re_idx = run_match
                    # Compute 3D bounding box across all reader outlines in this group
                    y0s, y1s, x0s, x1s = [], [], [], []
                    for a in grp:
                        for _, (yy0, yy1, xx0, xx1, _) in a["z_slices"].items():
                            y0s.append(yy0)
                            y1s.append(yy1)
                            x0s.append(xx0)
                            x1s.append(xx1)
                    by0, by1 = min(y0s), max(y1s)
                    bx0, bx1 = min(x0s), max(x1s)

                    # Build per-reader union masks inside bounding box so each distinct reader gets 1 vote
                    box_z = z_max_g - z_min_g + 1
                    box_y = by1 - by0
                    box_x = bx1 - bx0
                    vote_box = np.zeros((box_z, box_y, box_x), dtype=np.uint8)
                    for r_id in distinct_readers:
                        r_mask = np.zeros((box_z, box_y, box_x), dtype=bool)
                        for a in grp:
                            if a["reader_idx"] != r_id:
                                continue
                            for zk, (yy0, yy1, xx0, xx1, m2d) in a["z_slices"].items():
                                r_mask[zk - z_min_g, yy0 - by0 : yy1 - by0, xx0 - bx0 : xx1 - bx0] |= m2d
                        vote_box += r_mask.astype(np.uint8)

                    vote_thresh = int(math.ceil(consensus_frac * k_readers))
                    cons_box = vote_box >= vote_thresh
                    if not np.any(cons_box):
                        skipped_log.append(
                            {
                                "patient_id": patient_id,
                                "series_uid": series_uid,
                                "reason": "empty_50pct_consensus_mask",
                                "k_readers": k_readers,
                            }
                        )
                        continue

                    # Centroid in full slab coordinates
                    cz_loc, cy_loc, cx_loc = np.mean(np.argwhere(cons_box), axis=0)
                    cz = z_min_g + float(cz_loc)
                    cy = by0 + float(cy_loc)
                    cx = bx0 + float(cx_loc)
                    group_records.append(
                        (cz, cy, cx, k_readers, vote_thresh, rs, re_idx, z_min_g, z_max_g, by0, by1, bx0, bx1, vote_box, cons_box)
                    )

                group_records.sort(key=lambda rec: (rec[0], rec[1], rec[2]))
                for local_idx, rec in enumerate(group_records, start=1):
                    (
                        cz,
                        cy,
                        cx,
                        k_readers,
                        vote_thresh,
                        rs,
                        re_idx,
                        z_min_g,
                        z_max_g,
                        by0,
                        by1,
                        bx0,
                        bx1,
                        vote_box,
                        cons_box,
                    ) = rec

                    # Extract generous native-spacing 3D crop (>= 16 mm margin in XY, >= 10 mm in Z,
                    # minimum 64x64 XY, strictly within contiguous run [rs, re_idx))
                    margin_y = max(24, int(math.ceil(16.0 / sy)))
                    margin_x = max(24, int(math.ceil(16.0 / sx)))
                    margin_z = max(6, int(math.ceil(10.0 / sz)))

                    cy0 = max(0, by0 - margin_y)
                    cy1 = min(height, by1 + margin_y)
                    cx0 = max(0, bx0 - margin_x)
                    cx1 = min(width, bx1 + margin_x)
                    # Ensure minimum 64x64 XY if image permits
                    if cy1 - cy0 < 64:
                        pad_needed = 64 - (cy1 - cy0)
                        cy0 = max(0, cy0 - pad_needed // 2)
                        cy1 = min(height, cy0 + 64)
                        cy0 = max(0, cy1 - 64)
                    if cx1 - cx0 < 64:
                        pad_needed = 64 - (cx1 - cx0)
                        cx0 = max(0, cx0 - pad_needed // 2)
                        cx1 = min(width, cx0 + 64)
                        cx0 = max(0, cx1 - 64)

                    cz0 = max(rs, z_min_g - margin_z)
                    cz1 = min(re_idx, z_max_g + 1 + margin_z)

                    crop_hu = vol_hu[cz0:cz1, cy0:cy1, cx0:cx1].astype(np.float32)
                    crop_mask = np.zeros(crop_hu.shape, dtype=np.uint8)
                    crop_votes = np.zeros(crop_hu.shape, dtype=np.uint8)

                    crop_mask[
                        z_min_g - cz0 : z_max_g + 1 - cz0,
                        by0 - cy0 : by1 - cy0,
                        bx0 - cx0 : bx1 - cx0,
                    ] = cons_box.astype(np.uint8)
                    crop_votes[
                        z_min_g - cz0 : z_max_g + 1 - cz0,
                        by0 - cy0 : by1 - cy0,
                        bx0 - cx0 : bx1 - cx0,
                    ] = vote_box

                    # Strict conservation check: zero ground-truth voxels lost during cropping
                    assert int(crop_mask.sum()) == int(cons_box.sum()), "Consensus mask truncated during crop!"

                    vol_mm3 = compute_physical_volume_mm3(crop_mask, (sz, sy, sx))
                    eq_diam_mm = compute_equivalent_diameter_mm(vol_mm3)
                    size_bin = assign_size_bin(eq_diam_mm)

                    nodule_id = f"{patient_id}_S{series_uid[-6:]}_N{local_idx:02d}"
                    crop_rel_path = f"data/processed/nodule_crops/{nodule_id}.npz"
                    crop_abs_path = repo_root / crop_rel_path
                    np.savez_compressed(
                        crop_abs_path,
                        image_hu=crop_hu.astype(np.float16),
                        mask_gt=crop_mask,
                        vote_map=crop_votes,
                        spacing_zyx_mm=np.array([sz, sy, sx], dtype=np.float64),
                        reader_count=np.int32(k_readers),
                        vote_threshold=np.int32(vote_thresh),
                    )

                    # Compute physical margins available inside slab around GT mask
                    gt_z = np.where(crop_mask.any(axis=(1, 2)))[0]
                    gt_y = np.where(crop_mask.any(axis=(0, 2)))[0]
                    gt_x = np.where(crop_mask.any(axis=(0, 1)))[0]
                    z_margin_low_mm = float(gt_z[0] * sz)
                    z_margin_high_mm = float((crop_hu.shape[0] - 1 - gt_z[-1]) * sz)

                    manifest_rows.append(
                        {
                            "patient_id": patient_id,
                            "nodule_id": nodule_id,
                            "source_series_id": series_uid,
                            "vendor": vendor,
                            "size_bin": size_bin,
                            "spacing_x_mm": round(sx, 6),
                            "spacing_y_mm": round(sy, 6),
                            "spacing_z_mm": round(sz, 6),
                            "mask_provenance": f"lidc_xml_50pct_consensus_ge{min_readers}_readers_k{k_readers}_thresh{vote_thresh}",
                            "reader_count": k_readers,
                            "gt_voxel_count": int(crop_mask.sum()),
                            "volume_mm3": round(vol_mm3, 4),
                            "equivalent_diameter_mm": round(eq_diam_mm, 4),
                            "crop_shape_z": int(crop_hu.shape[0]),
                            "crop_shape_y": int(crop_hu.shape[1]),
                            "crop_shape_x": int(crop_hu.shape[2]),
                            "z_margin_min_mm": round(min(z_margin_low_mm, z_margin_high_mm), 3),
                            "crop_path": crop_rel_path,
                        }
                    )

    df = pd.DataFrame(manifest_rows)
    if df.empty:
        raise RuntimeError("No consensus nodules extracted!")

    # Verify unique nodule IDs
    assert df["nodule_id"].is_unique, "Duplicate nodule_id detected!"

    # Check extracted disk footprint against hard cap
    processed_bytes = sum(p.stat().st_size for p in processed_dir.glob("*.npz"))
    total_disk_footprint_bytes = compressed_bytes + processed_bytes
    if total_disk_footprint_bytes > float(cfg["dataset"]["hard_cap_extracted_gb"]) * (1024**3):
        raise RuntimeError(
            f"ABORT: Total extracted footprint exceeded hard cap ({total_disk_footprint_bytes / 1e9:.3f} GB)."
        )

    manifest_csv = repo_root / cfg["paths"]["cohort_manifest_csv"]
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_csv, index=False)

    stats = {
        "dataset_repo_id": cfg["dataset"]["repo_id"],
        "dataset_url": cfg["dataset"]["url"],
        "compressed_download_bytes": compressed_bytes,
        "compressed_download_gb": round(compressed_bytes / (1024**3), 4),
        "dicom_streamed_bytes": total_dicom_bytes_streamed,
        "dicom_streamed_gb": round(total_dicom_bytes_streamed / (1024**3), 4),
        "processed_crops_bytes": processed_bytes,
        "processed_crops_gb": round(processed_bytes / (1024**3), 4),
        "total_disk_footprint_bytes": total_disk_footprint_bytes,
        "total_disk_footprint_gb": round(total_disk_footprint_bytes / (1024**3), 4),
        "hard_cap_compressed_gb": cfg["dataset"]["hard_cap_compressed_gb"],
        "hard_cap_extracted_gb": cfg["dataset"]["hard_cap_extracted_gb"],
        "series_processed": total_series_processed,
        "total_nodule_groups_detected": total_groups_all,
        "reader_count_histogram": {str(k): int(v) for k, v in sorted(reader_count_hist.items())},
        "cohort_nodules": int(len(df)),
        "cohort_unique_patients": int(df["patient_id"].nunique()),
        "size_bin_counts": {k: int(v) for k, v in df["size_bin"].value_counts().to_dict().items()},
        "vendor_counts": {k: int(v) for k, v in df["vendor"].value_counts().to_dict().items()},
        "skipped_groups": skipped_log,
        "environment": collect_environment_info(cfg["splits"]["seed"]),
    }

    stats_json = repo_root / cfg["paths"]["acquisition_stats_json"]
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire lightweight LIDC-IDRI consensus cohort.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cohort_config.yaml"),
        help="Path to cohort_config.yaml",
    )
    args = parser.parse_args()
    stats = run_acquisition(args.config)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
