"""Read one DICOM series into a canonically oriented, fixed-size uint8 volume.

Layout on disk: <split>_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm
Output volume: (depth <= MAX_SLICES, OUT_SIZE, OUT_SIZE), in-plane resampled to PIXEL_MM.

Canonical in-plane orientation (DICOM LPS patient axes; X=+left, Y=+posterior, Z=+superior):
  sagittal: columns run anterior->posterior (+Y), rows run superior->inferior (-Z)
  coronal : columns run right->left (+X),         rows run superior->inferior (-Z)
  axial   : columns run right->left (+X),         rows run anterior->posterior (+Y)
Slices are ordered along the +normal of the acquired plane.
"""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pydicom

PIXEL_MM = 0.6      # in-plane resolution after resampling
OUT_SIZE = 256      # 256 * 0.6 mm = 153.6 mm field of view (whole knee)
MAX_SLICES = 32

PLANE_AXES = {      # plane -> (axis for columns, sign), (axis for rows, sign)
    "sagittal": ((1, +1), (2, -1)),
    "coronal": ((0, +1), (2, -1)),
    "axial": ((0, +1), (1, +1)),
}
NORMAL_TO_PLANE = {0: "sagittal", 1: "coronal", 2: "axial"}


def _read(path):
    ds = pydicom.dcmread(path)
    try:
        arr = ds.pixel_array
    except Exception:  # fall back to GDCM via SimpleITK for exotic transfer syntaxes
        import SimpleITK as sitk
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))[0]
    arr = arr.astype(np.float32)
    if arr.ndim == 3:  # RGB or multi-frame: take luminance / first frame
        arr = arr.mean(-1) if arr.shape[-1] in (3, 4) else arr[0]
    slope, inter = float(getattr(ds, "RescaleSlope", 1) or 1), float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + inter
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    return ds, arr


def load_series(series_dir):
    """Return (volume uint8 [D,H,W], meta dict)."""
    files = sorted(Path(series_dir).glob("*.dcm"))
    if not files:
        raise ValueError("no dicom files")
    slices = []
    for f in files:
        try:
            slices.append(_read(f))
        except Exception:
            continue
    if not slices:
        raise ValueError("no decodable slices")

    # keep the dominant image shape (drops localisers / derived images mixed into a series)
    shape = Counter(a.shape for _, a in slices).most_common(1)[0][0]
    slices = [(d, a) for d, a in slices if a.shape == shape]

    ds0 = slices[0][0]
    iop = getattr(ds0, "ImageOrientationPatient", None)
    if iop is not None and all(hasattr(d, "ImagePositionPatient") for d, _ in slices):
        r, c = np.array(iop[:3], float), np.array(iop[3:], float)
        n = np.cross(r, c)
        pos = [float(np.dot(n, np.array(d.ImagePositionPatient, float))) for d, _ in slices]
        order = np.argsort(pos)
        # drop duplicate positions (multi-echo / repeated slices), keep first
        keep, seen = [], set()
        for i in order:
            k = round(pos[i], 2)
            if k not in seen:
                seen.add(k)
                keep.append(i)
        slices = [slices[i] for i in keep]
        plane = NORMAL_TO_PLANE[int(np.argmax(np.abs(n)))]
    else:
        slices.sort(key=lambda x: int(getattr(x[0], "InstanceNumber", 0) or 0))
        r = c = None
        plane = None

    vol = np.stack([a for _, a in slices])  # (D, H, W); W runs along r, H along c
    if r is not None:
        vol = _canonical(vol, r, c, plane)

    # in-plane resample to PIXEL_MM, then centre crop / pad
    ps = getattr(ds0, "PixelSpacing", None)
    psr, psc = (float(ps[0]), float(ps[1])) if ps is not None else (0.3125, 0.3125)
    if r is not None and plane is not None and _swapped(r, c, plane):
        psr, psc = psc, psr
    vol = _to_uint8(vol)
    vol = np.stack([_resample_crop(s, psr, psc) for s in vol])

    n_orig = len(vol)
    if n_orig > MAX_SLICES:  # uniform subsample along z keeps full coverage
        idx = np.linspace(0, n_orig - 1, MAX_SLICES).round().astype(int)
        vol = vol[idx]

    meta = {
        "plane_dicom": plane,
        "n_slices_orig": n_orig,
        "n_slices": len(vol),
        "rows": shape[0], "cols": shape[1],
        "pixel_spacing": psr,
        "slice_thickness": float(getattr(ds0, "SliceThickness", 0) or 0),
        "manufacturer": str(getattr(ds0, "Manufacturer", "")),
        "field_strength": float(getattr(ds0, "MagneticFieldStrength", 0) or 0),
        "series_description": str(getattr(ds0, "SeriesDescription", "")),
        "transfer_syntax": str(ds0.file_meta.TransferSyntaxUID.name),
    }
    return vol, meta


def _swapped(r, c, plane):
    (col_ax, _), _ = PLANE_AXES[plane]
    return int(np.argmax(np.abs(r))) != col_ax


def _canonical(vol, r, c, plane):
    (col_ax, col_sign), (row_ax, row_sign) = PLANE_AXES[plane]
    if _swapped(r, c, plane):  # in-plane axes transposed relative to canonical
        vol = vol.transpose(0, 2, 1)
        r, c = c, r
    if np.sign(r[col_ax]) != col_sign:
        vol = vol[:, :, ::-1]
    if np.sign(c[row_ax]) != row_sign:
        vol = vol[:, ::-1, :]
    return np.ascontiguousarray(vol)


def _to_uint8(vol):
    lo, hi = np.percentile(vol, [0.5, 99.5])
    vol = np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1)
    return (vol * 255).astype(np.uint8)


def _resample_crop(img, psr, psc):
    h, w = img.shape
    nh, nw = max(1, round(h * psr / PIXEL_MM)), max(1, round(w * psc / PIXEL_MM))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if nh < h else cv2.INTER_LINEAR)
    out = np.zeros((OUT_SIZE, OUT_SIZE), np.uint8)
    sy, sx = max(0, (nh - OUT_SIZE) // 2), max(0, (nw - OUT_SIZE) // 2)
    crop = img[sy:sy + OUT_SIZE, sx:sx + OUT_SIZE]
    oy, ox = (OUT_SIZE - crop.shape[0]) // 2, (OUT_SIZE - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return out
