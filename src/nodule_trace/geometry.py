"""Native CT geometry, detector components, and the frozen retrieval gates."""
from itertools import product

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

FAMILIES = ("G", "S", "G_AND_S")
PAIR_THRESHOLD = 0.04084571450948715
CONDITION_THRESHOLDS = dict(G=0.367951363325119, S=0.2186693549156189, G_AND_S=0.19087480008602142)


def select_pair(pair_probability, condition_probability, family):
    return pair_probability >= PAIR_THRESHOLD and condition_probability >= CONDITION_THRESHOLDS[family]


def components(labels, reference):
    if labels.shape != tuple(reversed(reference.GetSize())):
        raise ValueError("Detector output does not match the CT dimensions")
    numbered, _ = ndimage.label(labels == 2)
    endpoints = []
    for number, region in enumerate(ndimage.find_objects(numbered), 1):
        if region is None:
            continue
        indices = np.argwhere(numbered[region] == number)
        if len(indices) >= 3:
            index = indices.mean(axis=0) + [bound.start for bound in region]
            center = reference.TransformContinuousIndexToPhysicalPoint(tuple(index[::-1]))
            endpoints.append((number, center))
    return endpoints


def crop_candidate(ct, prior, center):
    """Legacy crop-first resampling, retaining the final crop's physical origin."""
    spacing = np.asarray(ct.GetSpacing(), float)
    size = np.asarray(ct.GetSize())
    radius = np.ceil(80.0 / spacing).astype(int) // 2
    anchor = np.rint(ct.TransformPhysicalPointToContinuousIndex(center)).astype(int)
    lower = np.maximum(0, anchor - radius)
    upper = np.minimum(size, anchor + radius)
    if np.any(upper - lower < 8):
        raise ValueError("Candidate has fewer than eight native voxels along an axis of its crop")
    roi_size = (upper - lower).tolist()
    roi = sitk.RegionOfInterest(ct, roi_size, lower.tolist())
    prior_roi = sitk.RegionOfInterest(prior, roi_size, lower.tolist())
    intermediate_size = np.rint((upper - lower) * spacing).astype(int)
    start = np.maximum(0, intermediate_size // 2 - 32)
    end = np.minimum(intermediate_size, intermediate_size // 2 + 32)
    extent = end - start
    offset = (64 - extent) // 2
    origin = roi.TransformContinuousIndexToPhysicalPoint(tuple((start - offset).astype(float) / spacing))
    spatial_extent = tuple(slice(lo, lo + n) for lo, n in zip(offset[::-1], extent[::-1]))
    arrays = []
    for image, interpolation, default in (
        (roi, sitk.sitkLinear, -1000),
        (prior_roi, sitk.sitkNearestNeighbor, 0),
    ):
        intermediate = sitk.Resample(
            image, intermediate_size.tolist(), sitk.Transform(3, sitk.sitkIdentity), interpolation,
            roi.GetOrigin(), (1., 1., 1.), roi.GetDirection(), default, image.GetPixelID(),
        )
        source = tuple(slice(lo, hi) for lo, hi in zip(start[::-1], end[::-1]))
        result = np.full((64, 64, 64), default, dtype=sitk.GetArrayViewFromImage(intermediate).dtype)
        result[spatial_extent] = sitk.GetArrayViewFromImage(intermediate)[source]
        arrays.append(result)
    hu, mask = arrays
    prior_crop = sitk.GetImageFromArray((mask > 0).astype(np.uint8))
    prior_crop.SetOrigin(origin)
    prior_crop.SetSpacing((1., 1., 1.))
    prior_crop.SetDirection(ct.GetDirection())
    return channels(hu, mask), prior_crop


def channels(hu, prior):
    hu = np.asarray(hu, dtype=np.float32)
    prior = np.asarray(prior)
    if hu.shape != (64, 64, 64) or prior.shape != hu.shape:
        raise ValueError("Expected CT and mask arrays with shape (64, 64, 64), in z/y/x order")
    if not np.isfinite(hu).all() or not np.isfinite(prior).all():
        raise ValueError("Crop arrays must be finite")
    return np.stack(((np.clip(hu, -1024, 820) + 1024) / 1844, (prior > 0).astype(np.float32)))


def merge_masks(reference, masks):
    """Union selected crop masks into the input CT's grid using nearest neighbours."""
    native_size = np.asarray(reference.GetSize())
    output = np.zeros(tuple(native_size[::-1]), dtype=np.uint8)
    for mask in masks:
        if not sitk.GetArrayViewFromImage(mask).any():
            continue
        corners = product(*[(-0.5, n - 0.5) for n in mask.GetSize()])
        points = np.asarray([
            reference.TransformPhysicalPointToContinuousIndex(mask.TransformContinuousIndexToPhysicalPoint(corner))
            for corner in corners
        ])
        lower = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
        upper = np.minimum(native_size, np.ceil(points.max(axis=0)).astype(int) + 1)
        if (upper <= lower).any():
            continue
        region = sitk.RegionOfInterest(reference, (upper - lower).tolist(), lower.tolist())
        part = sitk.Resample(mask, region, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        slice_zyx = tuple(slice(lo, hi) for lo, hi in zip(lower[::-1], upper[::-1]))
        output[slice_zyx] |= sitk.GetArrayViewFromImage(part) > 0
    image = sitk.GetImageFromArray(output)
    image.CopyInformation(reference)
    return image
