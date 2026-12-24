from typing import Optional, Tuple

import cv2
import numpy

from facefusion.types import Mask, Matrix, VisionFrame

_EPSILON = 1e-6
_DETAIL_LIMIT = 48.0
NATIVE_DETAIL_MAX_BOOST = 4
NATIVE_DETAIL_MAX_DIMENSION = 2048


def extract_detail_layer(vision_frame : VisionFrame, blur_sigma : float = 0.0) -> VisionFrame:
	detail_frame = vision_frame.astype(numpy.float32)

	if blur_sigma <= 0:
		blur_sigma = resolve_detail_sigma(vision_frame.shape)

	blurred_frame = cv2.GaussianBlur(detail_frame, (0, 0), blur_sigma)
	return detail_frame - blurred_frame


def resolve_detail_sigma(frame_shape : Tuple[int, ...]) -> float:
	short_side = min(int(frame_shape[0]), int(frame_shape[1]))
	return max(1.0, short_side / 256.0)


def resolve_alpha_mask(mask : Optional[Mask], shape : Tuple[int, ...]) -> VisionFrame:
	if mask is None:
		return numpy.ones(shape[:2], dtype = numpy.float32)

	mask = numpy.asarray(mask, dtype = numpy.float32)

	if mask.ndim == 3:
		mask = mask[:, :, 0]

	if mask.shape[:2] != tuple(shape[:2]):
		mask = cv2.resize(mask, (shape[1], shape[0]), interpolation = cv2.INTER_LINEAR)

	return mask.clip(0, 1)


def resize_to_match(vision_frame : VisionFrame, shape : Tuple[int, ...]) -> VisionFrame:
	if vision_frame.shape[:2] == tuple(shape[:2]):
		return vision_frame

	target_height, target_width = shape[:2]
	interpolation = cv2.INTER_AREA if target_height * target_width < vision_frame.shape[0] * vision_frame.shape[1] else cv2.INTER_CUBIC
	return cv2.resize(vision_frame, (target_width, target_height), interpolation = interpolation)


def preserve_skin_texture(source_vision_frame : VisionFrame, enhanced_vision_frame : VisionFrame, mask : Optional[Mask] = None, strength : float = 0.0, blur_sigma : float = 0.0) -> VisionFrame:
	"""
	Re-injects the high frequency detail of the original face (pores, fine lines,
	hair strands) into the enhanced face to counter the waxy, over-smoothed look of
	restoration networks and to keep native detail on 2K/4K/8K targets.
	"""
	if strength <= 0:
		return enhanced_vision_frame

	source_frame = resize_to_match(source_vision_frame, enhanced_vision_frame.shape).astype(numpy.float32)
	detail_frame = extract_detail_layer(source_frame, blur_sigma)
	detail_frame = numpy.clip(detail_frame, -_DETAIL_LIMIT, _DETAIL_LIMIT)

	if mask is not None:
		weight_frame = resolve_alpha_mask(mask, enhanced_vision_frame.shape)[:, :, None] * strength
	else:
		weight_frame = strength

	restored_frame = enhanced_vision_frame.astype(numpy.float32) + detail_frame * weight_frame
	return numpy.clip(restored_frame, 0, 255).round().astype(numpy.uint8)


def match_face_color(source_vision_frame : VisionFrame, enhanced_vision_frame : VisionFrame, mask : Optional[Mask] = None, strength : float = 0.5) -> VisionFrame:
	"""
	Matches lighting and color statistics (Reinhard style Lab transfer) of the enhanced
	face to the original face crop so the result blends into the scene illumination.
	"""
	if strength <= 0:
		return enhanced_vision_frame

	source_frame = resize_to_match(source_vision_frame, enhanced_vision_frame.shape).astype(numpy.float32)
	alpha_mask = resolve_alpha_mask(mask, enhanced_vision_frame.shape)
	selected = alpha_mask > 0.5

	if int(selected.sum()) < 16:
		selected = numpy.ones(alpha_mask.shape, dtype = bool)

	source_lab = cv2.cvtColor(source_frame / 255.0, cv2.COLOR_BGR2LAB)
	enhanced_lab = cv2.cvtColor(enhanced_vision_frame.astype(numpy.float32) / 255.0, cv2.COLOR_BGR2LAB)
	target_lab = enhanced_lab.copy()
	minimum_lab = numpy.array([ 0.0, -127.0, -127.0 ], dtype = numpy.float32)
	maximum_lab = numpy.array([ 100.0, 127.0, 127.0 ], dtype = numpy.float32)

	for channel_index in range(3):
		source_channel = source_lab[:, :, channel_index][selected]
		enhanced_channel = enhanced_lab[:, :, channel_index][selected]
		source_mean = float(source_channel.mean())
		source_std = float(source_channel.std())
		enhanced_mean = float(enhanced_channel.mean())
		enhanced_std = float(enhanced_channel.std())

		if enhanced_std < _EPSILON:
			target_lab[:, :, channel_index] = (enhanced_lab[:, :, channel_index] - enhanced_mean) + source_mean
		else:
			scale = source_std / enhanced_std
			target_lab[:, :, channel_index] = (enhanced_lab[:, :, channel_index] - enhanced_mean) * scale + source_mean

	matched_lab = enhanced_lab + (target_lab - enhanced_lab) * strength
	matched_lab = numpy.clip(matched_lab, minimum_lab, maximum_lab).astype(numpy.float32)
	matched_frame = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR) * 255.0
	return numpy.clip(matched_frame, 0, 255).round().astype(numpy.uint8)


def feather_mask(mask : Mask, feather_radius : float = 0.0) -> Mask:
	mask = numpy.asarray(mask, dtype = numpy.float32)
	mask = mask.clip(0, 1)

	if feather_radius <= 0:
		return mask

	feathered_mask = cv2.GaussianBlur(mask, (0, 0), feather_radius)
	mask_maximum = float(feathered_mask.max())

	if mask_maximum > _EPSILON:
		feathered_mask = feathered_mask / mask_maximum

	return feathered_mask.clip(0, 1).astype(numpy.float32)


def resolve_feather_radius(frame_shape : Tuple[int, ...], mask_feather : float) -> float:
	if mask_feather <= 0:
		return 0.0

	short_side = min(int(frame_shape[0]), int(frame_shape[1]))
	return max(0.5, short_side * (mask_feather / 100.0) * 0.05)


def resolve_native_boost(affine_matrix : Matrix, model_size : Tuple[int, int], max_boost : int = NATIVE_DETAIL_MAX_BOOST, max_dimension : int = NATIVE_DETAIL_MAX_DIMENSION) -> int:
	"""
	Resolves how much larger than the model input the source face is in the target
	frame. A value above 1 enables the native resolution detail pathway which keeps
	real 2K/4K/8K face detail instead of upscaling the model output alone.
	"""
	linear_matrix = numpy.asarray(affine_matrix, dtype = numpy.float64)[:2, :2]
	determinant = abs(float(numpy.linalg.det(linear_matrix)))

	if determinant <= _EPSILON:
		return 1

	model_scale = determinant ** 0.5

	if model_scale <= _EPSILON:
		return 1

	native_scale = 1.0 / model_scale

	if native_scale <= 1.25:
		return 1

	max_model_dimension = max(1, int(model_size[0]), int(model_size[1]))
	max_boost_by_dimension = max(1, int(max_dimension // max_model_dimension))
	boost = int(numpy.ceil(native_scale))
	return int(max(1, min(boost, max_boost, max_boost_by_dimension)))


def scale_affine_matrix(affine_matrix : Matrix, scale : float) -> Matrix:
	return (numpy.asarray(affine_matrix, dtype = numpy.float64) * float(scale)).astype(numpy.float64)


def restore_crop_vision_frame(source_vision_frame : VisionFrame, enhanced_vision_frame : VisionFrame, mask : Optional[Mask] = None, texture_strength : float = 0.0, color_match : float = 0.0, mask_feather : float = 0.0) -> Tuple[VisionFrame, Optional[Mask]]:
	restored_vision_frame = enhanced_vision_frame

	if color_match > 0:
		restored_vision_frame = match_face_color(source_vision_frame, restored_vision_frame, mask, color_match)

	if texture_strength > 0:
		restored_vision_frame = preserve_skin_texture(source_vision_frame, restored_vision_frame, mask, texture_strength, resolve_detail_sigma(source_vision_frame.shape))

	if mask is not None and mask_feather > 0:
		mask = feather_mask(mask, resolve_feather_radius(source_vision_frame.shape, mask_feather))

	return restored_vision_frame, mask
