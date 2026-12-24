import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy
from numpy.typing import NDArray

from facefusion.types import BoundingBox, Embedding, Face, FaceLandmarkSet, Mask, VisionFrame

FLOW_MAX_DIMENSION = 1024
TEMPORAL_FRAME_MAX_GAP = 8
TEMPORAL_TRACK_MAX_IDLE = 256
TRACK_MATCH_IOU = 0.15
_EPSILON = 1e-6


def to_grayscale(vision_frame : VisionFrame) -> VisionFrame:
	if vision_frame.ndim == 2:
		return vision_frame
	if vision_frame.shape[2] == 4:
		vision_frame = vision_frame[:, :, :3]
	return cv2.cvtColor(vision_frame, cv2.COLOR_BGR2GRAY)


def calculate_dis_optical_flow(current_gray : VisionFrame, previous_gray : VisionFrame) -> VisionFrame:
	try:
		optical_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
		optical_flow = optical_flow.calc(current_gray, previous_gray, None)
		return optical_flow
	except (AttributeError, cv2.error):
		return cv2.calcOpticalFlowFarneback(current_gray, previous_gray, None, 0.5, 3, 21, 3, 5, 1.1, 0)


def compute_motion_field(previous_vision_frame : VisionFrame, current_vision_frame : VisionFrame) -> VisionFrame:
	"""
	Estimates a per-pixel backward motion field between two equally sized frames.

	The returned field maps coordinates of the current frame to the matching
	coordinates of the previous frame, so ``warp_with_motion_field`` can pull the
	previous frame (or a mask) into the current frame geometry.
	"""
	previous_gray = to_grayscale(previous_vision_frame)
	current_gray = to_grayscale(current_vision_frame)
	height, width = previous_gray.shape[:2]
	flow_scale = 1.0

	if max(height, width) > FLOW_MAX_DIMENSION:
		flow_scale = FLOW_MAX_DIMENSION / max(height, width)
		flow_size = (max(1, int(round(width * flow_scale))), max(1, int(round(height * flow_scale))))
		previous_gray = cv2.resize(previous_gray, flow_size, interpolation = cv2.INTER_AREA)
		current_gray = cv2.resize(current_gray, flow_size, interpolation = cv2.INTER_AREA)

	motion_field = calculate_dis_optical_flow(current_gray, previous_gray).astype(numpy.float32)

	if flow_scale != 1.0:
		flow_x = cv2.resize(motion_field[:, :, 0], (width, height), interpolation = cv2.INTER_LINEAR)
		flow_y = cv2.resize(motion_field[:, :, 1], (width, height), interpolation = cv2.INTER_LINEAR)
		motion_field = numpy.stack([ flow_x / flow_scale, flow_y / flow_scale ], axis = -1)

	return motion_field.astype(numpy.float32)


def warp_with_motion_field(vision_frame : VisionFrame, motion_field : VisionFrame) -> VisionFrame:
	height, width = vision_frame.shape[:2]
	grid_x, grid_y = numpy.meshgrid(
		numpy.arange(width, dtype = numpy.float32),
		numpy.arange(height, dtype = numpy.float32)
	)
	map_x = grid_x + motion_field[:, :, 0]
	map_y = grid_y + motion_field[:, :, 1]
	return cv2.remap(vision_frame, map_x, map_y, cv2.INTER_LINEAR, borderMode = cv2.BORDER_REPLICATE)


def blend_points(previous_points : Optional[NDArray], current_points : NDArray, consistency : float) -> NDArray:
	if consistency <= 0 or previous_points is None or numpy.shape(previous_points) != numpy.shape(current_points):
		return current_points

	previous_points = numpy.asarray(previous_points, dtype = numpy.float64)
	current_points = numpy.asarray(current_points, dtype = numpy.float64)
	blended_points = previous_points * consistency + current_points * (1 - consistency)
	return blended_points.astype(numpy.asarray(current_points).dtype)


def smooth_face(previous_face : Optional[Face], current_face : Face, consistency : float) -> Face:
	if not previous_face or consistency <= 0:
		return current_face

	landmark_set : FaceLandmarkSet =\
	{
		'5': blend_points(previous_face.landmark_set.get('5'), current_face.landmark_set.get('5'), consistency),
		'5/68': blend_points(previous_face.landmark_set.get('5/68'), current_face.landmark_set.get('5/68'), consistency),
		'68': blend_points(previous_face.landmark_set.get('68'), current_face.landmark_set.get('68'), consistency),
		'68/5': blend_points(previous_face.landmark_set.get('68/5'), current_face.landmark_set.get('68/5'), consistency)
	}
	bounding_box = blend_points(previous_face.bounding_box, current_face.bounding_box, consistency)
	return current_face._replace(bounding_box = bounding_box, landmark_set = landmark_set)


def lock_face_identity(anchor_embedding : Optional[Embedding], anchor_embedding_norm : Optional[Embedding], current_face : Face, lock_strength : float) -> Tuple[Face, Optional[Embedding], Optional[Embedding]]:
	if lock_strength <= 0:
		return current_face, anchor_embedding, anchor_embedding_norm

	current_embedding = numpy.asarray(current_face.embedding, dtype = numpy.float64)
	current_embedding_norm = numpy.asarray(current_face.embedding_norm, dtype = numpy.float64)

	if anchor_embedding is None or anchor_embedding.shape != current_embedding.shape:
		locked_embedding = current_embedding.copy()
		locked_embedding_norm = current_embedding_norm.copy()
	else:
		locked_embedding = anchor_embedding * lock_strength + current_embedding * (1 - lock_strength)

		if anchor_embedding_norm is not None and anchor_embedding_norm.shape == current_embedding_norm.shape:
			locked_embedding_norm = anchor_embedding_norm * lock_strength + current_embedding_norm * (1 - lock_strength)
		else:
			locked_embedding_norm = current_embedding_norm.copy()

	norm_value = float(numpy.linalg.norm(locked_embedding_norm))

	if norm_value > _EPSILON:
		locked_embedding_norm = locked_embedding_norm / norm_value

	locked_face = current_face._replace(embedding = locked_embedding, embedding_norm = locked_embedding_norm)
	return locked_face, locked_embedding, locked_embedding_norm


def smooth_mask(previous_mask : Optional[Mask], current_mask : Mask, motion_field : Optional[VisionFrame], consistency : float) -> Mask:
	current_mask = numpy.asarray(current_mask, dtype = numpy.float32)

	if consistency <= 0 or previous_mask is None:
		return current_mask

	previous_mask = numpy.asarray(previous_mask, dtype = numpy.float32)

	if previous_mask.shape != current_mask.shape:
		return current_mask

	if motion_field is not None:
		previous_mask = warp_with_motion_field(previous_mask, motion_field)

	smoothed_mask = previous_mask * consistency + current_mask * (1 - consistency)
	return numpy.clip(smoothed_mask, 0, 1).astype(numpy.float32)


def calculate_bounding_box_iou(bounding_box_a : Sequence[float], bounding_box_b : Sequence[float]) -> float:
	x1 = max(float(bounding_box_a[0]), float(bounding_box_b[0]))
	y1 = max(float(bounding_box_a[1]), float(bounding_box_b[1]))
	x2 = min(float(bounding_box_a[2]), float(bounding_box_b[2]))
	y2 = min(float(bounding_box_a[3]), float(bounding_box_b[3]))
	intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
	area_a = max(0.0, float(bounding_box_a[2]) - float(bounding_box_a[0])) * max(0.0, float(bounding_box_a[3]) - float(bounding_box_a[1]))
	area_b = max(0.0, float(bounding_box_b[2]) - float(bounding_box_b[0])) * max(0.0, float(bounding_box_b[3]) - float(bounding_box_b[1]))
	union = area_a + area_b - intersection

	if union <= _EPSILON:
		return 0.0
	return intersection / union


def create_bounding_box_mask(frame_shape : Tuple[int, ...], bounding_box : BoundingBox, padding_ratio : float = 0.15, feather_ratio : float = 0.25) -> Mask:
	height, width = frame_shape[:2]
	frame_mask = numpy.zeros((height, width), dtype = numpy.uint8)
	x1, y1, x2, y2 = [ float(value) for value in numpy.asarray(bounding_box, dtype = numpy.float64).ravel()[:4] ]
	box_width = x2 - x1
	box_height = y2 - y1

	if box_width <= 0 or box_height <= 0:
		return frame_mask.astype(numpy.float32)

	center = (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2)))
	axes = (max(1, int(round(box_width * (0.5 + padding_ratio)))), max(1, int(round(box_height * (0.5 + padding_ratio)))))
	cv2.ellipse(frame_mask, center, axes, 0, 0, 360, 255, -1)
	ellipse_mask = frame_mask.astype(numpy.float32) / 255.0
	feather_sigma = min(axes[0], axes[1]) * feather_ratio * 0.5

	if feather_sigma > 0.5:
		ellipse_mask = cv2.GaussianBlur(ellipse_mask, (0, 0), feather_sigma)

	mask_maximum = float(ellipse_mask.max())

	if mask_maximum > _EPSILON:
		ellipse_mask = ellipse_mask / mask_maximum

	return ellipse_mask.clip(0, 1).astype(numpy.float32)


def composite_frames(base_vision_frame : VisionFrame, overlay_vision_frame : VisionFrame, mask : Optional[Mask] = None, strength : float = 1.0) -> VisionFrame:
	if strength <= 0:
		return base_vision_frame

	if base_vision_frame.shape != overlay_vision_frame.shape:
		return base_vision_frame

	base_float = base_vision_frame.astype(numpy.float32)
	overlay_float = overlay_vision_frame.astype(numpy.float32)

	if mask is None:
		blended_frame = base_float * (1 - strength) + overlay_float * strength
	else:
		alpha_mask = numpy.asarray(mask, dtype = numpy.float32)

		if alpha_mask.ndim == 3:
			alpha_mask = alpha_mask[:, :, 0]
		if alpha_mask.shape[:2] != base_float.shape[:2]:
			alpha_mask = cv2.resize(alpha_mask, (base_float.shape[1], base_float.shape[0]), interpolation = cv2.INTER_LINEAR)

		alpha_mask = numpy.clip(alpha_mask, 0, 1) * strength
		blended_frame = base_float * (1 - alpha_mask[:, :, None]) + overlay_float * alpha_mask[:, :, None]

	blended_frame = numpy.clip(blended_frame, 0, 255).round()
	return blended_frame.astype(numpy.uint8)


def compute_flicker_score(previous_vision_frame : Optional[VisionFrame], current_vision_frame : Optional[VisionFrame], mask : Optional[Mask] = None) -> float:
	if previous_vision_frame is None or current_vision_frame is None:
		return 0.0
	if previous_vision_frame.shape[:2] != current_vision_frame.shape[:2]:
		return 0.0

	previous_gray = to_grayscale(previous_vision_frame).astype(numpy.float32)
	current_gray = to_grayscale(current_vision_frame).astype(numpy.float32)
	absolute_difference = numpy.abs(current_gray - previous_gray)

	if mask is not None:
		alpha_mask = numpy.asarray(mask, dtype = numpy.float32)

		if alpha_mask.ndim == 3:
			alpha_mask = alpha_mask[:, :, 0]
		if alpha_mask.shape[:2] != absolute_difference.shape[:2]:
			alpha_mask = cv2.resize(alpha_mask, (absolute_difference.shape[1], absolute_difference.shape[0]), interpolation = cv2.INTER_LINEAR)

		alpha_mask = numpy.clip(alpha_mask, 0, 1)
		mask_weight = float(alpha_mask.sum())

		if mask_weight > _EPSILON:
			return float((absolute_difference * alpha_mask).sum() / mask_weight / 255.0)

	return float(absolute_difference.mean() / 255.0)


@dataclass
class TemporalFrameState:
	frame_number : int = -1
	raw_vision_frame : Optional[VisionFrame] = None
	result_vision_frame : Optional[VisionFrame] = None
	flicker_score : float = 0.0


@dataclass
class TemporalTrackState:
	frame_number : int = -1
	assigned_frame_number : int = -1
	mask_frame_number : int = -1
	bounding_box : Optional[NDArray] = None
	face : Optional[Face] = None
	masks : Dict[str, Mask] = field(default_factory = dict)
	mask_frame_numbers : Dict[str, int] = field(default_factory = dict)
	anchor_embedding : Optional[Embedding] = None
	anchor_embedding_norm : Optional[Embedding] = None


class TemporalFrameContext:
	def __init__(self, stabilizer : 'TemporalStabilizer', processor : str, frame_number : int, raw_vision_frame : Optional[VisionFrame], consistency : float, previous_snapshot : Optional[Tuple[int, Optional[VisionFrame], Optional[VisionFrame]]] = None) -> None:
		self.stabilizer = stabilizer
		self.processor = processor
		self.frame_number = int(frame_number)
		self.raw_vision_frame = raw_vision_frame
		self.consistency = float(consistency)
		self.previous_result_vision_frame : Optional[VisionFrame] = None
		self.motion_field : Optional[VisionFrame] = None
		self.is_linked = False
		self.result_vision_frame : Optional[VisionFrame] = None
		self.flicker_score = 0.0
		self._finished = False

		if previous_snapshot is not None and raw_vision_frame is not None:
			previous_frame_number, previous_raw_vision_frame, previous_result_vision_frame = previous_snapshot
			is_in_gap = 0 < self.frame_number - previous_frame_number <= TEMPORAL_FRAME_MAX_GAP
			is_same_shape = previous_raw_vision_frame is not None and previous_result_vision_frame is not None and previous_raw_vision_frame.shape == raw_vision_frame.shape and previous_result_vision_frame.shape == raw_vision_frame.shape

			if is_in_gap and is_same_shape:
				self.is_linked = True
				self.previous_result_vision_frame = previous_result_vision_frame

				if self.consistency > 0:
					self.motion_field = compute_motion_field(previous_raw_vision_frame, raw_vision_frame)

	def stabilize_result(self, result_vision_frame : VisionFrame, mask : Optional[Mask] = None, strength : Optional[float] = None) -> VisionFrame:
		self.result_vision_frame = result_vision_frame
		stabilize_strength = self.consistency if strength is None else float(strength)

		if stabilize_strength <= 0 or self.previous_result_vision_frame is None or self.motion_field is None:
			return result_vision_frame

		warped_previous_frame = warp_with_motion_field(self.previous_result_vision_frame, self.motion_field)
		self.result_vision_frame = composite_frames(result_vision_frame, warped_previous_frame, mask, stabilize_strength)
		return self.result_vision_frame

	def finish(self, result_vision_frame : Optional[VisionFrame] = None, mask : Optional[Mask] = None) -> float:
		if self._finished:
			return self.flicker_score

		self._finished = True

		if result_vision_frame is not None:
			self.result_vision_frame = result_vision_frame
		if self.previous_result_vision_frame is not None and self.result_vision_frame is not None:
			self.flicker_score = compute_flicker_score(self.previous_result_vision_frame, self.result_vision_frame, mask)

		self.stabilizer.commit_frame(self)
		return self.flicker_score


class TemporalStabilizer:
	"""
	Track level and frame level temporal state shared between processor runs.

	All public methods are thread safe. Frames may arrive out of order because the
	video workflows process temporary frames with a thread pool; state only moves
	forward in time and any late frame falls back to unlinked (single frame)
	handling until it catches up.
	"""

	def __init__(self) -> None:
		self._lock = threading.RLock()
		self._frame_states : Dict[str, TemporalFrameState] = {}
		self._track_states : Dict[str, TemporalTrackState] = {}
		self._track_counters : Dict[str, int] = {}

	def begin_frame(self, processor : str, frame_number : int, raw_vision_frame : Optional[VisionFrame] = None, consistency : float = 0.0) -> TemporalFrameContext:
		with self._lock:
			self.prune_tracks(frame_number)
			frame_state = self._frame_states.get(processor)
			previous_snapshot = None

			if frame_state is not None:
				previous_snapshot = (frame_state.frame_number, frame_state.raw_vision_frame, frame_state.result_vision_frame)

		return TemporalFrameContext(self, processor, frame_number, raw_vision_frame, consistency, previous_snapshot)

	def commit_frame(self, context : TemporalFrameContext) -> None:
		with self._lock:
			frame_state = self._frame_states.get(context.processor)

			if frame_state is None:
				frame_state = TemporalFrameState()
				self._frame_states[context.processor] = frame_state

			if context.frame_number >= frame_state.frame_number:
				frame_state.frame_number = context.frame_number
				frame_state.raw_vision_frame = context.raw_vision_frame
				frame_state.result_vision_frame = context.result_vision_frame
				frame_state.flicker_score = context.flicker_score

	def assign_track_keys(self, processor : str, frame_number : int, bounding_boxes : Sequence[BoundingBox], frame_shape : Tuple[int, ...]) -> List[str]:
		height, width = frame_shape[:2]
		prefix = processor + ':'
		assigned_keys : List[str] = []

		with self._lock:
			self.prune_tracks(frame_number)
			active_keys = []

			for full_key, track_state in self._track_states.items():
				if full_key.startswith(prefix) and track_state.bounding_box is not None:
					if 0 <= frame_number - track_state.assigned_frame_number <= TEMPORAL_FRAME_MAX_GAP:
						active_keys.append(full_key)

			used_keys = set()

			for bounding_box in bounding_boxes:
				bounding_box_array = numpy.asarray(bounding_box, dtype = numpy.float64).ravel()[:4]
				normalized_bounding_box = numpy.array(
				[
					bounding_box_array[0] / max(1, width),
					bounding_box_array[1] / max(1, height),
					bounding_box_array[2] / max(1, width),
					bounding_box_array[3] / max(1, height)
				], dtype = numpy.float64)
				best_key = None
				best_overlap = TRACK_MATCH_IOU

				for active_key in active_keys:
					if active_key in used_keys:
						continue

					overlap = calculate_bounding_box_iou(normalized_bounding_box, self._track_states.get(active_key).bounding_box)

					if overlap > best_overlap:
						best_overlap = overlap
						best_key = active_key

				if best_key is None:
					track_counter = self._track_counters.get(processor, 0)
					self._track_counters[processor] = track_counter + 1
					best_key = prefix + str(track_counter)

					if best_key not in self._track_states:
						self._track_states[best_key] = TemporalTrackState()

				used_keys.add(best_key)
				track_state = self._track_states[best_key]

				if frame_number >= track_state.assigned_frame_number:
					track_state.assigned_frame_number = frame_number
					track_state.bounding_box = normalized_bounding_box

				assigned_keys.append(best_key)

		return assigned_keys

	def stabilize_face(self, track_key : str, frame_number : int, face : Face, consistency : float = 0.0, identity_lock : float = 0.0) -> Face:
		with self._lock:
			self.prune_tracks(frame_number)
			track_state = self._track_states.get(track_key)
			is_linked = track_state is not None and 0 < frame_number - track_state.frame_number <= TEMPORAL_FRAME_MAX_GAP
			stabilized_face = face

			if is_linked and consistency > 0 and track_state.face is not None:
				stabilized_face = smooth_face(track_state.face, face, consistency)

			anchor_embedding = track_state.anchor_embedding if track_state is not None else None
			anchor_embedding_norm = track_state.anchor_embedding_norm if track_state is not None else None

			if anchor_embedding is None:
				stabilized_face, anchor_embedding, anchor_embedding_norm = lock_face_identity(None, None, stabilized_face, identity_lock)
			else:
				stabilized_face, _, _ = lock_face_identity(anchor_embedding, anchor_embedding_norm, stabilized_face, identity_lock)

			if track_state is None:
				track_state = TemporalTrackState()
				self._track_states[track_key] = track_state

			if frame_number >= track_state.frame_number:
				track_state.frame_number = frame_number
				track_state.face = stabilized_face
				track_state.anchor_embedding = anchor_embedding
				track_state.anchor_embedding_norm = anchor_embedding_norm

			return stabilized_face

	def stabilize_mask(self, track_key : str, frame_number : int, mask : Mask, mask_kind : str = 'mask', motion_field : Optional[VisionFrame] = None, consistency : float = 0.0) -> Mask:
		with self._lock:
			self.prune_tracks(frame_number)
			track_state = self._track_states.get(track_key)
			previous_mask_frame_number = track_state.mask_frame_numbers.get(mask_kind, -1) if track_state is not None else -1
			is_linked = track_state is not None and 0 < frame_number - previous_mask_frame_number <= TEMPORAL_FRAME_MAX_GAP
			previous_mask = track_state.masks.get(mask_kind) if is_linked else None
			stabilized_mask = smooth_mask(previous_mask, mask, motion_field, consistency)

			if track_state is None:
				track_state = TemporalTrackState()
				self._track_states[track_key] = track_state

			if frame_number >= previous_mask_frame_number:
				track_state.masks[mask_kind] = stabilized_mask
				track_state.mask_frame_numbers[mask_kind] = frame_number
				track_state.mask_frame_number = max(track_state.mask_frame_number, frame_number)

			return stabilized_mask

	def prune_tracks(self, frame_number : int) -> None:
		stale_track_keys =\
		[
			track_key for track_key, track_state in self._track_states.items()
			if max(track_state.frame_number, track_state.assigned_frame_number, track_state.mask_frame_number) >= 0 and frame_number - max(track_state.frame_number, track_state.assigned_frame_number, track_state.mask_frame_number) > TEMPORAL_TRACK_MAX_IDLE
		]

		for stale_track_key in stale_track_keys:
			del self._track_states[stale_track_key]

	def get_flicker_score(self, processor : str) -> float:
		with self._lock:
			frame_state = self._frame_states.get(processor)
			return frame_state.flicker_score if frame_state is not None else 0.0

	def get_track_count(self, processor : Optional[str] = None) -> int:
		with self._lock:
			if processor is None:
				return len(self._track_states)
			prefix = processor + ':'
			return len([ track_key for track_key in self._track_states if track_key.startswith(prefix) ])

	def reset(self) -> None:
		with self._lock:
			self._frame_states.clear()
			self._track_states.clear()
			self._track_counters.clear()


TEMPORAL_STABILIZER = TemporalStabilizer()


def get_temporal_stabilizer() -> TemporalStabilizer:
	return TEMPORAL_STABILIZER
