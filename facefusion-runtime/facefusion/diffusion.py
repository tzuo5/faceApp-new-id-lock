import importlib.util
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy

from facefusion import logger, translator
from facefusion.face_helper import warp_face_by_face_landmark_5
from facefusion.types import Face, Mask, VisionFrame

DIFFUSION_KINDS = ( 'instantid', 'pulid', 'ip_adapter', 'supir' )
DIFFUSION_TASKS = ( 'identity', 'restoration' )
DEFAULT_PROMPT = 'a high quality photo of a person, detailed natural skin texture, sharp focus, natural lighting'
DEFAULT_NEGATIVE_PROMPT = 'blurry, low quality, low resolution, deformed, cartoon, painting, plastic skin, over-smoothed'
DEFAULT_MODEL_PATH = 'stabilityai/stable-diffusion-xl-base-1.0'
DEFAULT_INSTANTID_REPO_ID = 'InstantX/InstantID'
DEFAULT_INSTANTID_CONTROLNET_SUBFOLDER = 'ControlNetModel'
DEFAULT_INSTANTID_WEIGHT = 'ip-adapter.bin'
DEFAULT_IP_ADAPTER_REPO_ID = 'h94/IP-Adapter'
DEFAULT_IP_ADAPTER_SUBFOLDER = 'sdxl_models'
DEFAULT_IP_ADAPTER_WEIGHT = 'ip-adapter_sdxl.safetensors'

_IDENTITY_SWAPPER : Optional['DiffusionIdentitySwapper'] = None
_IDENTITY_SWAPPER_KEY : Optional['DiffusionConfig'] = None


class DiffusionUnavailableError(RuntimeError):
	pass


@dataclass(frozen = True)
class DiffusionConfig:
	kind : str = 'instantid'
	task : str = 'identity'
	model_path : Optional[str] = None
	controlnet_path : Optional[str] = None
	ip_adapter_path : Optional[str] = None
	device : Optional[str] = None
	steps : int = 25
	guidance_scale : float = 5.0
	strength : float = 0.45
	seed : int = 0
	size : int = 1024
	prompt : str = DEFAULT_PROMPT
	negative_prompt : str = DEFAULT_NEGATIVE_PROMPT
	variant : Optional[str] = None
	controlnet_subfolder : Optional[str] = None
	ip_adapter_subfolder : Optional[str] = None
	ip_adapter_weight : Optional[str] = None
	ip_adapter_image_encoder_folder : Optional[str] = None

	@classmethod
	def from_environment(cls, overrides : Optional[Dict[str, Any]] = None) -> 'DiffusionConfig':
		environment = os.environ.get

		def read_env(name : str) -> Optional[str]:
			value = environment(name)
			return value.strip() if value and value.strip() else None

		kind = (environment('FACEFUSION_DIFFUSION_KIND') or 'instantid').strip().lower()
		if kind == 'instantid':
			default_controlnet_path = DEFAULT_INSTANTID_REPO_ID
			default_ip_adapter_path = DEFAULT_INSTANTID_REPO_ID
		elif kind in [ 'ip_adapter', 'pulid' ]:
			default_controlnet_path = None
			default_ip_adapter_path = DEFAULT_IP_ADAPTER_REPO_ID
		else:
			default_controlnet_path = None
			default_ip_adapter_path = None

		values : Dict[str, Any] =\
		{
			'kind': kind,
			'task': (environment('FACEFUSION_DIFFUSION_TASK') or 'identity').strip().lower(),
			'model_path': read_env('FACEFUSION_DIFFUSION_MODEL_PATH') or DEFAULT_MODEL_PATH,
			'controlnet_path': read_env('FACEFUSION_DIFFUSION_CONTROLNET_PATH') or default_controlnet_path,
			'ip_adapter_path': read_env('FACEFUSION_DIFFUSION_IP_ADAPTER_PATH') or default_ip_adapter_path,
			'device': read_env('FACEFUSION_DIFFUSION_DEVICE'),
			'steps': int(environment('FACEFUSION_DIFFUSION_STEPS') or 25),
			'guidance_scale': float(environment('FACEFUSION_DIFFUSION_GUIDANCE_SCALE') or 5.0),
			'strength': float(environment('FACEFUSION_DIFFUSION_STRENGTH') or 0.45),
			'seed': int(environment('FACEFUSION_DIFFUSION_SEED') or 0),
			'size': int(environment('FACEFUSION_DIFFUSION_SIZE') or 1024),
			'prompt': read_env('FACEFUSION_DIFFUSION_PROMPT') or DEFAULT_PROMPT,
			'negative_prompt': read_env('FACEFUSION_DIFFUSION_NEGATIVE_PROMPT') or DEFAULT_NEGATIVE_PROMPT,
			'variant': read_env('FACEFUSION_DIFFUSION_VARIANT'),
			'controlnet_subfolder': read_env('FACEFUSION_DIFFUSION_CONTROLNET_SUBFOLDER'),
			'ip_adapter_subfolder': read_env('FACEFUSION_DIFFUSION_IP_ADAPTER_SUBFOLDER'),
			'ip_adapter_weight': read_env('FACEFUSION_DIFFUSION_IP_ADAPTER_WEIGHT'),
			'ip_adapter_image_encoder_folder': read_env('FACEFUSION_DIFFUSION_IP_ADAPTER_IMAGE_ENCODER_FOLDER')
		}

		if overrides:
			values.update({ key: value for key, value in overrides.items() if value is not None })

		return cls(**values)


def has_package(package_name : str) -> bool:
	try:
		return importlib.util.find_spec(package_name) is not None
	except (ImportError, ValueError):
		return False


def is_hf_repo_id(value : Optional[str]) -> bool:
	if not value:
		return False
	value = value.strip()
	if not value or '\\' in value or value.startswith(( '/', './', '../', '~' )):
		return False
	if re.match(r'^[A-Za-z]:', value):
		return False
	parts = value.split('/')
	if len(parts) != 2:
		return False
	return all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', part) is not None for part in parts)


def is_existing_or_repo(value : Optional[str]) -> bool:
	return bool(value) and (os.path.exists(value) or is_hf_repo_id(value))


def is_diffusion_available() -> bool:
	return all(has_package(package_name) for package_name in ( 'torch', 'diffusers', 'PIL', 'transformers', 'accelerate', 'huggingface_hub' ))


def resolve_config_problems(config : DiffusionConfig) -> List[str]:
	problems = []

	if config.kind not in DIFFUSION_KINDS:
		problems.append('unsupported diffusion kind "' + str(config.kind) + '" (expected one of: ' + ', '.join(DIFFUSION_KINDS) + ')')
	if config.task not in DIFFUSION_TASKS:
		problems.append('unsupported diffusion task "' + str(config.task) + '" (expected one of: ' + ', '.join(DIFFUSION_TASKS) + ')')
	if not has_package('torch'):
		problems.append('torch is not installed')
	if not has_package('diffusers'):
		problems.append('diffusers is not installed')
	if not has_package('PIL'):
		problems.append('pillow is not installed')
	if not has_package('transformers'):
		problems.append('transformers is not installed')
	if not has_package('accelerate'):
		problems.append('accelerate is not installed')
	if (is_hf_repo_id(config.model_path) or is_hf_repo_id(config.controlnet_path) or is_hf_repo_id(config.ip_adapter_path)) and not has_package('huggingface_hub'):
		problems.append('huggingface_hub is not installed')
	if not config.model_path:
		problems.append('FACEFUSION_DIFFUSION_MODEL_PATH is not set')
	elif not is_existing_or_repo(config.model_path):
		problems.append('diffusion model path does not exist and is not a HF repo id: ' + str(config.model_path))
	if config.kind == 'instantid' and not config.controlnet_path:
		problems.append('FACEFUSION_DIFFUSION_CONTROLNET_PATH is not set for InstantID')
	if config.controlnet_path and not is_existing_or_repo(config.controlnet_path):
		problems.append('controlnet path does not exist and is not a HF repo id: ' + str(config.controlnet_path))
	if config.kind in [ 'instantid', 'pulid', 'ip_adapter' ] and not config.ip_adapter_path:
		problems.append('FACEFUSION_DIFFUSION_IP_ADAPTER_PATH is not set for ' + str(config.kind))
	if config.ip_adapter_path and not is_existing_or_repo(config.ip_adapter_path):
		problems.append('ip adapter path does not exist and is not a HF repo id: ' + str(config.ip_adapter_path))

	return problems


def resolve_pipeline_variant(model_path : Optional[str], explicit_variant : Optional[str] = None) -> Optional[str]:
	"""Use fp16 safetensors for local fp16 checkouts and for remote SDXL repos."""
	if explicit_variant:
		normalized_variant = explicit_variant.strip().lower()
		if normalized_variant in ( 'none', 'off', 'false', '0' ):
			return None
		if normalized_variant != 'auto':
			return explicit_variant.strip()
	if not model_path:
		return None
	model_dir = Path(model_path)
	if model_dir.is_dir() and (model_dir / 'unet' / 'diffusion_pytorch_model.fp16.safetensors').is_file():
		return 'fp16'
	if is_hf_repo_id(model_path):
		return 'fp16'
	return None


def resolve_controlnet_subfolder(controlnet_path : Optional[str], explicit_subfolder : Optional[str] = None) -> Optional[str]:
	if explicit_subfolder:
		return explicit_subfolder.strip()
	if controlnet_path and controlnet_path.strip() == DEFAULT_INSTANTID_REPO_ID:
		return DEFAULT_INSTANTID_CONTROLNET_SUBFOLDER
	return None


def resolve_instantid_adapter_path(config : DiffusionConfig) -> str:
	if not config.ip_adapter_path:
		raise DiffusionUnavailableError('FACEFUSION_DIFFUSION_IP_ADAPTER_PATH is required for InstantID')
	adapter_path = config.ip_adapter_path.strip()
	if not is_hf_repo_id(adapter_path):
		return adapter_path
	weight_name = config.ip_adapter_weight
	if not weight_name and adapter_path == DEFAULT_INSTANTID_REPO_ID:
		weight_name = DEFAULT_INSTANTID_WEIGHT
	if not weight_name:
		raise DiffusionUnavailableError('FACEFUSION_DIFFUSION_IP_ADAPTER_WEIGHT is required for InstantID repo ' + adapter_path)
	try:
		from huggingface_hub import hf_hub_download
		return str(hf_hub_download(repo_id = adapter_path, filename = weight_name))
	except Exception as exception:
		raise DiffusionUnavailableError('failed to download InstantID adapter from ' + adapter_path + ': ' + str(exception)) from exception


def resolve_ip_adapter_source(ip_adapter_path : str, subfolder : Optional[str] = None, weight_name : Optional[str] = None, image_encoder_folder : Optional[str] = None) -> Dict[str, Any]:
	"""Resolve a file, a local repo-like folder or a Hugging Face repo ID to load_ip_adapter kwargs."""
	path = Path(ip_adapter_path)
	if path.is_file():
		return\
		{
			'pretrained_model_name_or_path_or_dict': str(path.parent),
			'subfolder': '',
			'weight_name': weight_name or path.name,
			'image_encoder_folder': image_encoder_folder or 'image_encoder'
		}
	if path.is_dir():
		candidates : List[Any] = []
		sdxl_path = path / 'sdxl_models'
		if sdxl_path.is_dir():
			candidates.append((sdxl_path, 'sdxl_models'))
		candidates.append((path, ''))
		for directory, candidate_subfolder in candidates:
			if weight_name:
				candidate_file = directory / weight_name
				if not candidate_file.is_file():
					continue
				weight_file = candidate_file
			else:
				weight_files = sorted([ file for file in directory.iterdir() if file.is_file() and file.name.endswith(( '.safetensors', '.bin' )) ])
				if not weight_files:
					continue
				preferred_files = [ file for file in weight_files if file.name.startswith(( 'ip-adapter_sdxl', 'ip-adapter-plus-face_sdxl', 'ip-adapter-plus_sdxl' )) ]
				weight_file = preferred_files[0] if preferred_files else weight_files[0]
			resolved_image_encoder_folder = image_encoder_folder
			if resolved_image_encoder_folder is None:
				resolved_image_encoder_folder = 'image_encoder'
				if not (directory / resolved_image_encoder_folder).is_dir() and (path / 'models' / resolved_image_encoder_folder).is_dir():
					resolved_image_encoder_folder = 'models/image_encoder'
			return\
			{
				'pretrained_model_name_or_path_or_dict': str(path),
				'subfolder': candidate_subfolder,
				'weight_name': weight_file.name,
				'image_encoder_folder': resolved_image_encoder_folder
			}
	if is_hf_repo_id(ip_adapter_path):
		return\
		{
			'pretrained_model_name_or_path_or_dict': ip_adapter_path.strip(),
			'subfolder': subfolder if subfolder is not None else DEFAULT_IP_ADAPTER_SUBFOLDER,
			'weight_name': weight_name or DEFAULT_IP_ADAPTER_WEIGHT,
			'image_encoder_folder': image_encoder_folder if image_encoder_folder is not None else 'image_encoder'
		}
	raise DiffusionUnavailableError('no IP-Adapter weight found at: ' + str(ip_adapter_path))


def attach_ip_adapter(pipeline : Any, ip_adapter_path : str, subfolder : Optional[str] = None, weight_name : Optional[str] = None, image_encoder_folder : Optional[str] = None) -> None:
	source = resolve_ip_adapter_source(ip_adapter_path, subfolder, weight_name, image_encoder_folder)
	try:
		pipeline.load_ip_adapter(
			source.get('pretrained_model_name_or_path_or_dict'),
			subfolder = source.get('subfolder'),
			weight_name = source.get('weight_name'),
			image_encoder_folder = source.get('image_encoder_folder')
		)
		pipeline.set_ip_adapter_scale(0.8)
	except Exception as exception:
		raise DiffusionUnavailableError('failed to load IP-Adapter from ' + str(ip_adapter_path) + ': ' + str(exception)) from exception


class DiffusionBackend:
	def inject_identity(self, source_face : Face, target_face : Face, source_vision_frame : VisionFrame, target_crop_vision_frame : VisionFrame) -> VisionFrame:
		raise NotImplementedError

	def restore_face(self, crop_vision_frame : VisionFrame, mask : Optional[Mask] = None) -> VisionFrame:
		raise NotImplementedError


class TorchDiffusionBackend(DiffusionBackend):
	"""
	Diffusers based identity injection (InstantID, PuLID / IP-Adapter) and
	restoration backend. Everything is loaded lazily so importing FaceFusion does
	not require torch or diffusers unless a diffusion model is actually selected.
	"""

	def __init__(self, config : DiffusionConfig) -> None:
		problems = resolve_config_problems(config)

		if problems:
			raise DiffusionUnavailableError('diffusion backend unavailable: ' + '; '.join(problems))

		self.config = config
		self._torch = None
		self._identity_pipeline = None
		self._restoration_pipeline = None

	def import_torch(self) -> Any:
		if self._torch is None:
			try:
				import torch
			except ImportError as exception:
				raise DiffusionUnavailableError('torch is not installed') from exception
			self._torch = torch
		return self._torch

	def resolve_device(self) -> str:
		if self.config.device:
			return self.config.device

		torch = self.import_torch()
		return 'cuda' if torch.cuda.is_available() else 'cpu'

	def resolve_dtype(self) -> Any:
		torch = self.import_torch()
		return torch.float16 if self.resolve_device().startswith('cuda') else torch.float32

	def load_identity_pipeline(self) -> Any:
		if self._identity_pipeline is not None:
			return self._identity_pipeline

		device = self.resolve_device()
		dtype = self.resolve_dtype()
		config = self.config
		variant = resolve_pipeline_variant(config.model_path, config.variant)
		pipeline_kwargs : Dict[str, Any] =\
		{
			'torch_dtype': dtype
		}
		if variant:
			pipeline_kwargs['variant'] = variant

		try:
			model_ref = (config.model_path or '').strip()
			if config.kind == 'instantid':
				controlnet_ref = (config.controlnet_path or '').strip()
				if not controlnet_ref:
					raise DiffusionUnavailableError('FACEFUSION_DIFFUSION_CONTROLNET_PATH is required for InstantID')
				if not config.ip_adapter_path:
					raise DiffusionUnavailableError('FACEFUSION_DIFFUSION_IP_ADAPTER_PATH is required for InstantID')
				from diffusers import ControlNetModel
				from facefusion.instantid import StableDiffusionXLInstantIDPipeline
				controlnet_kwargs : Dict[str, Any] =\
				{
					'torch_dtype': dtype
				}
				if is_hf_repo_id(controlnet_ref):
					controlnet_subfolder = resolve_controlnet_subfolder(controlnet_ref, config.controlnet_subfolder)
					if controlnet_subfolder:
						controlnet_kwargs['subfolder'] = controlnet_subfolder
				controlnet = ControlNetModel.from_pretrained(controlnet_ref, **controlnet_kwargs)
				pipeline = StableDiffusionXLInstantIDPipeline.from_pretrained(model_ref, controlnet = controlnet, **pipeline_kwargs)
				pipeline = pipeline.to(device)
				pipeline.load_ip_adapter_instantid(resolve_instantid_adapter_path(config), scale = 0.8)
			else:
				from diffusers import AutoPipelineForImage2Image
				pipeline = AutoPipelineForImage2Image.from_pretrained(model_ref, **pipeline_kwargs)
				if config.ip_adapter_path:
					attach_ip_adapter(
						pipeline,
						config.ip_adapter_path.strip(),
						subfolder = config.ip_adapter_subfolder,
						weight_name = config.ip_adapter_weight,
						image_encoder_folder = config.ip_adapter_image_encoder_folder
					)
				pipeline = pipeline.to(device)

			if hasattr(pipeline, 'set_progress_bar_config'):
				pipeline.set_progress_bar_config(disable = True)

			if hasattr(pipeline, 'enable_vae_tiling'):
				pipeline.enable_vae_tiling()

			if config.kind == 'instantid' and hasattr(pipeline, 'set_ip_adapter_scale'):
				pipeline.set_ip_adapter_scale(0.8)
		except DiffusionUnavailableError:
			raise
		except Exception as exception:
			raise DiffusionUnavailableError('failed to load diffusion pipeline from ' + str(config.model_path) + ': ' + str(exception)) from exception

		self._identity_pipeline = pipeline
		return pipeline

	def load_restoration_pipeline(self) -> Any:
		if self._restoration_pipeline is not None:
			return self._restoration_pipeline

		device = self.resolve_device()
		dtype = self.resolve_dtype()
		variant = resolve_pipeline_variant(self.config.model_path, self.config.variant)
		pipeline_kwargs : Dict[str, Any] =\
		{
			'torch_dtype': dtype
		}
		if variant:
			pipeline_kwargs['variant'] = variant

		try:
			from diffusers import AutoPipelineForImage2Image
			pipeline = AutoPipelineForImage2Image.from_pretrained((self.config.model_path or '').strip(), **pipeline_kwargs)
			pipeline = pipeline.to(device)

			if hasattr(pipeline, 'set_progress_bar_config'):
				pipeline.set_progress_bar_config(disable = True)

			if hasattr(pipeline, 'enable_vae_tiling'):
				pipeline.enable_vae_tiling()
		except DiffusionUnavailableError:
			raise
		except Exception as exception:
			raise DiffusionUnavailableError('failed to load restoration pipeline from ' + str(self.config.model_path) + ': ' + str(exception)) from exception

		self._restoration_pipeline = pipeline
		return pipeline

	def create_generator(self) -> Any:
		torch = self.import_torch()
		device = self.resolve_device()
		generator = torch.Generator(device = 'cpu' if device.startswith('cuda') else device)
		generator.manual_seed(self.config.seed)
		return generator

	def create_control_image(self, target_face : Face, target_size : int) -> Optional[Any]:
		from PIL import Image
		# InstantID IdentityNet expects five face keypoints drawn as colored sticks on a black canvas.
		control_image = numpy.zeros((target_size, target_size, 3), dtype = numpy.uint8)
		face_landmark_5 = numpy.asarray(target_face.landmark_set.get('5'), dtype = numpy.float32)
		box_center = (face_landmark_5.min(axis = 0) + face_landmark_5.max(axis = 0)) / 2.0
		box_size = numpy.maximum(face_landmark_5.max(axis = 0) - face_landmark_5.min(axis = 0), 1.0)
		normalized_points = (face_landmark_5 - box_center) / box_size * (target_size * 0.5) + target_size * 0.5
		color_list = [ (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255) ]
		limb_sequence = [ (0, 2), (1, 2), (3, 2), (4, 2) ]
		stick_width = max(1, target_size // 128)

		for limb_start, limb_end in limb_sequence:
			color = color_list[limb_start]
			start_point = normalized_points[limb_start]
			end_point = normalized_points[limb_end]
			length = float(numpy.linalg.norm(start_point - end_point)) / 2.0
			angle = float(numpy.degrees(numpy.arctan2(end_point[1] - start_point[1], end_point[0] - start_point[0])))
			polygon = cv2.ellipse2Poly(
				(int(round((start_point[0] + end_point[0]) / 2.0)), int(round((start_point[1] + end_point[1]) / 2.0))),
				(max(1, int(round(length))), stick_width),
				int(round(angle)),
				0,
				360,
				1
			)
			cv2.fillConvexPoly(control_image, polygon, color)

		control_image = (control_image.astype(numpy.float32) * 0.6).astype(numpy.uint8)
		radius = max(2, target_size // 64)

		for point_index, point in enumerate(normalized_points):
			point_tuple = (int(round(point[0])), int(round(point[1])))
			cv2.circle(control_image, point_tuple, radius, color_list[point_index], -1)

		return Image.fromarray(control_image)

	def resolve_source_image(self, source_face : Face, source_vision_frame : VisionFrame) -> Any:
		from PIL import Image
		source_crop_vision_frame, _ = warp_face_by_face_landmark_5(source_vision_frame, source_face.landmark_set.get('5/68'), 'ffhq_512', (512, 512))
		return Image.fromarray(cv2.cvtColor(source_crop_vision_frame, cv2.COLOR_BGR2RGB))

	def inject_identity(self, source_face : Face, target_face : Face, source_vision_frame : VisionFrame, target_crop_vision_frame : VisionFrame) -> VisionFrame:
		from PIL import Image
		pipeline = self.load_identity_pipeline()
		config = self.config
		target_size = (int(config.size), int(config.size))
		source_image = self.resolve_source_image(source_face, source_vision_frame)
		target_crop = cv2.resize(target_crop_vision_frame, target_size, interpolation = cv2.INTER_LANCZOS4 if target_crop_vision_frame.shape[0] < target_size[0] else cv2.INTER_AREA)
		target_image = Image.fromarray(cv2.cvtColor(target_crop, cv2.COLOR_BGR2RGB))
		generator = self.create_generator()

		if config.kind == 'instantid':
			source_embedding = getattr(source_face, 'embedding_norm', None)
			if source_embedding is None:
				source_embedding = getattr(source_face, 'embedding', None)
			if source_embedding is None:
				raise DiffusionUnavailableError('source face embedding is missing for InstantID')
			image_embeds = numpy.asarray(source_embedding, dtype = numpy.float32).reshape(-1)
			embedding_norm = float(numpy.linalg.norm(image_embeds))
			if embedding_norm > 0:
				image_embeds = image_embeds / embedding_norm
			pipeline_arguments : Dict[str, Any] =\
			{
				'prompt': config.prompt,
				'negative_prompt': config.negative_prompt,
				'image': self.create_control_image(target_face, target_size[0]),
				'image_embeds': image_embeds,
				'num_inference_steps': max(1, int(config.steps)),
				'guidance_scale': float(config.guidance_scale),
				'generator': generator,
				'controlnet_conditioning_scale': 0.8
			}
		else:
			pipeline_arguments =\
			{
				'prompt': config.prompt,
				'negative_prompt': config.negative_prompt,
				'image': target_image,
				'ip_adapter_image': source_image,
				'num_inference_steps': max(1, int(config.steps)),
				'guidance_scale': float(config.guidance_scale),
				'generator': generator,
				'strength': float(config.strength)
			}

		try:
			result_image = pipeline(**pipeline_arguments).images[0]
		except Exception as exception:
			raise DiffusionUnavailableError('diffusion identity injection failed: ' + str(exception)) from exception

		swapped_crop_vision_frame = cv2.cvtColor(numpy.asarray(result_image.convert('RGB')), cv2.COLOR_RGB2BGR)

		if (swapped_crop_vision_frame.shape[1], swapped_crop_vision_frame.shape[0]) != (target_crop_vision_frame.shape[1], target_crop_vision_frame.shape[0]):
			swapped_crop_vision_frame = cv2.resize(swapped_crop_vision_frame, (target_crop_vision_frame.shape[1], target_crop_vision_frame.shape[0]), interpolation = cv2.INTER_LANCZOS4)

		return numpy.ascontiguousarray(swapped_crop_vision_frame.astype(numpy.uint8))

	def restore_face(self, crop_vision_frame : VisionFrame, mask : Optional[Mask] = None) -> VisionFrame:
		from PIL import Image
		pipeline = self.load_restoration_pipeline()
		config = self.config
		target_size = (int(config.size), int(config.size))
		input_frame = cv2.resize(crop_vision_frame, target_size, interpolation = cv2.INTER_LANCZOS4 if crop_vision_frame.shape[0] < target_size[0] else cv2.INTER_AREA)
		input_image = Image.fromarray(cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB))
		pipeline_arguments : Dict[str, Any] =\
		{
			'prompt': config.prompt,
			'negative_prompt': config.negative_prompt,
			'image': input_image,
			'strength': float(config.strength),
			'num_inference_steps': max(1, int(config.steps)),
			'guidance_scale': float(config.guidance_scale),
			'generator': self.create_generator()
		}

		try:
			result_image = pipeline(**pipeline_arguments).images[0]
		except Exception as exception:
			raise DiffusionUnavailableError('diffusion restoration failed: ' + str(exception)) from exception

		restored_frame = cv2.cvtColor(numpy.asarray(result_image.convert('RGB')), cv2.COLOR_RGB2BGR)

		if (restored_frame.shape[1], restored_frame.shape[0]) != (crop_vision_frame.shape[1], crop_vision_frame.shape[0]):
			restored_frame = cv2.resize(restored_frame, (crop_vision_frame.shape[1], crop_vision_frame.shape[0]), interpolation = cv2.INTER_LANCZOS4)

		if mask is not None:
			alpha_mask = numpy.asarray(mask, dtype = numpy.float32)

			if alpha_mask.ndim == 3:
				alpha_mask = alpha_mask[:, :, 0]
			if alpha_mask.shape[:2] != restored_frame.shape[:2]:
				alpha_mask = cv2.resize(alpha_mask, (restored_frame.shape[1], restored_frame.shape[0]), interpolation = cv2.INTER_LINEAR)

			alpha_mask = numpy.clip(alpha_mask, 0, 1)[:, :, None]
			restored_frame = (crop_vision_frame.astype(numpy.float32) * (1 - alpha_mask) + restored_frame.astype(numpy.float32) * alpha_mask).round().astype(numpy.uint8)

		return numpy.ascontiguousarray(restored_frame.astype(numpy.uint8))


def create_diffusion_backend(config : Optional[DiffusionConfig] = None) -> DiffusionBackend:
	if config is None:
		config = DiffusionConfig.from_environment()
	return TorchDiffusionBackend(config)


class DiffusionIdentitySwapper:
	def __init__(self, backend : Optional[DiffusionBackend] = None, config : Optional[DiffusionConfig] = None) -> None:
		self._config = config or DiffusionConfig.from_environment()
		self._backend = backend

	def get_backend(self) -> DiffusionBackend:
		if self._backend is None:
			self._backend = create_diffusion_backend(self._config)
		return self._backend

	def swap_identity(self, source_face : Face, target_face : Face, source_vision_frame : VisionFrame, target_crop_vision_frame : VisionFrame) -> VisionFrame:
		swapped_crop_vision_frame = self.get_backend().inject_identity(source_face, target_face, source_vision_frame, target_crop_vision_frame)
		swapped_crop_vision_frame = numpy.asarray(swapped_crop_vision_frame)

		if swapped_crop_vision_frame.shape[:2] != target_crop_vision_frame.shape[:2]:
			swapped_crop_vision_frame = cv2.resize(swapped_crop_vision_frame, (target_crop_vision_frame.shape[1], target_crop_vision_frame.shape[0]), interpolation = cv2.INTER_LANCZOS4)

		return numpy.ascontiguousarray(numpy.clip(swapped_crop_vision_frame, 0, 255).astype(numpy.uint8))

	def restore_face(self, crop_vision_frame : VisionFrame, mask : Optional[Mask] = None) -> VisionFrame:
		return self.get_backend().restore_face(crop_vision_frame, mask)


def pre_check(config : Optional[DiffusionConfig] = None) -> bool:
	if config is None:
		config = DiffusionConfig.from_environment()
	problems = resolve_config_problems(config)

	if problems:
		logger.error(translator.get('diffusion_unavailable').format(reason = '; '.join(problems)), __name__)
		return False
	return True


def get_identity_swapper(config : Optional[DiffusionConfig] = None) -> DiffusionIdentitySwapper:
	global _IDENTITY_SWAPPER, _IDENTITY_SWAPPER_KEY
	resolved_config = config or DiffusionConfig.from_environment()

	if _IDENTITY_SWAPPER is None or _IDENTITY_SWAPPER_KEY != resolved_config:
		_IDENTITY_SWAPPER = DiffusionIdentitySwapper(config = resolved_config)
		_IDENTITY_SWAPPER_KEY = resolved_config

	return _IDENTITY_SWAPPER


def reset_identity_swapper() -> None:
	global _IDENTITY_SWAPPER, _IDENTITY_SWAPPER_KEY
	_IDENTITY_SWAPPER = None
	_IDENTITY_SWAPPER_KEY = None
