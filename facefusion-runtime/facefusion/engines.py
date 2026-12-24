import os
from typing import Any, Dict, List, Optional, Sequence

import numpy

from facefusion.types import InferenceProvider

ENGINE_ONNXRUNTIME = 'onnxruntime'
ENGINE_TORCH = 'torch'
ENGINE_TENSORRT = 'tensorrt'

TORCH_MODEL_EXTENSIONS = ('.pt', '.pth', '.torchscript', '.ts')
TENSORRT_MODEL_EXTENSIONS = ('.engine', '.trt', '.plan')


class EngineUnavailableError(RuntimeError):
	pass


class EngineInput:
	def __init__(self, name : str, shape : Optional[Sequence[Any]] = None, type : str = 'tensor(float)') -> None:
		self.name = name
		self.shape = list(shape) if shape is not None else None
		self.type = type


def resolve_inference_engine(model_path : str, inference_engine : Optional[str] = None) -> str:
	if inference_engine in [ ENGINE_ONNXRUNTIME, ENGINE_TORCH, ENGINE_TENSORRT ]:
		return inference_engine

	model_extension = os.path.splitext(model_path)[1].lower()

	if model_extension in TORCH_MODEL_EXTENSIONS:
		return ENGINE_TORCH
	if model_extension in TENSORRT_MODEL_EXTENSIONS:
		return ENGINE_TENSORRT
	return ENGINE_ONNXRUNTIME


class TorchEngine:
	"""
	Runs TorchScript exported models (.pt / .pth / .torchscript / .ts) directly on
	PyTorch, including CUDA devices, without an ONNX conversion step.
	"""

	def __init__(self, model_path : str, execution_device : str = 'cpu', input_shapes : Optional[Dict[str, Sequence[int]]] = None) -> None:
		try:
			import torch
		except ImportError as exception:
			raise EngineUnavailableError('torch is not installed, install PyTorch to use the torch inference engine') from exception

		self.torch = torch
		self.execution_device = execution_device
		self.input_shapes = input_shapes or {}

		if execution_device.startswith('cuda') and not torch.cuda.is_available():
			self.execution_device = 'cpu'

		self.device = torch.device(self.execution_device)
		self.model = torch.jit.load(model_path, map_location = self.device)
		self.model.eval()
		self.input_names = self.resolve_input_names()
		self.output_names : List[str] = []

	def resolve_input_names(self) -> List[str]:
		try:
			schema = self.model.forward.schema
			return [ argument.name for argument in schema.arguments[1:] ]
		except Exception:
			return []

	def to_torch_dtype(self, numpy_dtype : Any) -> Any:
		torch = self.torch
		dtype_mapping =\
		{
			numpy.dtype('float32'): torch.float32,
			numpy.dtype('float64'): torch.float64,
			numpy.dtype('float16'): torch.float16,
			numpy.dtype('int64'): torch.int64,
			numpy.dtype('int32'): torch.int32,
			numpy.dtype('uint8'): torch.uint8,
			numpy.dtype('bool'): torch.bool
		}
		return dtype_mapping.get(numpy.dtype(numpy_dtype), torch.float32)

	def to_tensor(self, value : Any) -> Any:
		array = numpy.asarray(value)
		tensor = self.torch.from_numpy(numpy.ascontiguousarray(array))
		return tensor.to(device = self.device, dtype = self.to_torch_dtype(array.dtype))

	def to_numpy(self, value : Any) -> Any:
		if isinstance(value, (list, tuple)):
			return [ self.to_numpy(item) for item in value ]
		return value.detach().cpu().numpy()

	def get_inputs(self) -> List[EngineInput]:
		engine_inputs = []

		for input_index, input_name in enumerate(self.input_names):
			engine_inputs.append(EngineInput(input_name, self.input_shapes.get(input_name), 'tensor(float)'))

		return engine_inputs

	def get_outputs(self) -> List[EngineInput]:
		return []

	def get_providers(self) -> List[str]:
		return [ self.execution_device ]

	def run(self, output_names : Optional[List[str]], input_feed : Dict[str, Any]) -> List[Any]:
		torch = self.torch

		with torch.no_grad():
			if self.input_names and all(input_name in input_feed for input_name in self.input_names):
				model_inputs = [ self.to_tensor(input_feed.get(input_name)) for input_name in self.input_names ]
			else:
				model_inputs = [ self.to_tensor(input_value) for input_value in input_feed.values() ]

			model_outputs = self.model(*model_inputs)

		if not isinstance(model_outputs, (list, tuple)):
			model_outputs = [ model_outputs ]

		output_tensors = [ self.to_numpy(model_output) for model_output in model_outputs ]

		if output_names and self.output_names and len(output_names) == len(output_tensors) and all(output_name in self.output_names for output_name in output_names):
			return [ output_tensors[self.output_names.index(output_name)] for output_name in output_names ]

		return output_tensors


class TensorRTEngine:
	"""
	Runs serialized native TensorRT engines (.engine / .trt / .plan) through the
	TensorRT runtime API. Requires the ``tensorrt`` python package and PyTorch for
	CUDA memory management. For ONNX models the existing ONNX Runtime TensorRT
	execution provider (``--execution-providers tensorrt``) remains available.
	"""

	def __init__(self, model_path : str, execution_device_id : int = 0, input_shapes : Optional[Dict[str, Sequence[int]]] = None) -> None:
		try:
			import tensorrt as trt
		except ImportError as exception:
			raise EngineUnavailableError('tensorrt is not installed, install TensorRT or use the tensorrt execution provider of onnxruntime') from exception

		try:
			import torch
		except ImportError as exception:
			raise EngineUnavailableError('native TensorRT execution requires PyTorch for CUDA memory management') from exception

		if not torch.cuda.is_available():
			raise EngineUnavailableError('CUDA is not available for native TensorRT execution')

		self.trt = trt
		self.torch = torch
		self.device = torch.device('cuda', execution_device_id)
		self.input_shapes = input_shapes or {}
		trt_logger = trt.Logger(trt.Logger.WARNING)

		with open(model_path, 'rb') as model_file:
			serialized_engine = model_file.read()

		runtime = trt.Runtime(trt_logger)
		engine = runtime.deserialize_cuda_engine(serialized_engine)

		if engine is None:
			raise EngineUnavailableError('failed to deserialize TensorRT engine: ' + model_path)
		if not (hasattr(engine, 'num_io_tensors') and hasattr(engine, 'get_tensor_name')):
			raise EngineUnavailableError('TensorRT 8.5 or newer is required for native engine execution')

		self.engine = engine
		self.context = engine.create_execution_context()
		self.input_names : List[str] = []
		self.output_names : List[str] = []

		for io_index in range(engine.num_io_tensors):
			tensor_name = engine.get_tensor_name(io_index)
			tensor_mode = engine.get_tensor_mode(tensor_name)

			if tensor_mode == trt.TensorIOMode.INPUT:
				self.input_names.append(tensor_name)
			else:
				self.output_names.append(tensor_name)

	def resolve_tensor_shape(self, tensor_name : str) -> Optional[List[int]]:
		static_shape = list(self.engine.get_tensor_shape(tensor_name))

		if any(dimension < 0 for dimension in static_shape):
			override_shape = self.input_shapes.get(tensor_name)

			if override_shape is None:
				return None
			return [ int(dimension) for dimension in override_shape ]

		return [ int(dimension) for dimension in static_shape ]

	def resolve_torch_dtype(self, tensor_name : str) -> Any:
		try:
			numpy_dtype = numpy.dtype(self.trt.nptype(self.engine.get_tensor_dtype(tensor_name)))
			dtype_mapping =\
			{
				numpy.dtype('float32'): self.torch.float32,
				numpy.dtype('float16'): self.torch.float16,
				numpy.dtype('int64'): self.torch.int64,
				numpy.dtype('int32'): self.torch.int32
			}
			return dtype_mapping.get(numpy_dtype, self.torch.float32)
		except Exception:
			return self.torch.float32

	def get_inputs(self) -> List[EngineInput]:
		return [ EngineInput(input_name, self.resolve_tensor_shape(input_name), 'tensor(float)') for input_name in self.input_names ]

	def get_outputs(self) -> List[EngineInput]:
		return [ EngineInput(output_name, self.resolve_tensor_shape(output_name), 'tensor(float)') for output_name in self.output_names ]

	def get_providers(self) -> List[str]:
		return [ 'TensorRTExecutionProvider' ]

	def run(self, output_names : Optional[List[str]], input_feed : Dict[str, Any]) -> List[Any]:
		torch = self.torch
		trt_context = self.context
		device_buffer_set : Dict[str, Any] = {}

		for input_name in self.input_names:
			input_value = input_feed.get(input_name)

			if input_value is None:
				continue

			input_array = numpy.ascontiguousarray(input_value)
			input_tensor = torch.from_numpy(input_array).to(device = self.device)
			device_buffer_set[input_name] = input_tensor
			trt_context.set_input_shape(input_name, tuple(input_tensor.shape))
			trt_context.set_tensor_address(input_name, int(input_tensor.data_ptr()))

		for output_name in self.output_names:
			output_shape = tuple(int(dimension) for dimension in trt_context.get_tensor_shape(output_name))

			if not output_shape or any(dimension < 0 for dimension in output_shape):
				raise EngineUnavailableError('dynamic output shape of ' + output_name + ' is not supported, export the engine with static shapes')

			output_tensor = torch.empty(output_shape, dtype = self.resolve_torch_dtype(output_name), device = self.device)
			device_buffer_set[output_name] = output_tensor
			trt_context.set_tensor_address(output_name, int(output_tensor.data_ptr()))

		stream_handle = int(torch.cuda.current_stream(self.device).cuda_stream)

		if not trt_context.execute_async_v3(stream_handle):
			raise EngineUnavailableError('TensorRT engine execution failed')

		torch.cuda.synchronize(self.device)
		output_tensors = [ device_buffer_set.get(output_name).detach().cpu().numpy() for output_name in self.output_names ]

		if output_names and all(output_name in self.output_names for output_name in output_names):
			output_map = dict(zip(self.output_names, output_tensors))
			return [ output_map.get(output_name) for output_name in output_names ]

		return output_tensors


def resolve_execution_device_id(inference_providers : List[InferenceProvider], default_device_id : int = 0) -> int:
	for inference_provider in inference_providers:
		if isinstance(inference_provider, tuple) and len(inference_provider) > 1 and isinstance(inference_provider[1], dict):
			device_id = inference_provider[1].get('device_id')

			if device_id is not None:
				try:
					return int(device_id)
				except (TypeError, ValueError):
					continue

	return default_device_id


def resolve_torch_device(inference_providers : List[InferenceProvider], execution_device_id : int = 0) -> str:
	accelerator_markers = ( 'cuda', 'tensorrt', 'rocm', 'migraphx' )

	for inference_provider in inference_providers:
		if isinstance(inference_provider, tuple):
			provider_name = str(inference_provider[0]).lower()

			if any(accelerator_marker in provider_name for accelerator_marker in accelerator_markers):
				return 'cuda:' + str(execution_device_id)

	return 'cpu'


def create_torch_engine(model_path : str, inference_providers : List[InferenceProvider], execution_device_id : int = 0, engine_input_shapes : Optional[Dict[str, Sequence[int]]] = None) -> TorchEngine:
	execution_device = resolve_torch_device(inference_providers, execution_device_id)
	return TorchEngine(model_path, execution_device, engine_input_shapes)


def create_tensorrt_engine(model_path : str, execution_device_id : int = 0, engine_input_shapes : Optional[Dict[str, Sequence[int]]] = None) -> TensorRTEngine:
	return TensorRTEngine(model_path, execution_device_id, engine_input_shapes)


def create_engine_session(model_path : str, inference_providers : List[InferenceProvider], inference_engine : Optional[str] = None, execution_device_id : Optional[int] = None, engine_input_shapes : Optional[Dict[str, Sequence[int]]] = None) -> Any:
	engine_name = resolve_inference_engine(model_path, inference_engine)

	if execution_device_id is None:
		execution_device_id = resolve_execution_device_id(inference_providers)

	if engine_name == ENGINE_ONNXRUNTIME:
		from onnxruntime import InferenceSession
		return InferenceSession(model_path, providers = inference_providers)

	if engine_name == ENGINE_TORCH:
		return create_torch_engine(model_path, inference_providers, execution_device_id, engine_input_shapes)

	if engine_name == ENGINE_TENSORRT:
		return create_tensorrt_engine(model_path, execution_device_id, engine_input_shapes)

	raise EngineUnavailableError('inference engine is not supported: ' + str(engine_name))
