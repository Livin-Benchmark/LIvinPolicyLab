"""Execute the pinned upstream inference class without its Habitat evaluator."""
import ast
import hashlib
from pathlib import Path
import sys
from types import ModuleType

SOURCE_SHA256 = '1d44ec9a5196fe3529337324a8c4dddd24b1041f92f60d98601cccdbe691ffb7'


def load_native(source_path):
    root = Path(source_path).resolve()
    # Upstream tracks .pyc files. Never load/write those as a side effect of
    # inference; keep bytecode outside the pinned source checkout.
    sys.pycache_prefix = str(root.parent / '.janusvln-pycache')
    path = root / 'src/evaluation.py'
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError('JanusVLN evaluator checksum mismatch; use the pinned source')
    sys.path.insert(0, str(root / 'src'))
    selected = ast.parse('''
import base64
import copy
from io import BytesIO
import torch
from PIL import Image
from transformers import AutoConfig, AutoTokenizer, AutoProcessor
from qwen_vl_utils import extract_vision_info
from qwen_vl.model.vggt.utils.load_fn import load_and_preprocess_images
from qwen_vl.model.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGenerationForJanusVLN
min_pixels = 28 * 28
max_pixels = 1605632
''')
    selected.body.extend(node for node in ast.parse(source).body
                         if isinstance(node, ast.ClassDef) and node.name == 'JanusVLN_Inference')
    module = ModuleType('janusvln_native_inference')
    exec(compile(ast.fix_missing_locations(selected), str(path), 'exec'), module.__dict__)
    return module
