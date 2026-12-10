import os
import sys
import json
import hashlib
from typing import Any
import torch
import safetensors.torch

import comfy.nested_tensor
import comfy.utils
import folder_paths
from comfy.cli_args import args

_AVLatent_Extensions = ".avlatent"
_AVLatent_Format_Version = 1

def _is_nested_tensor(value: Any) -> bool:
    return isinstance(value, comfy.nested_tensor.NestedTensor) or getattr(value, "is_nested", False)


def _members(value: Any) -> list[torch.Tensor]:
    tensors = None
    if _is_nested_tensor(value):
        tensors = list(value.unbind())
    elif isinstance(value, torch.Tensor):
        tensors = [value]
    else:
        raise TypeError(f'LATENT "samples" must be a torch.Tensor or NestedTensor, got {type(value).__name__}')

    if tensors is None or len(tensors) == 0:
        raise ValueError("Cannot save an empty NestedTensor latent")
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"NestedTensor index {index} is {type(tensor).__name__}, expected torch.Tensor")
    return tensors

def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _save_av_latent(av_latent, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
    full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())

    # support save metadata for latent sharing
    prompt_info = ""
    if prompt is not None:
        prompt_info = json.dumps(prompt)

    metadata = None
    if not args.disable_metadata:
        metadata = {"prompt": prompt_info}
        if extra_pnginfo is not None:
            for x in extra_pnginfo:
                metadata[x] = json.dumps(extra_pnginfo[x])

    file_name = f"{filename}_{counter:05}_{_AVLatent_Extensions}"
    output_file_name = f"{filename_prefix}_{counter:05}_{_AVLatent_Extensions} [output]"

    results = [{
        "filename": file_name,
        "subfolder": subfolder,
        "type": "output",
    }]

    full_file_path = os.path.abspath(os.path.join(full_output_folder, file_name))

    tensors = _members(av_latent["samples"])
    output = {
        "latent_format_version_0": torch.tensor([]),
        "format_version": torch.tensor([_AVLatent_Format_Version], dtype=torch.int32),
        "tensor_count": torch.tensor([len(tensors)], dtype=torch.int32),
    }
    for index, tensor in enumerate(tensors):
        output[f"latent_tensor_{index}"] = tensor.detach().contiguous()

    comfy.utils.save_torch_file(output, full_file_path, metadata=metadata)
    return av_latent, results, output_file_name, full_file_path

def _load_av_latent(av_latent_path):
    av_latent_path = folder_paths.get_annotated_filepath(av_latent_path)
    if av_latent_path is None or not isinstance(av_latent_path, str) or not av_latent_path.endswith(_AVLatent_Extensions) or not os.path.isfile(av_latent_path):
        raise Exception("av_latent is not a valid path: " + av_latent_path)
    latent = safetensors.torch.load_file(av_latent_path, device="cpu")
    
    multiplier = 1.0
    if "latent_format_version_0" not in latent:
        multiplier = 1.0 / 0.18215

    if "tensor_count" not in latent:
        raise ValueError("Not a AV latent file: missing tensor_count")
    count = int(latent["tensor_count"].item())
    if count < 1:
        raise ValueError(f"Invalid AV latent tensor_count: {count}")

    tensors = []
    for index in range(count):
        key = f"latent_tensor_{index}"
        if key not in latent:
            raise ValueError(f"Invalid AV latent file: missing {key}")
        tensors.append(latent[key].float() * multiplier)

    samples = tensors[0] if count == 1 else comfy.nested_tensor.NestedTensor(tensors)
    return samples



class BZ_SaveH3AVLatent:
    SEARCH_ALIASES = ["export av latent", "save av latent"]

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "av_latent": ("LATENT",),
                "filename_prefix": ("STRING", {"default": "latents/ComfyUI"}),
                },
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }
    RETURN_TYPES = ("LATENT", "STRING", "STRING")
    RETURN_NAMES = ("av_latent", "output_file_name", "full_file_path")
    FUNCTION = "save"

    OUTPUT_NODE = True

    CATEGORY = "BZ_H3LongVideo/H3Latent"

    def save(self, av_latent, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
        _, results, output_file_name, full_file_path = _save_av_latent(av_latent, filename_prefix, prompt, extra_pnginfo)
        return { "ui": { "latents": results }, "result": (av_latent, output_file_name, full_file_path) }

class BZ_LoadH3AVLatent:
    SEARCH_ALIASES = ["import av latent", "open av latent", "load av latent"]

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith(_AVLatent_Extensions)]
        return {"required": {"av_latent": [sorted(files)]},}
        # return {"required": {"av_latent": (sorted(files), {"image_upload": True})},}

    CATEGORY = "BZ_H3LongVideo/H3Latent"

    RETURN_TYPES = ("LATENT", )
    FUNCTION = "load"

    def load(self, av_latent):
        samples = _load_av_latent(av_latent)
        return ({"samples": samples},)

    @classmethod
    def IS_CHANGED(cls, av_latent):
        file_path = folder_paths.get_annotated_filepath(av_latent)
        return _hash_file(file_path)

    @classmethod
    def VALIDATE_INPUTS(cls, av_latent):
        if not folder_paths.exists_annotated_filepath(av_latent):
            return "Invalid av latent file: {}".format(av_latent)
        return True

class BZ_LoadH3AVLatentSimple:
    SEARCH_ALIASES = ["import av latent", "open av latent", "load av latent"]

    @classmethod
    def INPUT_TYPES(cls):
        files = []
        for directory, suffix in (
            (folder_paths.get_input_directory(), ""),
            (folder_paths.get_output_directory(), " [output]"),
        ):
            for root, _, filenames in os.walk(directory):
                for filename in filenames:
                    path = os.path.join(root, filename)
                    if filename.lower().endswith(_AVLatent_Extensions) and os.path.isfile(path):
                        relative_path = os.path.relpath(path, directory).replace(os.sep, "/")
                        files.append(f"{relative_path}{suffix}")

        return {"required": {"av_latent": (sorted(files),)}}
    
    CATEGORY = "BZ_H3LongVideo/H3Latent"

    RETURN_TYPES = ("LATENT", )
    FUNCTION = "load"

    def load(self, av_latent):
        samples = _load_av_latent(av_latent)
        return ({"samples": samples},)

    @classmethod
    def IS_CHANGED(cls, av_latent):
        file_path = folder_paths.get_annotated_filepath(av_latent)
        return _hash_file(file_path)

    @classmethod
    def VALIDATE_INPUTS(cls, av_latent):
        if not folder_paths.exists_annotated_filepath(av_latent):
            return "Invalid av latent file: {}".format(av_latent)
        return True

class BZ_LoadH3AVLatentPath:
    SEARCH_ALIASES = ["import av latent", "open av latent", "load av latent"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "av_latent": ("STRING", {"multiline": False, "default": "latents/ComfyUI_00001_.avlatent [output]",
                                         "tooltip": "Path to the AV latent file. A filename followed by [output] means the file is in the output directory, [temp] means it is in the temp directory, and [input] means it is in the input directory; otherwise, the file is treated as being in the input directory."}),
                #"av_latent": ("STRING", {"placeholder": "ComfyUI_00001_.avlatent"}),
                },
            }

    CATEGORY = "BZ_H3LongVideo/H3Latent"

    RETURN_TYPES = ("LATENT", )
    FUNCTION = "load"

    def load(self, av_latent):
        samples = _load_av_latent(av_latent)
        return ({"samples": samples},)

    @classmethod
    def IS_CHANGED(cls, av_latent):
        file_path = folder_paths.get_annotated_filepath(av_latent)
        return _hash_file(file_path)

    @classmethod
    def VALIDATE_INPUTS(cls, av_latent):
        if av_latent is None or not isinstance(av_latent, str):
            return True
        if not folder_paths.exists_annotated_filepath(av_latent):
            return "Invalid av latent file: {}".format(av_latent)
        return True


NODE_CLASS_MAPPINGS = {
    "BZ_SaveH3AVLatent": BZ_SaveH3AVLatent,
    "BZ_LoadH3AVLatent": BZ_LoadH3AVLatent,
    "BZ_LoadH3AVLatentSimple": BZ_LoadH3AVLatentSimple,
    "BZ_LoadH3AVLatentPath": BZ_LoadH3AVLatentPath,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_SaveH3AVLatent": "BZ_SaveH3AVLatent",
    "BZ_LoadH3AVLatent": "BZ_LoadH3AVLatent",
    "BZ_LoadH3AVLatentSimple": "BZ_LoadH3AVLatentSimple",
    "BZ_LoadH3AVLatentPath": "BZ_LoadH3AVLatentPath",
}
