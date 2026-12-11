import os
import json
import hashlib
import folder_paths
from comfy.cli_args import args

from ..utils.define_utils import _AVLatent_Extensions
from ..utils.latent_utils import _SaveAVLatent, _LoadAVLatent

def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _create_metadata(prompt=None, extra_pnginfo=None) -> dict[str, str]:
    metadata = None
    if not args.disable_metadata:
        prompt_info = ""
        if prompt is not None:
            prompt_info = json.dumps(prompt)
        metadata = {"prompt": prompt_info}
        if extra_pnginfo is not None:
            for x in extra_pnginfo:
                metadata[x] = json.dumps(extra_pnginfo[x])
    return metadata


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

    def save(self, av_latent, filename_prefix="latents/ComfyUI", prompt=None, extra_pnginfo=None):
        metadata = _create_metadata(prompt, extra_pnginfo)
        _, results, output_file_name, full_file_path = _SaveAVLatent(av_latent, filename_prefix, metadata)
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
        samples = _LoadAVLatent(av_latent)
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
            (folder_paths.get_temp_directory(), " [temp]"),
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
        samples = _LoadAVLatent(av_latent)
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
        samples = _LoadAVLatent(av_latent)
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
