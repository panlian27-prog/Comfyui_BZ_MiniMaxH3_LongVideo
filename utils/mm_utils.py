import gc
import logging

log = logging.getLogger("BZ_MiniMaxH3_LongVideo.utils.mm")


def _patcher_is_diffusion(patcher) -> bool:
    if patcher is None:
        return False
    model = getattr(patcher, "model", None)
    if model is None:
        return False
    try:
        from comfy.model_base import BaseModel

        return isinstance(model, BaseModel)
    except Exception:
        return False

def _free_memory(unload_all_models = True):
    try:
        import comfy.model_management as mm

        models = list(getattr(mm, "current_loaded_models", None) or [])
        device = mm.get_torch_device()
        keep_loaded = []
        for cur in models:
            if not _patcher_is_diffusion(getattr(cur, "model", None)):
                keep_loaded.append(cur)
        mm.cleanup_models_gc()
        if unload_all_models:
            mm.unload_all_models()
            mm.cleanup_models()
        mm.free_memory(1e30, device, keep_loaded)
        gc.collect()
        try:
            import comfy.model_prefetch

            comfy.model_prefetch.cleanup_prefetch_queues()
        except Exception as exc:
            log.warning("cleanup_prefetch_queues skipped: %s", exc)
        mm.soft_empty_cache()
    except Exception:
        log.warning("_free_memory failed: %s", exc)
