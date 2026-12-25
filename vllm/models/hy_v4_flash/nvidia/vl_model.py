# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""#68296 image composition on Merlin's existing PP/DCP Flash text path."""

from contextlib import contextmanager, nullcontext

import torch

from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsMRoPE, SupportsMultiModal
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import (
    PPMissingLayer, StageMissingLayer, collect_children, maybe_prefix,
    no_init_weights,
)
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

from ..processing import HY4DummyInputsBuilder, HY4MultiModalProcessor, HY4ProcessingInfo
from ..vision_utils import (
    IMAGE_PAD, IMAGE_PLACEHOLDER, VIDEO_PAD, AxisRotary, HY4VisionConfig,
    PictureCoordinates, image_positions, image_tokens, merge_image_embeddings,
    mrope_section, picture_place, picture_rotary,
)
from .model import HYV4FlashForCausalLM
from .vision import HY4VisionTower, _trim_encoder_cache

logger = init_logger(__name__)


@contextmanager
def _cpu_tower_outputs(model):
    """Move each encoded image to CPU inside HY4VisionTower.forward on PP>1."""
    tower = getattr(model, "visual", None)
    if not isinstance(tower, HY4VisionTower):
        yield
        return
    prev = tower._cpu_outputs
    tower._cpu_outputs = True
    try:
        yield
    finally:
        tower._cpu_outputs = prev


def tower_weight_name(name):
    """Checkpoint ``vit.*`` name -> this model's ``visual.*`` name."""
    return "visual." + name.removeprefix("vit.").removeprefix("vit.")


def attach_pictures(text_model, picture_coordinates):
    """Give the text model's own parts what pictures need, from outside.

    Its rotaries and indexers turn by the step's coordinates, and picture
    placeholders never hash. The text model's code has no picture case."""
    def coordinates(indexer, args):
        hidden, query, offsets, *rest = args
        return hidden, query, picture_coordinates.of(offsets), *rest

    def no_picture_hashes(module, args, hashes):
        picture = (args[0] == IMAGE_PAD) | (args[0] == VIDEO_PAD)
        return hashes.masked_fill(picture[None, :, None], -1)

    rotaries = {}
    for layer in text_model.layers:
        if isinstance(layer, PPMissingLayer):
            continue
        attention = layer.self_attn
        if not attention.merlin_ampere:
            raise ValueError("Hy4 pictures need the RTX 3090 attention path")
        stock = attention.rotary_emb
        section = mrope_section(attention.config.rope_parameters)
        if (id(stock), section) not in rotaries:
            rotaries[id(stock), section] = stock, picture_rotary(
                AxisRotary(stock, section), picture_coordinates,
            )
        attention.rotary_emb = rotaries[id(stock), section][1]
        if attention.indexer is not None:
            attention.indexer.register_forward_pre_hook(coordinates)
    if text_model.engram_hash is not None:
        text_model.engram_hash.register_forward_hook(no_picture_hashes)


class HY4ImageEncoder(SupportsMultiModal, SupportsMRoPE):
    """Hy4 tower placement and encoding, independent of the text decoder."""

    def init_image_encoder(self, vllm_config, prefix=""):
        if self.config.vision_config is None:
            raise ValueError("Hy4 vision_config is missing")
        config = HY4VisionConfig.from_dict(self.config.vision_config)
        if config.out_hidden_size != self.config.hidden_size:
            raise ValueError("Vision projector output differs from text hidden_size")
        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.mm_processor_cache_gb > 0 and mm_config.mm_processor_cache_type == "shm":
            raise ValueError("Hy4 pictures are checked by the engine: no shm processor cache")
        if vllm_config.parallel_config.use_ubatching:
            raise ValueError("Hy4 pictures: turn --enable-dbo and --ubatch-size off")
        if vllm_config.ec_transfer_config is not None:
            raise ValueError("Hy4 pictures are encoded here: no separate encoder instance")
        if mm_config.mm_encoder_tp_mode != "weights":
            raise ValueError("This Hy4 layout requires vision tensor parallelism")
        self.picture_coordinates = PictureCoordinates()
        self.image_encoder_pp_rank = get_pp_group().world_size - 1
        self.image_encoder_enabled = mm_config.get_limit_per_prompt("image") > 0
        if (
            self.image_encoder_enabled and mm_config.skip_mm_profiling
            and vllm_config.cache_config.kv_cache_memory_bytes
        ):
            raise ValueError("Hy4 vision with pinned KV requires encoder profiling")
        if get_pp_group().rank_in_group == self.image_encoder_pp_rank:
            # ``_mark_tower_model`` keeps towers to the first stage; this one is on
            # the last. Without pictures its weights are skipped the same way.
            with collect_children(self) as names, (
                nullcontext() if self.image_encoder_enabled else no_init_weights(
                    self, lambda mod: StageMissingLayer("image_tower", mod),
                )
            ):
                self.visual = HY4VisionTower(config, maybe_prefix(prefix, "visual"))
            self._tower_model_names += tuple(names)
        else:
            self.visual = PPMissingLayer()

    @property
    def owns_image_tower(self):
        return (
            self.image_encoder_enabled
            and get_pp_group().rank_in_group == self.image_encoder_pp_rank
        )

    def embed_multimodal(self, **kwargs):
        pixels, grids = kwargs.get("pixel_values"), kwargs.get("image_grid_thw")
        if pixels is None:
            return ()
        if not self.owns_image_tower:
            raise ValueError("Only the enabled image encoder PP stage encodes images")
        if isinstance(pixels, list):
            pixels = torch.cat([p.reshape(-1, 768) for p in pixels])
        else:
            pixels = pixels.reshape(-1, 768)
        if isinstance(grids, list):
            grids = torch.cat([g.reshape(-1, 3) for g in grids])
        grids = grids.reshape(-1, 3).tolist()
        embeds = self.visual(pixels, grids)
        for embedding, grid in zip(embeds, grids, strict=True):
            if embedding.shape != (image_tokens(grid), self.config.hidden_size):
                raise ValueError("Image embeddings do not match placeholders")
        return embeds

    def get_mrope_input_positions(self, input_tokens, mm_features):
        """Runs in the worker, where an error would end the server. EngineCore
        has refused what does not fit (``check_request_pictures``); should one
        get here all the same, its own request alone gets text positions."""
        count = len(input_tokens)
        try:
            return image_positions(count, [picture_place(f) for f in mm_features])
        except ValueError as error:
            logger.error(
                "Hy4 pictures: a request's picture does not fit its place (%s); "
                "its tokens get text positions.", error,
            )
            return image_positions(count, [])


class HostBatchEncoderRunner(EncoderRunner):
    """Batches the pixels on the host: the tower moves one picture at a time,
    already in the patch weights' dtype. Used on the last stage, which encodes
    and relays only and never gathers."""

    def __init__(self, model, max_num_tokens, hidden_size, encoder_cache, dtype):
        super().__init__(
            model, max_num_tokens, hidden_size, encoder_cache, dtype,
            torch.device("cpu"),
        )


class HY4VisionModelState(DeepseekV41ModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._pp_received = {}
        self._pp_encoder_cache = None
        if get_pp_group().world_size > 1 and model.owns_image_tower:
            # CPU feature metadata lives here; completed outputs are cached on PP0.
            self._pp_encoder_cache = EncoderCache()
            self._pp_encoder_runner = HostBatchEncoderRunner(
                model, self.max_num_tokens, self.inputs_embeds_size,
                self._pp_encoder_cache, self.dtype,
            )
        elif get_pp_group().world_size > 1 and self.supports_mm_inputs:
            # The runner profiles the encoder on the first stage: take part in
            # the last stage's relay there.
            self.encoder_runner.profile_encoder_cache = self.profile_mm_encoder
        if self.rope_state is None:
            raise ValueError("Hy4 pictures need M-RoPE: the config has no section")
        model.picture_coordinates.buffer = self.rope_state.positions

    def prepare_pp_mm(self, scheduler_output):
        """Run before the worker posts its hidden-state receive."""
        pp = get_pp_group()
        if not self.model.image_encoder_enabled:
            if scheduler_output.scheduled_encoder_inputs:
                raise ValueError("Image encoding is disabled")
            return
        if pp.world_size == 1:
            return
        cache = self._pp_encoder_cache
        if cache is not None:
            finished = scheduler_output.finished_req_ids | (
                scheduler_output.preempted_req_ids or set()
            )
            for req_id in finished:
                cache.remove_request(req_id)
            for req in scheduler_output.scheduled_new_reqs:
                cache.add_request(req.req_id, req.mm_features)
            for req_id, updates in scheduler_output.encoder_input_updates.items():
                cache.update_encoder_inputs(req_id, updates)
        if not scheduler_output.total_num_scheduled_tokens:
            return
        if not scheduler_output.scheduled_encoder_inputs:
            return  # Text-only steps issue no image communication.
        if self.model.owns_image_tower:
            # Every feature here passed ``check_request_pictures``.
            hashes, kwargs = self._pp_encoder_runner.prepare_mm_inputs(
                scheduler_output.scheduled_encoder_inputs,
            )
            try:
                with _cpu_tower_outputs(self.model):
                    outputs = self._pp_encoder_runner.execute_mm_encoder(kwargs)
                # Keep full image outputs off PP0's GPU, including the receive
                # allocation before the runner processes scheduler cache evictions.
                # cpu() completes D2H before Gloo reads the payload; the CPU device
                # metadata makes recv_tensor_dict allocate host tensors on PP0.
                pp.send_tensor_dict({
                    key: (
                        value.contiguous()
                        if value.device.type == "cpu"
                        else value.cpu().contiguous()
                    )
                    for key, value in zip(hashes, outputs, strict=True)
                }, dst=0)
            finally:
                _trim_encoder_cache(self.device)
            # send_tensor_dict waits for completion; no retained GPU cache on PP1.
        elif pp.is_first_rank:
            self._pp_received = pp.recv_tensor_dict(src=self.model.image_encoder_pp_rank)

    def execute_mm_encoder(self, scheduled_encoder_inputs):
        pp = get_pp_group()
        if not pp.is_first_rank:
            return
        if not self.model.image_encoder_enabled:
            if scheduled_encoder_inputs:
                raise ValueError("Image encoding is disabled")
            return
        if pp.world_size == 1:
            return super().execute_mm_encoder(scheduled_encoder_inputs)
        # The runner has now processed frees, new requests and input updates.
        # Publish the received entries after frees so a re-encoded hash survives.
        self.encoder_cache.encoder_outputs.update(self._pp_received)
        self._pp_received = {}

    def profile_mm_encoder(self, dummy_mm_inputs, budget):
        pp = get_pp_group()
        if (
            not self.model.image_encoder_enabled
            or budget.get_encoder_budget() <= 0
            or not budget.mm_max_toks_per_item
        ):
            return
        if pp.world_size == 1:
            return self.encoder_runner.profile_encoder_cache(dummy_mm_inputs, budget)
        if self.model.owns_image_tower:
            cache = self._pp_encoder_cache
            try:
                with _cpu_tower_outputs(self.model):
                    self._pp_encoder_runner.profile_encoder_cache(
                        dummy_mm_inputs, budget
                    )
                # The profile's residency placeholder (reserve_encoder_cache_residency)
                # is uninitialised filler for this stage's peak; the resident cache
                # is PP0's host cache, so relay only the encoder outputs.
                pp.send_tensor_dict({
                    key: (
                        value.contiguous()
                        if value.device.type == "cpu"
                        else value.cpu().contiguous()
                    )
                    for key, value in cache.encoder_outputs.items()
                    if key != "tmp_residency"
                }, dst=0)
            finally:
                cache.reset_encoder_cache()
                _trim_encoder_cache(self.device)
        elif pp.is_first_rank:
            # Profile the same host cache and CPU relay used by real requests.
            self.encoder_cache.encoder_outputs.update(
                pp.recv_tensor_dict(src=self.model.image_encoder_pp_rank),
            )

    def validate_kv_cache_memory(self, kv_bytes, profile, kv_init_bytes=0):
        # The profile measures PP1's encoder peak and PP0's chunk merge.
        # Keep the explicit pool intact; insufficient non-KV room is a refusal.
        transient = max(0, profile.transient_peak_headroom)
        floor = 524 * 1024**2
        required = kv_bytes + transient + kv_init_bytes + floor
        free = profile.after_profile.free_memory
        logger.info(
            "Hy4 vision PP%d pre-KV budget: free=%d, KV=%d, transient=%d, "
            "KV-init=%d, headroom floor=%d bytes",
            get_pp_group().rank_in_group, free, kv_bytes, transient,
            kv_init_bytes, floor,
        )
        if free < required:
            raise ValueError(
                f"Hy4 vision PP{get_pp_group().rank_in_group}: fixed KV "
                f"{kv_bytes} B plus profiled non-KV headroom needs "
                f"{required} B, only {free} B available. Keep the KV pin; "
                "check the profile's cold-expert offload and non-KV allocations."
            )

    # The text model keeps its sequence offsets (Engram hashes them); the
    # coordinates stay in the buffer that ``picture_coordinates`` points at.
    def prepare_inputs(self, input_batch, req_states):
        values = super().prepare_inputs(input_batch, req_states)
        del values["positions"]
        return values

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        values = super().prepare_dummy_inputs(num_reqs, num_tokens)
        del values["positions"]
        return values


@MULTIMODAL_REGISTRY.register_processor(
    HY4MultiModalProcessor, info=HY4ProcessingInfo, dummy_inputs=HY4DummyInputsBuilder,
)
class HYV4FlashForConditionalGeneration(
    HYV4FlashForCausalLM, HY4ImageEncoder,
):
    supports_pp = True
    supports_multimodal_raw_input_only = True
    requires_raw_input_tokens = True
    packed_modules_mapping = {
        **HYV4FlashForCausalLM.packed_modules_mapping,
        "qkv": ["q_proj", "k_proj", "v_proj"],
    }

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.init_image_encoder(vllm_config, prefix)
        attach_pictures(self.model, self.picture_coordinates)

    def _target_weights(self, weights):
        """The text class skips the tower's tensors; here they load."""
        for name, value in weights:
            if not name.startswith("vit."):
                yield from super()._target_weights([(name, value)])
                continue
            if name in self._seen_weights:
                raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
            self._seen_weights.add(name)
            yield tower_weight_name(name), value

    def load_weights(self, weights):
        tower = self.visual if isinstance(self.visual, HY4VisionTower) else None
        if tower is not None:
            tower.loaded_parts.clear()
        # One session around both: the tower's fragment check (an incomplete
        # Q/K/V) runs before the text class's whole-stream audit on exit.
        with self.weight_loading_session():
            loaded = super().load_weights(weights)
            if tower is not None:
                tower.verify_loaded_parts()
        return loaded

    @staticmethod
    def get_model_state_cls():
        # The text lane's wrappers (Engram early staging, the PP0 look probe)
        # apply on top of the vision state, as on HYV4FlashForCausalLM.
        from vllm.merlin import hy4_engram_early, hy4_pp0_look

        state_cls = HY4VisionModelState
        if hy4_engram_early.requested():
            state_cls = hy4_engram_early.early_model_state_cls(state_cls)
        if hy4_pp0_look.requested():
            state_cls = hy4_pp0_look.probe_model_state_cls(state_cls)
        return state_cls

    @classmethod
    def get_placeholder_str(cls, modality, i):
        if modality != "image":
            raise ValueError(f"Unsupported Hy4 modality: {modality}")
        return IMAGE_PLACEHOLDER

    def get_language_model(self):
        return self

    def get_mm_mapping(self):
        return MultiModelKeys.from_string_field(
            language_model="model", connector="visual.perceive",
            tower_model=["visual.embeddings", "visual.layers"],
        )

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        inputs = super().embed_input_ids(input_ids)
        if multimodal_embeddings:
            merge_image_embeddings(inputs, multimodal_embeddings, is_multimodal)
        return inputs
