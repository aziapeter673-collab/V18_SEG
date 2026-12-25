"""MedSAM3 image grounding with Lingshu vectors as the only target prompts."""

from functools import partial
from ..v18_retrain_plan import MASK_DICE_WEIGHT, MASK_FOCAL_WEIGHT
import hashlib
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import nms

import sam3
from lora_layers import LoRAConfig, MultiheadAttentionLoRA, apply_lora_to_model
from sam3.model.data_misc import BatchedFindTarget, FindStage
from sam3.model.decoder import TransformerDecoderLayer
from sam3.model.model_misc import SAM3Output
from sam3.model_builder import build_sam3_image_model
from sam3.train.loss import loss_fns
from sam3.train.loss.loss_fns import Boxes, CORE_LOSS_KEY, IABCEMdetr, Masks
from sam3.train.loss.sam3_loss import Sam3LossWrapper
from sam3.train.matcher import BinaryHungarianMatcherV2, BinaryOneToManyMatcher


AUTHOR_LORA_SHA256 = "499e638bb7c51dbe0dcc3bfb9dbfada74fc2d725e953fbb5bdb2dd1b72106f91"
LORA_SUFFIXES = (".lora_A", ".lora_B")


def verify_author_lora(path):
    """Verify lal-Joey/MedSAM3_v1's published best_lora_weights.pt."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != AUTHOR_LORA_SHA256:
        raise ValueError(f"Expected the MedSAM3 authors' published best_lora_weights.pt: {path}")


@torch.no_grad()
def _load_author_lora(native, path):
    verify_author_lora(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    adapters = {name: p for name, p in native.named_parameters() if name.endswith(LORA_SUFFIXES)}
    missing = set(adapters) - saved.keys()
    unexpected = {name for name in saved.keys() - adapters.keys()
                  if not name.startswith("backbone.language_backbone.")}
    bad_shapes = [name for name in adapters.keys() & saved.keys()
                  if saved[name].shape != adapters[name].shape]
    if missing or unexpected or bad_shapes:
        raise RuntimeError("MedSAM3 author LoRA layout mismatch: "
                           f"missing={sorted(missing)[:5]}; unexpected={sorted(unexpected)[:5]}; "
                           f"shape_mismatches={bad_shapes[:5]}")
    for name, parameter in adapters.items():
        parameter.copy_(saved[name])
    print(f"MEDSAM3_AUTHOR_LORA=LOADED; TENSORS={len(adapters)}; SHA256={AUTHOR_LORA_SHA256}", flush=True)


def _sdpa_lora(self, query, key, value, key_padding_mask=None, need_weights=False,
               attn_mask=None, average_attn_weights=True, is_causal=False):
    """Use the same SDPA path as the RJ_FLL MedSAM3 text-prompt comparison."""
    if need_weights:
        return MultiheadAttentionLoRA.forward(
            self, query, key, value, key_padding_mask, need_weights,
            attn_mask, average_attn_weights, is_causal)
    if not self.batch_first:
        query, key, value = (tensor.transpose(0, 1) for tensor in (query, key, value))
    batch, length, _ = query.shape
    q, k, v = (
        linear(tensor).reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        for linear, tensor in ((self.q_proj, query), (self.k_proj, key), (self.v_proj, value))
    )
    if attn_mask is not None:
        if attn_mask.ndim == 2:
            attn_mask = attn_mask[None, None]
        elif attn_mask.ndim == 3:
            attn_mask = (attn_mask[:, None] if attn_mask.shape[0] == batch
                         else attn_mask.unflatten(0, (batch, self.num_heads)))
        attn_mask = ~attn_mask if attn_mask.dtype == torch.bool else attn_mask.to(q.dtype)
    if key_padding_mask is not None:
        valid = ~key_padding_mask[:, None, None, :]
        if attn_mask is None:
            attn_mask = valid
        elif attn_mask.dtype == torch.bool:
            attn_mask = attn_mask & valid
        else:
            attn_mask = attn_mask.masked_fill(~valid, float("-inf"))
    output = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0,
        is_causal=is_causal)
    output = self.out_proj(output.transpose(1, 2).reshape(batch, length, self.embed_dim))
    return (output if self.batch_first else output.transpose(0, 1)), None


def _match_decoder_ffn_input_dtype(linear, args):
    """Align the FFN input without casting the parallel residual."""
    features, = args
    return (features.to(dtype=linear.weight.dtype),)


def _load_native_image_model(checkpoint):
    vocab = Path(sam3.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz"
    native = build_sam3_image_model(
        bpe_path=str(vocab), device="cpu", eval_mode=False,
        checkpoint_path=None, load_from_HF=False, compile=False,
        enable_inst_interactivity=False)
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap" not in str(error).lower():
            raise
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    detector = {
        key.removeprefix("detector."): value for key, value in saved.get("model", saved).items()
        if key.startswith("detector.")
    }
    missing, unused = native.load_state_dict(detector, strict=False)
    missing_parameters = set(missing).intersection(dict(native.named_parameters()))
    if not detector or missing_parameters:
        raise RuntimeError(f"SAM3 image checkpoint parameter mismatch: {sorted(missing_parameters)[:12]}")
    print(f"SAM3_IMAGE_BASE=LOADED; USED_TENSORS={len(detector) - len(unused)}", flush=True)
    return native


def _training_targets(mask_batches, resolution, device):
    """Pack one semantic union per request. Empty masks mean absence."""
    masks = torch.cat([
        F.interpolate(masks[:, None].to(device=device, dtype=torch.float32),
                      size=(resolution, resolution), mode="nearest-exact")[:, 0].bool()
        for masks in mask_batches
    ])
    rows = masks.any(dim=2).long()
    cols = masks.any(dim=1).long()
    present = rows.any(dim=1)
    y0, y1 = rows.argmax(dim=1), resolution - rows.flip(1).argmax(dim=1)
    x0, x1 = cols.argmax(dim=1), resolution - cols.flip(1).argmax(dim=1)
    boxes = torch.stack(((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0), dim=1)
    boxes = (boxes / resolution) * present[:, None]
    object_ids = torch.arange(len(masks), device=device)
    packed_boxes = boxes[present]
    padded_width = int(present.any())
    return BatchedFindTarget(
        num_boxes=present.long(),
        boxes=packed_boxes,
        boxes_padded=boxes[:, None][:, :padded_width],
        repeated_boxes=packed_boxes,
        segments=masks[present],
        semantic_segments=None,
        is_valid_segment=torch.ones_like(object_ids[present], dtype=torch.bool),
        is_exhaustive=torch.ones_like(present),
        object_ids=object_ids[present],
        object_ids_padded=object_ids.masked_fill(~present, -1)[:, None][:, :padded_width],
    )


class MedSAM3SegBackend(nn.Module):
    hidden_dim = 256

    def __init__(self, checkpoint, author_lora, resolution=1008, score_threshold=0.5, nms_threshold=0.5):
        super().__init__()
        self.resolution = resolution
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        native = _load_native_image_model(checkpoint)
        # Image grounding receives the projected SEG features through its prompt slot.
        native.backbone.language_backbone = None
        self.native = apply_lora_to_model(native, LoRAConfig(
            rank=16, alpha=32, dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "qkv", "proj",
                            "linear1", "linear2", "fc1", "fc2"],
            apply_to_vision_encoder=True, apply_to_text_encoder=False,
            apply_to_geometry_encoder=True, apply_to_detr_encoder=True,
            apply_to_detr_decoder=True, apply_to_mask_decoder=True))
        _load_author_lora(self.native, author_lora)
        self.native.num_interactive_steps_val = 0
        for module in self.native.modules():
            if isinstance(module, MultiheadAttentionLoRA):
                module.forward = MethodType(_sdpa_lora, module)
            elif isinstance(module, TransformerDecoderLayer):
                # SAM3 disables autocast in this FFN, whose input follows LayerNorm.
                module.linear1.register_forward_pre_hook(_match_decoder_ffn_input_dtype)
        print("MEDSAM3_DECODER_FFN_DTYPE=WEIGHT", flush=True)

        loss_fns.sigmoid_focal_loss = partial(loss_fns.sigmoid_focal_loss, triton=False)
        self.native.matcher = BinaryHungarianMatcherV2(
            cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, focal=True)
        self.criterion = Sam3LossWrapper(
            loss_fns_find=[
                Boxes(weight_dict={"loss_bbox": 5.0, "loss_giou": 2.0}),
                IABCEMdetr(
                    pos_weight=10.0, weight_dict={"loss_ce": 20.0, "presence_loss": 20.0},
                    pos_focal=False, alpha=0.25, gamma=2, use_presence=True,
                    pad_n_queries=200),
                Masks(weight_dict={"loss_mask": MASK_FOCAL_WEIGHT, "loss_dice": MASK_DICE_WEIGHT},
                      focal_alpha=0.25, focal_gamma=2.0, compute_aux=False),
            ],
            matcher=self.native.matcher,
            o2m_matcher=BinaryOneToManyMatcher(alpha=0.3, threshold=0.4, topk=4),
            o2m_weight=2.0, use_o2m_matcher_on_o2m_aux=False,
            normalization="local", normalize_by_valid_object_num=False)
        self.enable_lora()

    def enable_lora(self):
        """Sa2VA's base constructor freezes grounding, then this restores its adapters."""
        prefixes = ("transformer.encoder.", "transformer.decoder.",
                    "segmentation_head.", "dot_prod_scoring.")
        self.requires_grad_(False)
        enabled = set()
        for name, parameter in self.native.named_parameters():
            if name.startswith(prefixes) and name.endswith(LORA_SUFFIXES):
                parameter.requires_grad_(True)
                enabled.add(name)
        if not all(any(name.startswith(prefix) for name in enabled) for prefix in prefixes[:3]):
            raise RuntimeError("Expected LoRA in the MedSAM3 grounding encoder, decoder and mask head")

    def encode_lap(self, pixels):
        vision = self.native.backbone.vision_backbone
        vision.eval()
        dtype = next(vision.parameters()).dtype
        images = torch.stack(pixels).float()
        images = F.interpolate(images, size=(self.resolution, self.resolution),
                               mode="bilinear", align_corners=False, antialias=True)
        with torch.no_grad():
            return self.native.backbone.forward_image((images / 127.5 - 1).to(dtype=dtype))

    def forward(self, pixels, image_ids, seg_prompts, mask_batches=None, *, backbone_out=None):
        """Use the native prompt tensor slot after the text encoder."""
        queries = torch.arange(len(seg_prompts), device=seg_prompts.device)
        backbone_out = self.encode_lap(pixels) if backbone_out is None else dict(backbone_out)
        dtype = backbone_out["backbone_fpn"][-1].dtype
        backbone_out["language_features"] = seg_prompts.unsqueeze(0).to(dtype)
        backbone_out["language_mask"] = torch.zeros(
            len(seg_prompts), 1, dtype=torch.bool, device=seg_prompts.device)
        find = FindStage(img_ids=image_ids, text_ids=queries, input_boxes=None,
                         input_boxes_mask=None, input_boxes_label=None,
                         input_points=None, input_points_mask=None)
        targets = (_training_targets(mask_batches, self.resolution, seg_prompts.device)
                   if mask_batches is not None else None)
        geometry = self.native._get_dummy_prompt(len(seg_prompts))
        self.native.geometry_encoder.eval()
        output = self.native.forward_grounding(backbone_out, find, targets, geometry)
        if targets is None:
            return output
        stages = SAM3Output(iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE)
        stages.append([output])
        losses = self.criterion(stages, [self.native.back_convert(targets)])
        return losses[CORE_LOSS_KEY]

    def semantic_masks(self, output, image_sizes, canvas):
        """As in the standalone comparator, union candidates passing score and box NMS."""
        scores = output["pred_logits"].float().sigmoid().squeeze(-1)
        boxes = output["pred_boxes_xyxy"].float()
        masks = output["pred_masks"]
        if not (torch.isfinite(scores).all() and torch.isfinite(boxes).all()):
            raise FloatingPointError("Non-finite SAM3 detection output.")
        result = []
        for query_scores, query_boxes, query_masks, size in zip(scores, boxes, masks, image_sizes):
            selected = torch.nonzero(query_scores > self.score_threshold, as_tuple=True)[0]
            if not len(selected):
                result.append(torch.zeros(canvas, dtype=torch.bool, device=masks.device))
                continue
            keep = nms(query_boxes[selected], query_scores[selected], self.nms_threshold)
            logits = query_masks[selected[keep]].float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite SAM3 mask output.")
            original = F.interpolate((logits > 0)[None].float(), size=size,
                                     mode="bilinear", align_corners=False)[0]
            binary = (original > 0.5).any(dim=0, keepdim=True)
            resized = F.interpolate(binary[None].float(), size=canvas, mode="nearest")
            result.append(resized[0, 0].bool())
        return torch.stack(result)
