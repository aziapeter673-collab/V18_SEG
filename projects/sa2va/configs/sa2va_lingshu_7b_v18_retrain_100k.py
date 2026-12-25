"""Single-GPU V18 training and AT1 validation."""

from mmengine.hooks import DistSamplerSeedHook, IterTimerHook, LoggerHook, ParamSchedulerHook
from mmengine.dataset import DefaultSampler
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR, LinearLR
from mmengine.runner import IterBasedTrainLoop
from peft import LoraConfig
from deepspeed.ops.adam import DeepSpeedCPUAdam
from transformers import AutoTokenizer, Qwen2_5_VLProcessor
from xtuner.dataset.samplers import LengthGroupedSampler
from xtuner.utils import PROMPT_TEMPLATE
from third_parts.mmdet.models.losses import CrossEntropyLoss, DiceLoss
from projects.sa2va.datasets.data_utils import ConcatDatasetSa2VA
from projects.sa2va.datasets.rj_fll_v16 import RJFLLV16Dataset, v16_collect_fn
from projects.sa2va.datasets.rj_fll_v18_retrain import RJFLLRetrainValDataset, retrain_val_collect_fn
from projects.sa2va.models import DirectResize
from projects.sa2va.models.mllm.lingshu import LingshuMLLM
from projects.sa2va.models.medsam3_seg_backend import MedSAM3SegBackend
from projects.sa2va.models.sa2va_v18_retrain import Sa2VAV18Retrain
from projects.sa2va.aux_joint_runtime import AuxSmokeSampler
from projects.sa2va.v18_retrain_runtime import V18RetrainAuditHook
from projects.sa2va.v18_retrain_val import AT1Metric, V18RetrainValLoop


def _load_env(key, default):
    """Read KEY from the repo-root .env without importing environment helpers."""
    # Use the builtin importer because MMEngine represents normal config imports
    # as lazy objects, which cannot expose ``os.environ`` while parsing.
    environment_value = __import__('os').environ.get(key)
    if environment_value is not None:
        return environment_value
    try:
        with open('.env') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and \
                        line.split('=', 1)[0].strip() == key:
                    return line.split('=', 1)[1].strip()
    except OSError:
        pass
    return default


def _env_flag(key, default='0'):
    return _load_env(key, default).strip().lower() in ('1', 'true', 'yes', 'on')


def _env_csv_floats(key, default):
    values = tuple(float(item.strip()) for item in _load_env(key, default).split(','))
    if len(values) != 3:
        raise ValueError(f'{key} must contain three comma-separated numbers')
    return values

# Full Lingshu checkpoint. This one path supplies the vision encoder,
# multimodal merger, language model, tokenizer, and processor.
path = _load_env(
    'SA2VA_LINGSHU_PATH',
    'pretrained/lingshu/Lingshu-7B',
)

pretrained_pth = None
pretrained_non_mllm_pth = None
prompt_template = PROMPT_TEMPLATE.qwen_chat
optim_type = DeepSpeedCPUAdam
lr = 4e-5
betas = (0.9, 0.999)
weight_decay = 0.05
max_norm = 1
warmup_ratio = 0.05
TOTAL_ITERATIONS = int(_load_env('RJ_FLL_TOTAL_ITERS', '100000'))
if TOTAL_ITERATIONS not in (8,100000):
    raise ValueError('Use 100000 formal iterations or the fixed 8-iteration smoke')
WARMUP_ITERATIONS = max(1, min(TOTAL_ITERATIONS-1, int(TOTAL_ITERATIONS*warmup_ratio)))
RJ_FLL_ANNOTATIONS_DIR = _load_env('RJ_FLL_ANNOTATIONS_DIR', '').strip()
RJ_FLL_ENABLED = bool(RJ_FLL_ANNOTATIONS_DIR)
RJ_FLL_IMAGE_ROOT = _load_env('RJ_FLL_IMAGE_ROOT', '').strip() or None
RJ_FLL_MASK_ROOT = _load_env('RJ_FLL_MASK_ROOT', '').strip() or None
RJ_FLL_DCE_MANIFEST = _load_env(
    'RJ_FLL_DCE_MANIFEST',
    'projects/sa2va/configs/dce_v1_manifest.tsv',
).strip()
if RJ_FLL_ENABLED and not RJ_FLL_DCE_MANIFEST:
    raise ValueError('RJ_FLL_DCE_MANIFEST must point to the audited DCE manifest')

RJ_FLL_LANGUAGE_STAGE = "english_warmup"
RJ_FLL_LANGUAGE_WEIGHTS = dict(en=1., zh=0., mixed=0.)
if not RJ_FLL_ENABLED:
    raise ValueError("Set RJ_FLL_ANNOTATIONS_DIR")
batch_size = int(_load_env('RJ_FLL_BATCH_SIZE', '1'))
accumulative_counts = int(_load_env('RJ_FLL_ACCUMULATIVE_COUNTS', '4'))
dataloader_num_workers = int(_load_env('RJ_FLL_WORKERS', '2'))
max_epochs = int(_load_env('RJ_FLL_MAX_EPOCHS', '1'))
max_length = int(_load_env('RJ_FLL_MAX_LENGTH', '3072'))
rj_fll_val_batch_size = int(
    _load_env('RJ_FLL_VAL_BATCH_SIZE', '1'))
rj_fll_val_workers = int(_load_env('RJ_FLL_VAL_WORKERS', '2'))
rj_fll_val_max_samples = int(
    _load_env('RJ_FLL_VAL_MAX_SAMPLES', '512'))
# XTuner's TrainLoop is iteration-based even when max_epochs is supplied.
rj_fll_val_interval = int(
    _load_env('RJ_FLL_VAL_INTERVAL', '5000'))
rj_fll_val_begin = int(
    _load_env('RJ_FLL_VAL_BEGIN', str(rj_fll_val_interval)))
if rj_fll_val_interval <= 0 or rj_fll_val_begin <= 0:
    raise ValueError(
        'RJ_FLL_VAL_INTERVAL and RJ_FLL_VAL_BEGIN must be positive')

special_tokens = ['[SEG]', '<p>', '</p>', '<vp>', '</vp>']

tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=path,
    trust_remote_code=True,
    padding_side='right')

extra_image_processor = dict(
    type=DirectResize,
    target_length=1024,
)


#######################################################################
#            PART 2  Model & Tokenizer & Image Processor              #
#######################################################################

model = dict(
    type=Sa2VAV18Retrain,
    mask_dice_weight=15.0,
    grounding_img_size=1008,
    training_bs=batch_size,
    special_tokens=special_tokens,
    pretrained_pth=pretrained_pth,
    pretrained_non_mllm_pth=pretrained_non_mllm_pth,
    loss_sample_points=True,
    frozen_sam2_decoder=True,
    arch_type='qwen',
    mllm=dict(
        type=LingshuMLLM,
        model_path=path,
        # LoRA re-enables trainable adapters inside the otherwise frozen LLM.
        freeze_llm=True,
        # Keep Lingshu's medical visual representation intact by default.
        freeze_visual_encoder=True,
        llm_lora=dict(
            type=LoraConfig,
            r=128,
            lora_alpha=256,
            lora_dropout=0.05,
            bias='none',
            task_type='CAUSAL_LM',
            modules_to_save=['lm_head', 'embed_tokens'],
            target_modules=None,
        ),
    ),
    tokenizer=tokenizer,
    grounding_encoder=dict(
        type=MedSAM3SegBackend,
        checkpoint=__import__("os").environ["MEDSAM3_SAM3_CKPT"],
        author_lora=__import__("os").environ["MEDSAM3_AUTHOR_LORA_CKPT"],
    ),
    loss_mask=dict(
        type=CrossEntropyLoss,
        use_sigmoid=True,
        reduction='mean',
        loss_weight=2.0),
    loss_dice=dict(
        type=DiceLoss,
        use_sigmoid=True,
        activate=True,
        reduction='mean',
        naive_dice=True,
        eps=1.0,
        loss_weight=0.5)
)

sa2va_default_dataset_configs = dict(
    tokenizer=tokenizer,
    special_tokens=special_tokens,
    extra_image_processor=extra_image_processor,
    prompt_template=prompt_template,
    max_length=max_length,
    arch_type='qwen',
    preprocessor=dict(
        type=Qwen2_5_VLProcessor.from_pretrained,
        pretrained_model_name_or_path=path,
        trust_remote_code=True,
    )
)

rj_fll_training_config = dict(
    type=RJFLLV16Dataset,
    semantic_side=280,
    name=f'V18_LAP_{RJ_FLL_LANGUAGE_STAGE}',
    annotations_dir=RJ_FLL_ANNOTATIONS_DIR,
    image_root=RJ_FLL_IMAGE_ROOT,
    mask_root=RJ_FLL_MASK_ROOT,

    manifest_file=RJ_FLL_DCE_MANIFEST,
    phases=('lap','preartery','pv','delay','adc','dwi(b0)','dwi(b1)','ip','op','t2'),
    main_phase='lap',
    balance_lesions=True,
    balance_labels=(16, 17, 18, 20, 21),
    target_epoch_samples=70000,
    priority_labels=(20, 21),
    priority_weight=2.0,
    balance_seed_offset=9173,
    split=_load_env('RJ_FLL_SPLIT', 'train').strip().lower(),
    split_ratios=_env_csv_floats('RJ_FLL_SPLIT_RATIOS', '0.8,0.1,0.1'),
    split_seed=int(_load_env('RJ_FLL_SPLIT_SEED', '20260928')),
    language_weights=RJ_FLL_LANGUAGE_WEIGHTS,
    num_classes_per_sample=int(
        _load_env('RJ_FLL_TARGETS_PER_SAMPLE', '5')),
    lesion_sampling_weight=float(
        _load_env('RJ_FLL_LESION_SAMPLING_WEIGHT', '5.0')),
    include_union_targets=_env_flag('RJ_FLL_INCLUDE_UNION_TARGETS', '0'),
    answer_template='[SEG].',
    volume_cache_size=int(_load_env('RJ_FLL_VOLUME_CACHE_SIZE', '1')),
    index_cache_dir=(
        _load_env('RJ_FLL_INDEX_CACHE_DIR', '').strip() or None),
    repeats=float(_load_env('RJ_FLL_REPEATS', '1.0')),
    **sa2va_default_dataset_configs,
)
active_training_configs = [rj_fll_training_config]

train_dataset = dict(
    type=ConcatDatasetSa2VA,
    datasets=active_training_configs,
)

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=dataloader_num_workers,
    dataset=train_dataset,
    sampler=dict(
        type=LengthGroupedSampler,
        length_property='modality_length',
        per_device_batch_size=batch_size * accumulative_counts),
    collate_fn=dict(type=v16_collect_fn)
)

rj_fll_validation_config = dict(
    type=RJFLLRetrainValDataset,
    semantic_side=280,
    name='V18_LAP_validation',
    annotations_dir=RJ_FLL_ANNOTATIONS_DIR,
    image_root=RJ_FLL_IMAGE_ROOT,
    mask_root=RJ_FLL_MASK_ROOT,

    manifest_file=RJ_FLL_DCE_MANIFEST,
    phases=('lap','preartery','pv','delay','adc','dwi(b0)','dwi(b1)','ip','op','t2'),
    main_phase='lap',
    balance_lesions=False,
    balance_labels=(16, 17, 18, 20, 21),
    target_epoch_samples=70000,
    priority_labels=(20, 21),
    priority_weight=2.0,
    balance_seed_offset=9173,
    split='val',
    split_ratios=_env_csv_floats(
        'RJ_FLL_SPLIT_RATIOS', '0.8,0.1,0.1'),
    split_seed=int(_load_env('RJ_FLL_SPLIT_SEED', '20260928')),
    language_weights=RJ_FLL_LANGUAGE_WEIGHTS,
    num_classes_per_sample=int(
        _load_env('RJ_FLL_VAL_TARGETS_PER_SAMPLE', '5')),
    lesion_sampling_weight=float(
        _load_env('RJ_FLL_LESION_SAMPLING_WEIGHT', '5.0')),
    include_union_targets=False,
    answer_template='[SEG].',
    volume_cache_size=int(
        _load_env('RJ_FLL_VAL_VOLUME_CACHE_SIZE', '1')),
    index_cache_dir=(
        _load_env('RJ_FLL_INDEX_CACHE_DIR', '').strip() or None),
    max_samples=rj_fll_val_max_samples,
    deterministic_sampling=True,
    return_metadata=True,
    repeats=1.0,
    **sa2va_default_dataset_configs,
)
val_dataloader = dict(
    batch_size=rj_fll_val_batch_size,
    num_workers=rj_fll_val_workers,
    dataset=rj_fll_validation_config,
    sampler=dict(type=DefaultSampler, shuffle=False),
    collate_fn=dict(type=retrain_val_collect_fn),
)

v18_smoke = _env_flag("RJ_FLL_V18_MEDSAM3_SMOKE")
val_cfg = dict(type=V18RetrainValLoop)
val_evaluator = [dict(type=AT1Metric, prefix="rjfll", threshold=0.0, require_all_labels=not v18_smoke)]

#######################################################################
#                    PART 4  Scheduler & Optimizer                    #
#######################################################################

optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(
        type=optim_type, lr=lr, betas=betas, weight_decay=weight_decay),
    clip_grad=dict(max_norm=max_norm, error_if_nonfinite=False),
    accumulative_counts=accumulative_counts,
    loss_scale='dynamic',
    dtype='bfloat16'
)

param_scheduler = [
    dict(type=LinearLR,start_factor=1e-5,by_epoch=False,begin=0,end=WARMUP_ITERATIONS),
    dict(type=CosineAnnealingLR,eta_min=1e-6,by_epoch=False,
         begin=WARMUP_ITERATIONS,end=TOTAL_ITERATIONS,T_max=TOTAL_ITERATIONS-WARMUP_ITERATIONS),
]
train_cfg = dict(type=IterBasedTrainLoop,max_iters=TOTAL_ITERATIONS,
                 val_begin=rj_fll_val_begin,val_interval=rj_fll_val_interval)


custom_hooks = [dict(type=V18RetrainAuditHook, smoke=v18_smoke)]
if v18_smoke:
    train_dataloader['sampler'] = dict(type=AuxSmokeSampler,
        index_file=_load_env('RJ_FLL_AUX_PREFLIGHT_FILE',''))
default_hooks = dict(
    timer=dict(type=IterTimerHook),
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=1 if v18_smoke else 10),
    param_scheduler=dict(type=ParamSchedulerHook),
    checkpoint=None,
    sampler_seed=dict(type=DistSamplerSeedHook),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

visualizer = None
log_level = 'INFO'
load_from = None
resume = False
randomness = dict(seed=20260928, deterministic=False)
log_processor = dict(by_epoch=False)
