from typing import Optional

from transformers import AutoProcessor

from .qwenvl import Qwen2_5_VL


class LingshuMLLM(Qwen2_5_VL):
    """Sa2VA adapter for the complete Lingshu Qwen2.5-VL checkpoint.

    Lingshu's medical visual alignment lives in the vision encoder, multimodal
    merger, and language model.  This adapter therefore loads the full
    ``Qwen2_5_VLForConditionalGeneration`` checkpoint instead of transplanting
    only its language-model submodule.
    """

    def __init__(
            self,
            model_path: str,
            freeze_llm: bool = False,
            freeze_visual_encoder: bool = False,
            llm_lora: Optional[dict] = None,
            pretrained_pth: Optional[str] = None):
        super().__init__(
            model_path=model_path,
            freeze_llm=freeze_llm,
            freeze_visual_encoder=freeze_visual_encoder,
            llm_lora=llm_lora,
            pretrained_pth=pretrained_pth,
        )
        self.model_path = model_path

        model_type = getattr(self.model.config, 'model_type', None)
        if model_type != 'qwen2_5_vl':
            raise ValueError(
                'LingshuMLLM expects a Lingshu checkpoint based on '
                f'Qwen2.5-VL, but {model_path!r} reports model_type='
                f'{model_type!r}.')

    def _init_processor(self, image_processor, video_processor):
        """Keep Lingshu's processor configuration and chat template.

        Sa2VA adds its grounding tokens to ``self.tokenizer`` before this method
        runs.  Replacing the processor tokenizer with that instance preserves
        both the Lingshu preprocessing recipe and Sa2VA's new ``[SEG]`` token.
        """
        processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        processor.tokenizer = self.tokenizer
        processor.image_processor = image_processor
        if video_processor is not None:
            processor.video_processor = video_processor
        self.processor = processor
