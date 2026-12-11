"""Model-only generation adapted from the pinned native VLN-CE agent.

Source: jzhzhang/NaVid-VLN-CE@ce2f804a43fb23f1d52431ec24be1acf74c3f4f4
MIT copyright (c) 2023 EPIC Lab; see LICENSE-UniNaVid.txt.
Changes: remove Habitat/visualization, isolate generation, explicit asset paths.
"""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer
from uninavid.model import LlavaLlamaAttForCausalLM
from uninavid.constants import (
    IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN, DEFAULT_IMAGE_PATCH_TOKEN,
)
from uninavid.conversation import conv_templates, SeparatorStyle
from uninavid.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria


class UniNaVidBackend:
    def __init__(self, config):
        model_path = config.get("model_path")
        if not model_path or not Path(model_path).is_dir():
            raise ValueError("model_path must be an existing Uni-NaVid checkpoint directory")
        model_path = str(Path(model_path).resolve())
        model_config = AutoConfig.from_pretrained(model_path)
        for key, override in (("mm_vision_tower", "vision_checkpoint"),
                              ("image_processor", "image_processor")):
            value = config.get(override) or getattr(model_config, key, None)
            if not value:
                raise ValueError(f"missing {override}")
            path = Path(value).expanduser()
            if not path.is_absolute():
                if not config.get("asset_root"):
                    raise ValueError(f"{override} is relative; configure asset_root or an absolute override")
                path = Path(config["asset_root"]).expanduser() / path
            if not path.exists():
                raise FileNotFoundError(f"{override}: {path}")
            setattr(model_config, key, str(path.resolve()))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        # Same full-checkpoint path as the upstream builder, with asset overrides.
        self.model = LlavaLlamaAttForCausalLM.from_pretrained(
            model_path, config=model_config, low_cpu_mem_usage=True,
            torch_dtype=torch.float16, device_map="auto",
        )
        if getattr(self.model.config, "mm_use_im_patch_token", True):
            self.tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if getattr(self.model.config, "mm_use_im_start_end", False):
            self.tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        self.model.resize_token_embeddings(len(self.tokenizer))
        vision_tower = self.model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(device="cuda", dtype=torch.float16)
        self.image_processor = vision_tower.image_processor
        self.model.config.model_path = model_path
        self.model.eval()
        self.conv_mode = "vicuna_v1"
        self.prompt_template = (
            "Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations and an image of the current observation <image>. Your assigned task is: '{}'. Analyze this series of images to determine your next four actions. The predicted action should be one of the following: forward, left, right, or stop."
        )

    def reset(self):
        self.rgb_list = []
        self.model.config.run_type = "eval"
        self.model.get_model().initialize_online_inference_nav_feat_cache()
        self.model.get_model().new_frames = 0

    def generate(self, frames, instruction):
        self.rgb_list = frames
        return self.predict_inference(self.prompt_template.format(instruction))

    def process_images(self, rgb_list):
        batch_image = np.asarray(rgb_list)
        self.model.get_model().new_frames = len(rgb_list)
        video = self.image_processor.preprocess(batch_image, return_tensors='pt')['pixel_values'].half().cuda()
        return [video]

    def predict_inference(self, prompt):
        question = prompt.replace(DEFAULT_IMAGE_TOKEN, '').replace('\n', '')
        qs = prompt
        VIDEO_START_SPECIAL_TOKEN = '<video_special>'
        VIDEO_END_SPECIAL_TOKEN = '</video_special>'
        IMAGE_START_TOKEN = '<image_special>'
        IMAGE_END_TOKEN = '</image_special>'
        NAVIGATION_SPECIAL_TOKEN = '[Navigation]'
        IAMGE_SEPARATOR = '<image_sep>'
        image_start_special_token = self.tokenizer(IMAGE_START_TOKEN, return_tensors='pt').input_ids[0][1:].cuda()
        image_end_special_token = self.tokenizer(IMAGE_END_TOKEN, return_tensors='pt').input_ids[0][1:].cuda()
        video_start_special_token = self.tokenizer(VIDEO_START_SPECIAL_TOKEN, return_tensors='pt').input_ids[0][1:].cuda()
        video_end_special_token = self.tokenizer(VIDEO_END_SPECIAL_TOKEN, return_tensors='pt').input_ids[0][1:].cuda()
        navigation_special_token = self.tokenizer(NAVIGATION_SPECIAL_TOKEN, return_tensors='pt').input_ids[0][1:].cuda()
        image_seperator = self.tokenizer(IAMGE_SEPARATOR, return_tensors='pt').input_ids[0][1:].cuda()
        if self.model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs.replace('<image>', '')
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs.replace('<image>', '')
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        token_prompt = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').cuda()
        indices_to_replace = torch.where(token_prompt == -200)[0]
        new_list = []
        while indices_to_replace.numel() > 0:
            idx = indices_to_replace[0]
            new_list.append(token_prompt[:idx])
            new_list.append(video_start_special_token)
            new_list.append(image_seperator)
            new_list.append(token_prompt[idx:idx + 1])
            new_list.append(video_end_special_token)
            new_list.append(image_start_special_token)
            new_list.append(image_end_special_token)
            new_list.append(navigation_special_token)
            token_prompt = token_prompt[idx + 1:]
            indices_to_replace = torch.where(token_prompt == -200)[0]
        if token_prompt.numel() > 0:
            new_list.append(token_prompt)
        input_ids = torch.cat(new_list, dim=0).unsqueeze(0)
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)
        imgs = self.process_images(self.rgb_list)
        self.rgb_list = []
        cur_prompt = question
        with torch.inference_mode():
            self.model.update_prompt([[cur_prompt]])
            output_ids = self.model.generate(input_ids, images=imgs, do_sample=True, temperature=0.2, max_new_tokens=1024, use_cache=True, stopping_criteria=[stopping_criteria])
        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()
        return outputs
