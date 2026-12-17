"""EXAONE 4.0-1.2B W4A16 GPTQ quantization pipeline using llmcompressor."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuantConfig:
    model_id: str = "LGAI-EXAONE/EXAONE-4.0-1.2B"
    dataset_id: str = "LGAI-EXAONE/MANTA-1M"
    output_dir: str = "./model"
    num_calibration_samples: int = 256
    max_seq_length: int = 512
    scheme: str = "W4A16"
    targets: tuple[str, ...] = ("Linear",)
    ignore: tuple[str, ...] = ("embed_tokens", "lm_head")


def run_quantization(cfg: QuantConfig) -> None:
    logger.info("Loading model and tokenizer: %s", cfg.model_id)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16)

    logger.info("Loading calibration dataset (%d samples): %s", cfg.num_calibration_samples, cfg.dataset_id)
    ds = load_dataset(cfg.dataset_id, split=f"train[:{cfg.num_calibration_samples}]")
    ds = ds.map(
        lambda ex: {
            "text": tokenizer.apply_chat_template(
                ex["conversations"], add_generation_prompt=True, tokenize=False
            )
        }
    )

    recipe = [
        GPTQModifier(
            scheme=cfg.scheme,
            targets=list(cfg.targets),
            ignore=list(cfg.ignore),
        )
    ]

    logger.info("Running one-shot GPTQ (%s)...", cfg.scheme)
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=cfg.max_seq_length,
        num_calibration_samples=cfg.num_calibration_samples,
    )

    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path, save_compressed=True)
    tokenizer.save_pretrained(out_path)
    logger.info("Saved quantized model to %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXAONE 4.0 W4A16 GPTQ Quantization")
    parser.add_argument("--model-id", default=QuantConfig.model_id)
    parser.add_argument("--output-dir", default=QuantConfig.output_dir)
    parser.add_argument("--samples", type=int, default=QuantConfig.num_calibration_samples)
    parser.add_argument("--max-seq-len", type=int, default=QuantConfig.max_seq_length)
    args = parser.parse_args()

    run_quantization(
        QuantConfig(
            model_id=args.model_id,
            output_dir=args.output_dir,
            num_calibration_samples=args.samples,
            max_seq_length=args.max_seq_len,
        )
    )
