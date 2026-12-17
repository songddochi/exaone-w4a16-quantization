# EXAONE 4.0-1.2B W4A16 GPTQ Quantization Pipeline

> **LG Aimers 8th Hackathon — LLM Compression Track**  
> **Score:** `0.5868` (Target Baseline `0.51` 초과 달성 · 팀 내 최고 점수)

---

## 1. Overview

초거대 언어모델(`LGAI-EXAONE/EXAONE-4.0-1.2B`)의 추론 메모리 및 연산량을 절감하기 위해 **GPTQ `W4A16` (4-bit Weight, 16-bit Activation) 양자화 파이프라인**을 구축했습니다.

- **Calibration Dataset**: `LGAI-EXAONE/MANTA-1M` (`256` samples, `max_seq_length=512`, chat template preprocessing)
- **Quantization Scope**: `Linear` layers targeted, while preserving `embed_tokens` and `lm_head` in higher precision to minimize accuracy degradation
- **Knowledge Sharing**: GPTQ/AWQ 논문 분석 및 `W4A16` 동작 원리를 도식화하여 팀 내 기술 세미나 주도

---

## 2. Pipeline Flow

```mermaid
flowchart LR
    A[Base Model<br/>EXAONE-4.0-1.2B bf16] --> D[llmcompressor oneshot<br/>GPTQModifier W4A16]
    B[Calibration Data<br/>MANTA-1M 256 samples] --> C[Chat Template<br/>Preprocessing]
    C --> D
    D --> E[Compressed Artifact<br/>Targets: Linear · Ignore: embed/lm_head]
```

---

## 3. Usage

```bash
pip install -r requirements.txt
python3 src/quantize_exaone.py --model-id LGAI-EXAONE/EXAONE-4.0-1.2B --output-dir ./model
```
