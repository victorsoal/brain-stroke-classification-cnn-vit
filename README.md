# Brain Stroke Classification — CNN vs. Vision Transformer

A comparative study applying deep learning to classify brain CT scans into three categories: **Normal**, **Hemorrhagic**, and **Ischaemic** stroke. Built to explore how a convolutional architecture (CNN) compares against a transformer-based architecture (ViT) on a real medical imaging task.

## Overview

- **Dataset:** Public Kaggle brain CT scan dataset, 4,000+ images across 3 classes (moderate class imbalance)
- **Models compared:**
  - CNN — EfficientNet-B0 (pretrained, fine-tuned)
  - Vision Transformer — ViT-Base/16 (pretrained, fine-tuned)
- **Frameworks:** PyTorch, Hugging Face Transformers
- **Task type:** Multi-class image classification

## Results

| Model | Accuracy |
|---|---|
| CNN (EfficientNet-B0) | ~35–45% |
| ViT (Vision Transformer) | Lower than CNN |

CNN outperformed ViT in this setup. Both models used pretrained weights with **minimal fine-tuning**, which — combined with moderate class imbalance in the dataset — kept accuracy well below typical benchmarks for this type of task.

## What I learned

- **Pretrained weights alone aren't enough** for domain-specific medical imaging — CT scans differ significantly from the natural images (ImageNet, etc.) these models are typically pretrained on, so heavier fine-tuning is needed to adapt the learned features.
- **Class imbalance matters more than expected** — underrepresented categories likely hurt the model's ability to learn strong decision boundaries between classes.
- **CNNs generalized better than ViT at this scale** — Vision Transformers typically need larger datasets to outperform CNNs, since they lack CNNs' built-in inductive biases. With 4,000 images split three ways, the CNN's architectural advantages held up better.

## What I'd try next

- Full fine-tuning (unfreezing more layers) instead of minimal fine-tuning
- Data augmentation and class-weighting to address the imbalance
- Larger effective dataset via augmentation, given ViT's known data-hunger
- Cross-validation instead of a single train/test split, for a more reliable performance estimate

## Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `EfficientNet-B0` · `ViT-Base/16`

## Notebook

Full code and experiments: [Kaggle Notebook](https://www.kaggle.com/code/victoromileye/brain-stroke-classification-mandy)

---

*This was a self-directed learning project exploring applied deep learning on medical imaging — not a production or clinical tool.*
