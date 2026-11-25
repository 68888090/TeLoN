# Nodule-TRACE

Given two chest CT scans and a Chinese text query, Nodule-TRACE locates nodules on the follow-up scan that meet the requested change condition.

## Installation

On Linux with Python 3.10 and CUDA-enabled PyTorch 2.1.2, run `python -m pip install .` from the repository root. Set up nnU-Net (`nnunetv2==2.8.1`, PyTorch 2.5.1) in a separate environment.

## Inference

Supply two aligned CT scans from the same patient, in chronological order, as NIfTI volumes in Hounsfield units. Inference requires separate model checkpoints and the [Chinese BERT tokenizer and configuration](https://huggingface.co/google-bert/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea). Replace the example paths with your own.

```sh
nodule-trace-infer \
  --early baseline.nii.gz --late followup.nii.gz --aligned \
  --query '找出质量增大的结节' --family G \
  --nnunet-model weights/detector --nnunet-python /path/to/detector-env/bin/python \
  --image-parent weights/base.pth --warm-start weights/warm-start.pth \
  --be7 weights/fusion.pth --bert weights/bert --output results
```

Set `--family` to `G` for increased nodule mass, `S` for solid-component progression, or `G_AND_S` for both. Use a new output directory. It will contain `predictions.json` with paired locations, scores and selection flags, and two NIfTI masks of the selected nodules, one per scan.
