# Neural Image Style Transfer — EE655

**Course:** EE655 · Computer Vision & Deep Learning, IIT Kanpur
**Team:** Prashant Verma, Yuvraj, Abhishek Maurya, Ujjwal Bisaria

## What it does

Takes two images — a content image and a style image — and generates an output that preserves the structure of the first while adopting the texture and artistic feel of the second. Built from scratch in PyTorch based on Gatys et al. (2015).

## How it works

A pretrained frozen VGG-19 extracts feature representations at different depths. Shallow layers capture textures and edges, deeper layers capture structure and semantics. Starting from a noise image, the algorithm minimizes three losses:

- **Content loss** — MSE between feature maps of generated and content image at `conv4_2`
- **Style loss** — Gram matrix differences across `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv5_1`
- **TV loss** — penalizes high-frequency noise for spatial smoothness

L-BFGS is used as the optimizer, converging ~3–5x faster than Adam for this task.
## Running it

Designed for Google Colab with GPU. Open the notebook, run all cells top to bottom, and upload your content and style images when prompted. Runs at 256×256 on CPU, 512×512 on GPU.

Key parameters in the `CONFIG` block:

| Parameter | Default | Effect |
|---|---|---|
| `content_weight` (α) | 1e4 | Higher = more content preserved |
| `style_weight` (β) | 1e5 | Higher = stronger stylization |
| `tv_weight` | 1e-4 | Higher = smoother output |
| `num_steps` | 500 | More steps = better convergence |

## Key findings

- α/β ratio is the most important parameter — too low makes content unrecognizable, too high barely stylizes
- Using all 5 VGG style layers gives richer texture than any single layer alone
- TV loss is necessary — removing it causes visible noise artifacts at convergence
- L-BFGS converges significantly faster than Adam for this optimization task

## References

1. Gatys et al. (2015) — *A Neural Algorithm of Artistic Style*
2. Simonyan & Zisserman (2014) — *Very Deep Convolutional Networks (VGG)*
3. Johnson et al. (2016) — *Perceptual Losses for Real-Time Style Transfer*
4. Huang & Belongie (2017) — *Arbitrary Style Transfer with AdaIN*
