# Text-Driven Image Editing with Stable Diffusion

Implementation and evaluation of diffusion-based image editing methods on [PIE-Bench](https://github.com/cure-lab/PnPInversion), built on Stable Diffusion v1.4:

- **DDIM inversion + Prompt-to-Prompt** (baseline)
- **Direct Inversion (PnP Inversion) + Prompt-to-Prompt** (baseline)
- **ControlNet** with **human pose** and **depth** conditioning, used alone and combined with the two baselines

The DDIM sampler, DDIM inversion, Prompt-to-Prompt attention control, the Direct Inversion correction and the ControlNet sampling loop are implemented from scratch on top of the pretrained networks from `diffusers`.

## Methods

| Method | Inversion | Editing | Spatial condition |
| --- | --- | --- | --- |
| `ddim+p2p` | DDIM | Prompt-to-Prompt | none |
| `directinversion+p2p` | DDIM + source-branch correction | Prompt-to-Prompt | none |
| `controlnet-{pose,depth}` | none (generation from noise) | target prompt | pose / depth of the source image |
| `ddim+controlnet-{pose,depth}` | DDIM (with ControlNet) | target prompt | pose / depth |
| `ddim+p2p+controlnet-{pose,depth}` | DDIM (with ControlNet) | Prompt-to-Prompt | pose / depth |
| `directinversion+p2p+controlnet-{pose,depth}` | Direct Inversion (with ControlNet) | Prompt-to-Prompt | pose / depth |

**DDIM inversion.** The deterministic DDIM update is run backwards, from the image latent $z_0$ to $z_T$, using $\epsilon_\theta(z_{t-1}, t)$ in place of the unknown $\epsilon_\theta(z_t, t)$. The source prompt is used with guidance scale 1. The whole path $z^*_0, \dots, z^*_T$ is stored.

**Prompt-to-Prompt.** A source branch (source prompt) and a target branch (target prompt) are denoised together from $z^*_T$. The target branch copies the source cross-attention maps for shared words (first 40% of the steps), re-weights the edited word by 2, copies the self-attention maps at resolutions up to 32×32 (first 60% of the steps), and applies a local blend that keeps the source latent outside the attention mask of the edited words.

**Direct Inversion.** After each step, only the source branch is moved back onto the inversion path, $z^{src}_{t-1} \leftarrow z^{src}_{t-1} + (z^*_{t-1} - z^{src}_{t-1})$. The target branch keeps the usual guided update. The source branch then reconstructs the input exactly, and the target branch receives attention maps from the right image.

**ControlNet.** A trainable copy of the UNet encoder reads the condition map and adds residuals to the skip connections and middle block of the frozen UNet, through zero-initialized convolutions. Pose maps come from OpenPose and depth maps from DPT (MiDaS). The residuals are added in every UNet call: during inversion, in both branches and in both halves of classifier-free guidance.

## Installation

Python 3.10 or newer and a CUDA GPU are recommended.

Pretrained weights are downloaded from the Hugging Face Hub on first use:

| Component | Model |
| --- | --- |
| Diffusion model | `CompVis/stable-diffusion-v1-4` |
| ControlNet (pose) | `lllyasviel/control_v11p_sd15_openpose` |
| ControlNet (depth) | `lllyasviel/control_v11f1p_sd15_depth` |
| Pose detector | OpenPose from `lllyasviel/Annotators` (via `controlnet_aux`) |
| Depth estimator | `Intel/dpt-hybrid-midas` |
| Metrics | LPIPS (SqueezeNet), CLIP `openai/clip-vit-large-patch14` |

The ControlNet v1.1 weights were trained on Stable Diffusion 1.5, which has the same architecture as 1.4, so they attach directly to the v1.4 UNet. Other checkpoints can be passed with `--pose_controlnet` and `--depth_controlnet`.

## Data

Download PIE-Bench (link in the [PnP Inversion repository](https://github.com/cure-lab/PnPInversion)) and place it as:

```
data/
  mapping_file.json
  annotation_images/
    0_random_140/
    1_change_object_80/
    ...
    9_change_style_80/
```

PIE-Bench is released for non-commercial research use.

## Usage

For the full pipeline (conditions, editing, evaluation, tables and a qualitative figure):

```bash
bash scripts/run_all.sh
DATA=data OUT=output bash scripts/run_all.sh --categories 1 5 --limit 20
```

For each step:

```bash
python scripts/extract_conditions.py --data_path data --output_path output
python scripts/run_benchmark.py --data_path data --output_path output
python scripts/evaluate.py --data_path data --output_path output --condition_metrics
python scripts/summarize.py --output_path output
python scripts/make_figure.py --data_path data --output_path output --per_category 1
```

For specific methods or editing types:

```bash
python scripts/run_benchmark.py --methods ddim+p2p directinversion+p2p --categories 0 1 2
python scripts/run_benchmark.py --methods controlnet-pose directinversion+p2p+controlnet-pose --keys 000000000000
```

## Outputs

```
output/
  conditions/{pose,depth}/<image>.png       condition maps of the source images
  conditions/has_person.json                images where OpenPose found a person
  <method>/annotation_images/<image>.png    [source | reconstruction or condition | edit]
  timing.csv                                seconds per image and method
  metrics/<method>.csv                      per-image metrics
  results/summary.md, tables.tex, *.csv     aggregated tables
  results/qualitative.png                   comparison figure
```

Outputs are saved as lossless PNG files. The edited image is the right-most 512×512 crop of each panel.

## Metrics

Following PIE-Bench, with the editing mask $M$ decoded from the annotations:

| Metric | Region | Measures |
| --- | --- | --- |
| SSIM, LPIPS, PSNR | outside $M$ | background preservation |
| CLIP similarity | whole image and inside $M$ | agreement with the target prompt |
| Reconstruction PSNR, SSIM, LPIPS | whole image | quality of the source branch |
| Pose PCK | images with a detected person | fraction of source keypoints found within 5% of the image size in the edit |
| Depth L1 | whole image | change of the normalized depth map |

`summarize.py` reports every metric per method, on the images with a detected person, and per editing type.

## Tests

```bash
pytest -q
```

## Repo structure

```
dgm_edit/
  ddim.py          noise schedule, DDIM step, DDIM inversion, classifier-free guidance
  p2p.py           token alignment, Prompt-to-Prompt controller, local blend, attention processor
  controlnet.py    ControlNet loading and residuals
  conditions.py    OpenPose and depth maps, condition cache
  editor.py        all editing methods
  data.py          PIE-Bench loading and mask decoding
  metrics.py       SSIM, LPIPS, PSNR, CLIP, pose PCK, depth L1
  plotting.py      comparison grids
  utils.py         image and latent helpers
scripts/           command-line entry points
tests/             unit and end-to-end tests
```

## References

- J. Song, C. Meng, S. Ermon. Denoising Diffusion Implicit Models. ICLR 2021.
- X. Ju, A. Zeng, Y. Bian, S. Liu, Q. Xu. PnP Inversion: Boosting Diffusion-based Editing with 3 Lines of Code. ICLR 2024.
- A. Hertz, R. Mokady, J. Tenenbaum, K. Aberman, Y. Pritch, D. Cohen-Or. Prompt-to-Prompt Image Editing with Cross-Attention Control. ICLR 2023.
- L. Zhang, A. Rao, M. Agrawala. Adding Conditional Control to Text-to-Image Diffusion Models. ICCV 2023.
- R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.

The Prompt-to-Prompt controller reproduces the behavior of the controller in the [PnP Inversion code](https://github.com/cure-lab/PnPInversion), and gives identical attention maps and blended latents on the same inputs.
