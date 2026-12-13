import numpy as np
import torch

NAN = float("nan")


def to_tensor(image, keep=None):
    x = torch.from_numpy(np.ascontiguousarray(image)).float() / 255.0
    if keep is not None:
        x = x * torch.from_numpy(np.ascontiguousarray(keep)).float()[..., None]
    return x.permute(2, 0, 1).unsqueeze(0)


class EditMetrics:
    def __init__(self, device="cuda", clip_model="openai/clip-vit-large-patch14", lpips_net="squeeze"):
        self.device = device
        self.clip_model = clip_model
        self.lpips_net = lpips_net
        self._metrics = {}

    def metric(self, name):
        if name not in self._metrics:
            if name == "ssim":
                from torchmetrics.image import StructuralSimilarityIndexMeasure
                m = StructuralSimilarityIndexMeasure(data_range=1.0)
            elif name == "psnr":
                from torchmetrics.image import PeakSignalNoiseRatio
                m = PeakSignalNoiseRatio(data_range=1.0)
            elif name == "lpips":
                from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
                m = LearnedPerceptualImagePatchSimilarity(net_type=self.lpips_net)
            elif name == "clip":
                from torchmetrics.multimodal import CLIPScore
                m = CLIPScore(model_name_or_path=self.clip_model)
            else:
                raise ValueError(name)
            self._metrics[name] = m.to(self.device)
        return self._metrics[name]

    @torch.no_grad()
    def _pairwise(self, name, a, b, keep=None, signed=False):
        x = to_tensor(a, keep).to(self.device)
        y = to_tensor(b, keep).to(self.device)
        if signed:
            x, y = x * 2 - 1, y * 2 - 1
        m = self.metric(name)
        value = m(x, y).item()
        m.reset()
        return value

    def ssim(self, a, b, keep=None):
        return self._pairwise("ssim", a, b, keep)

    def psnr(self, a, b, keep=None):
        return self._pairwise("psnr", a, b, keep)

    def lpips(self, a, b, keep=None):
        return self._pairwise("lpips", a, b, keep, signed=True)

    @torch.no_grad()
    def clip(self, image, text, keep=None):
        if keep is not None:
            image = (image * keep[..., None]).astype(np.uint8)
        x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).to(self.device)
        m = self.metric("clip")
        value = m(x, text).item()
        m.reset()
        return value

    def edit_scores(self, source, edited, edit_mask, target_prompt, use=("ssim", "lpips", "psnr", "clip")):
        keep = 1.0 - edit_mask
        has_bg = keep.sum() > 0
        has_fg = edit_mask.sum() > 0
        out = {}
        if "ssim" in use:
            out["ssim_unedit"] = self.ssim(source, edited, keep) if has_bg else NAN
        if "lpips" in use:
            out["lpips_unedit"] = self.lpips(source, edited, keep) if has_bg else NAN
        if "psnr" in use:
            out["psnr_unedit"] = self.psnr(source, edited, keep) if has_bg else NAN
        if "clip" in use:
            out["clip_whole"] = self.clip(edited, target_prompt)
            out["clip_edit"] = self.clip(edited, target_prompt, edit_mask) if has_fg else NAN
        return out

    def recon_scores(self, source, recon, use=("ssim", "lpips", "psnr")):
        out = {}
        if "psnr" in use:
            out["recon_psnr"] = self.psnr(source, recon)
        if "ssim" in use:
            out["recon_ssim"] = self.ssim(source, recon)
        if "lpips" in use:
            out["recon_lpips"] = self.lpips(source, recon)
        return out


def pose_pck(src_people, edit_people, threshold=0.05):
    scores = []
    for src in src_people:
        visible = ~np.isnan(src[:, 0])
        if not visible.any():
            continue
        best = 0.0
        for edit in edit_people:
            dist = np.linalg.norm(src[visible] - edit[visible], axis=1)
            hits = np.nan_to_num(dist, nan=np.inf) < threshold
            best = max(best, float(hits.mean()))
        scores.append(best)
    return float(np.mean(scores)) if scores else NAN


def depth_l1(src_depth, edit_depth, keep=None):
    diff = np.abs(src_depth.astype(np.float64) - edit_depth.astype(np.float64))
    if keep is None:
        return float(diff.mean())
    total = keep.sum()
    return float((diff * keep).sum() / total) if total > 0 else NAN
