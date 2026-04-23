from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class PointHead(nn.Module):
    """Per scale output: 1 heatmap logit + 2 offset channels."""

    def __init__(self, channels: Iterable[int]) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBNAct(c, c, 3, 1),
                    nn.Conv2d(c, 3, kernel_size=1, stride=1, padding=0),
                )
                for c in channels
            ]
        )

    def forward(
        self, features: Sequence[torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        outputs = []
        for feature, branch in zip(features, self.branches):
            pred = branch(feature)
            outputs.append((pred[:, :1], pred[:, 1:3]))
        return outputs


class YOLOv8CenterPoint(nn.Module):
    """Reuse a pretrained YOLOv8 backbone/neck and replace detect head with point head."""

    def __init__(self, weights: str | Path) -> None:
        super().__init__()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "This model requires `ultralytics`. Install it with "
                "`pip install ultralytics`."
            ) from exc

        base_model = YOLO(str(weights)).model
        self.backbone_neck = base_model.model
        self.save = list(base_model.save)
        self.names = {0: "center"}

        detect = self.backbone_neck[-1]
        channels = [branch[0].conv.in_channels for branch in detect.cv2]
        self.head = PointHead(channels)
        self.strides = tuple(int(s) for s in detect.stride.tolist())

    def _forward_backbone_neck(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        features = None

        for module in self.backbone_neck:
            if module.f != -1:
                if isinstance(module.f, int):
                    module_input = outputs[module.f]
                else:
                    module_input = [x if src == -1 else outputs[src] for src in module.f]
            else:
                module_input = x

            if module is self.backbone_neck[-1]:
                features = module_input if isinstance(module_input, list) else [module_input]
                break

            x = module(module_input)
            outputs.append(x if module.i in self.save else None)

        if features is None:
            raise RuntimeError("Failed to collect backbone/neck features from YOLOv8.")
        return features

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self.head(self._forward_backbone_neck(x))


class YoloPointInferencer:
    """基于 YOLOv8 CenterPoint checkpoint 的单点推理器。"""

    DEFAULT_IMGSZ = 640
    DEFAULT_PAD_VALUE = 114

    def __init__(
        self,
        model_dir: str | Path,
        device: str | torch.device = "cpu",
        imgsz: int = DEFAULT_IMGSZ,
    ) -> None:
        self.device = torch.device(device)
        self.checkpoint_path = Path(model_dir)

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
            raise ValueError(
                f"Checkpoint must be a dict containing 'model_state': {self.checkpoint_path}"
            )

        ckpt_config = checkpoint.get("config", {})
        self.imgsz = int(ckpt_config.get("img_size", imgsz))
        pretrained = self._resolve_pretrained_path(ckpt_config.get("pretrained"))

        self.model = YOLOv8CenterPoint(weights=pretrained).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def _resolve_pretrained_path(self, configured_path: str | None) -> Path:
        if configured_path:
            pretrained = Path(configured_path)
            if pretrained.is_absolute() or pretrained.exists():
                return pretrained

            checkpoint_relative = self.checkpoint_path.parent / pretrained
            if checkpoint_relative.exists():
                return checkpoint_relative

            return pretrained

        return self.checkpoint_path.parent / "yolov8n.pt"

    # ------------------------------------------------------------------
    # 图像预处理
    # ------------------------------------------------------------------

    def _letterbox(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, int, int, int, int]:
        """将图像等比缩放并填充为正方形，返回 (canvas, scale, pad_w, pad_h, orig_w, orig_h)。"""
        h, w = image.shape[:2]
        scale = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full(
            (self.imgsz, self.imgsz, 3), self.DEFAULT_PAD_VALUE, dtype=np.uint8
        )
        pad_w = (self.imgsz - nw) // 2
        pad_h = (self.imgsz - nh) // 2
        canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
        return canvas, scale, pad_w, pad_h, w, h

    def _preprocess(
        self, bgr: np.ndarray
    ) -> tuple[torch.Tensor, float, int, int, int, int]:
        """BGR -> letterbox RGB 张量，同时返回还原坐标所需的元信息。"""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas, scale, pad_w, pad_h, orig_w, orig_h = self._letterbox(rgb)
        tensor = (
            torch.from_numpy(
                np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))
            )
            .unsqueeze(0)
            .float()
            .to(self.device)
        )
        return tensor, scale, pad_w, pad_h, orig_w, orig_h

    # ------------------------------------------------------------------
    # 后处理
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def _decode_single_point(
        outputs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """从多尺度热图输出中解码最优点，返回 letterbox 归一化坐标与置信度。"""
        best_points: list[torch.Tensor] = []
        best_scores: list[torch.Tensor] = []

        batch_size = outputs[0][0].shape[0]
        for batch_idx in range(batch_size):
            best_score = None
            best_point = None

            for pred_heatmap, pred_offset in outputs:
                heatmap = pred_heatmap[batch_idx, 0].sigmoid()
                h, w = heatmap.shape
                flat_idx = int(torch.argmax(heatmap).item())
                y = flat_idx // w
                x = flat_idx % w

                score = heatmap[y, x]
                dx = pred_offset[batch_idx, 0, y, x].sigmoid()
                dy = pred_offset[batch_idx, 1, y, x].sigmoid()
                point = torch.stack(((x + dx) / w, (y + dy) / h))

                if best_score is None or bool(score > best_score):
                    best_score = score
                    best_point = point

            best_points.append(best_point)
            best_scores.append(best_score)

        return torch.stack(best_points, dim=0), torch.stack(best_scores, dim=0)

    def _postprocess(
        self,
        outputs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        scale: float,
        pad_w: int,
        pad_h: int,
        orig_w: int,
        orig_h: int,
    ) -> tuple[float, float, float]:
        """将模型输出解码为原图像素坐标和置信度，返回 (px, py, score)。"""
        pred_points, pred_scores = self._decode_single_point(outputs)

        nx_lb = float(pred_points[0, 0])
        ny_lb = float(pred_points[0, 1])
        score = float(pred_scores[0])

        px = (nx_lb * self.imgsz - pad_w) / scale
        py = (ny_lb * self.imgsz - pad_h) / scale
        px = float(np.clip(px, 0.0, orig_w - 1.0))
        py = float(np.clip(py, 0.0, orig_h - 1.0))
        return px, py, score

    # ------------------------------------------------------------------
    # 公开推理接口
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer(self, bgr: np.ndarray) -> tuple[float, float, float]:
        """对单张 BGR 图像进行推理，返回 (px, py, score)（像素坐标）。

        Args:
            bgr: BGR 格式的 numpy 图像，形状为 (H, W, 3)。

        Returns:
            (px, py, score) — 预测点在原图中的像素坐标及置信度。
        """
        tensor, scale, pad_w, pad_h, orig_w, orig_h = self._preprocess(bgr)
        outputs = self.model(tensor)
        return self._postprocess(outputs, scale, pad_w, pad_h, orig_w, orig_h)

    @torch.no_grad()
    def infer_normalized(self, bgr: np.ndarray) -> tuple[float, float, float]:
        """对单张 BGR 图像进行推理，返回 (nx, ny, score)（归一化坐标 0~1）。"""
        px, py, score = self.infer(bgr)
        h, w = bgr.shape[:2]
        return px / w if w else 0.0, py / h if h else 0.0, score
