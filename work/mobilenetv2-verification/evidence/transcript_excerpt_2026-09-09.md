# Transcript excerpt — origin of ResBlockInverted (2026-09-09)

Source: Claude Code session transcript `e735f766-5eed-4505-86cd-77ec3a53ef24.jsonl` (local, ~/.claude/projects/…).
The full transcript is not included (it is still being appended, so its hash is not stable). Each record below is quoted
verbatim from the JSONL line given; its SHA-256 is of that JSONL line's raw text.
Classification: author account (user messages) and AI-assistant account/implementation — NOT independent provenance evidence.

## Line 22444 · 2026-09-09T18:04:12.412Z · user · record sha256 `d79cde3a7de804b7982dce15d98778922901b254e19c6be7763f505fada25d96`

```text
Tôi đang có hướng novelty như sau: thay đổi LeakyRELU -> Conv1D sang Pointwise -> weightnorm -> SnakeBeta -> Depthwise -> weightnorm -> SnakeBeta -> Pointwise -> Weightnorm -> Linear và cả quá trình có residual block. Bạn thấy nó giống cấu trúc nào không?
```

## Line 22453 · 2026-09-09T18:05:09.484Z · assistant · record sha256 `7b31515972a7a04d67fe4a956313a0dec79536e3d7e3a35aaa0410e33e0b4c22`

```text
Có — cấu trúc bạn mô tả khớp gần như chính xác với 2 kiến trúc đã biết, và có 1 điểm chi tiết ("Linear" ở cuối) xác nhận rất rõ:

## 1. Gần nhất: MobileNetV2 Inverted Residual Block (MBConv)

Đây chính là "linear bottleneck" nổi tiếng trong paper MobileNetV2 (Sandler et al., 2018):

```
Pointwise (expand)  →  activation
Depthwise (spatial) →  activation
Pointwise (project) →  KHÔNG activation  ← "linear" bottleneck
+ residual (khi in/out channel khớp)
```

Chi tiết `Pointwise → Weightnorm → Linear` ở cuối (không có SnakeBeta sau lớp pointwise cuối) **chính là "linear bottleneck"** — phát hiện cốt lõi của MobileNetV2: áp phi tuyến lên representation đã bị nén xuống (bottleneck) sẽ phá hủy thông tin, nên lớp projection cuối phải để tuyến tính. Đúng thứ tự Pointwise(expand)→Depthwise→Pointwise(project, linear)→residual, chỉ khác 2 chỗ: MobileNetV2 dùng BatchNorm+ReLU6, bạn dùng weightnorm+SnakeBeta.

## 2. Cũng rất gần, và đúng domain hơn: Conformer Convolution Module

Conformer (Gulati et al., 2020 — chuẩn trong ASR/TTS hiện đại) dùng đúng bộ khung Pointwise→Depthwise→Pointwise+residual cho phần convolution module, thiết kế riêng cho tín hiệu speech (không phải ảnh như MobileNetV2). Nếu bạn định dùng block này thay ResBlock2 trong 1 vocoder audio, đây là tiền lệ gần domain hơn MobileNetV2.

## 3. Đáng chú ý: chính project này đã có 1 "họ hàng" của nó rồi

`banhmi_train/Vocos/convnext.py`'s `ConvNeXtBlock` (dùng trong backbone Vocos) cũng là **cùng họ "inverted bottleneck tách depthwise+pointwise"** — nhưng đảo thứ tự: **Depthwise trước** (k=7) → LayerNorm → Pointwise(expand) → GELU → Pointwise(project, linear) → LayerScale → residual. ConvNeXt cố tình đảo ngược MobileNetV2 (đặt depthwise lên đầu) vì lý do riêng của họ (token mixing trước channel mixing). Novelty của bạn quay lại **đúng thứ tự gốc MobileNetV2** (pointwise trước), không phải kiểu ConvNeXt — đây là 1 lựa chọn khác biệt thật, không phải trùng lặp với những gì project đã có.

**Câu hỏi kỹ thuật đáng làm rõ trước khi implement** (để tránh mơ hồ khi code):
1. Depthwise dùng kernel size bao nhiêu — giữ k=3+dilation kiểu ResBlock2 gốc, hay kernel lớn (k=7) kiểu ConvNeXt?
2. "Cả quá trình có residual" — residual bao quanh toàn bộ 3 lớp (đúng chuẩn MobileNetV2/ConvNeXt, 1 residual duy nhất), hay có residual ở từng lớp con (khác hẳn 2 kiến trúc trên)?
3. Pointwise(expand) giãn ra bao nhiêu lần channel (MobileNetV2 dùng 6x, ConvNeXt dùng 4x)?

Bạn muốn mình implement thử block này (theo mẫu MobileNetV2-order) rồi overfit-test thay thế ResBlock2 trong baseline, đúng phương pháp đã dùng cho MarGan không?
```

## Line 22456 · 2026-09-09T18:08:23.969Z · user · record sha256 `bd3bc30fc8426cdf5fb53b138d93c6761ccffb2d966252b853395f56bbc2f8eb`

```text
thử giúp tôi, cái này khác MarGan, MarGan bỏ đi không làm hướng đó nữa. Đây sẽ là hướng mới nhất
```

## Line 22469 · 2026-09-09T18:09:36.137Z · assistant · record sha256 `2f0fc0d90fb981167da641442ff3e7cb00e7ead71e0033999c3d9963bf0569eb`

Tool `Edit` on `resblocks.py` — inserted text:

```python
def remove_weight_norm(self):
        for layer in self.convs:
            remove_weight_norm(layer)


class ResBlockInverted(nn.Module):
    """Inverted-residual / MBConv-style block (MobileNetV2, Sandler et al.
    2018 -- also the shape of Conformer's convolution module): pointwise
    (expand) -> depthwise -> pointwise (project), single residual around
    the whole block, replacing ResBlock1/ResBlock2's parallel dilated-conv
    branches entirely (one block per stage, not multiple summed branches).

    Two deliberate departures from the two blocks above, both novel to
    this direction (not MarGan): weight_norm instead of MobileNetV2's
    BatchNorm (matches every other conv in this Generator, and avoids
    BatchNorm's batch-size sensitivity during GAN training), and the
    project's own SnakeBeta instead of ReLU6.

    Linear bottleneck (MobileNetV2's own term): the last pointwise conv
    has NO activation after it -- the paper's finding that nonlinearities
    destroy information when applied to an already-projected-down (here:
    back to `channels`, not the expanded `channels*expansion`) representation.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        activation_cls: ActivationCls = SnakeBeta,
        expansion: int = 2,
    ):
        super().__init__()
        hidden = channels * expansion
        self.pw_expand = weight_norm(Conv1d(channels, hidden, 1))
        self.act1 = activation_cls(hidden)
        self.dw = weight_norm(
            Conv1d(hidden, hidden, kernel_size, dilation=dilation, groups=hidden, padding=get_padding(kernel_size, dilation))
        )
        self.act2 = activation_cls(hidden)
        self.pw_project = weight_norm(Conv1d(hidden, channels, 1))  # linear bottleneck, no activation after
        for layer in (self.pw_expand, self.dw, self.pw_project):
            layer.apply(init_weights)

    def forward(self, x: torch.Tensor, x_mask=None) -> torch.Tensor:
        xt = self.pw_expand(x)
        xt = self.act1(xt)
        if x_mask is not None:
            xt = xt * x_mask
        xt = self.dw(xt)
        xt = self.act2(xt)
        if x_mask is not None:
            xt = xt * x_mask
        xt = self.pw_project(xt)
        x = xt + x
        if x_mask is not None:
            x = x * x_mask
        return x

    def remove_weight_norm(self):
        for layer in (self.pw_expand, self.dw, self.pw_project):
            remove_weight_norm(layer)
```

