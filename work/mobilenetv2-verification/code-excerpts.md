# Code excerpts

Repository `BanhmiTTS` HEAD `0a9bec22e314023e7c3a01f52fc8844f9e323e2c`; Piper clone HEAD `73c04d81d5590ecc46e522de3601ce7fb29fc2be`.
Tracked changes in cited paths: `none`.
These are CURRENT files (category A). Historical runtime bytes were not recorded.

## `banhmi_train/vits/utils/resblocks.py`
SHA-256 (bytes) `6c5c9422529a056a733a84d47739076ecb70dbbee3e84a6f6a9ee3a93444efe5`; LF-text `cb9875ea1cec5c2028013043b7922b147d724ad70e29b0e3139e331c5211da7f`

### L1–L17 — imports
```python
   1  """HiFi-GAN-style residual dilated-conv blocks used inside Generator's
   2  upsampling stack. `activation_cls` is pluggable (SnakeBeta/LeakyReLUActivation,
   3  see Generator) so this block's activation always matches the rest of the
   4  Generator's choice.
   5  """
   6  import typing
   7  
   8  import torch
   9  from torch import nn
  10  from torch.nn import Conv1d
  11  from torch.nn.utils import remove_weight_norm, weight_norm
  12  
  13  from .commons import get_padding, init_weights
  14  from .normalization import SnakeBeta
  15  
  16  ActivationCls = typing.Callable[[int], nn.Module]
  17  
```

### L70–L104 — ResBlock2 (HiFi-GAN baseline block)
```python
  70  class ResBlock2(nn.Module):
  71      """Two-conv-pair variant of ResBlock1 (fewer dilations, lighter)."""
  72  
  73      def __init__(
  74          self,
  75          channels: int,
  76          kernel_size: int = 3,
  77          dilation: typing.Tuple[int, ...] = (1, 3),
  78          activation_cls: ActivationCls = SnakeBeta,
  79      ):
  80          super().__init__()
  81          self.snakes = nn.ModuleList([activation_cls(channels) for _ in dilation])
  82          self.convs = nn.ModuleList(
  83              [
  84                  weight_norm(
  85                      Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d))
  86                  )
  87                  for d in dilation
  88              ]
  89          )
  90          self.convs.apply(init_weights)
  91  
  92      def forward(self, x: torch.Tensor, x_mask=None) -> torch.Tensor:
  93          for snake, conv in zip(self.snakes, self.convs):
  94              xt = snake(x)
  95              if x_mask is not None:
  96                  xt = xt * x_mask
  97              x = conv(xt) + x
  98          if x_mask is not None:
  99              x = x * x_mask
 100          return x
 101  
 102      def remove_weight_norm(self):
 103          for layer in self.convs:
 104              remove_weight_norm(layer)
```

### L107–L172 — ResBlockInverted: docstring, __init__, forward
```python
 107  class ResBlockInverted(nn.Module):
 108      """Inverted-residual / MBConv-style block (MobileNetV2, Sandler et al.
 109      2018 -- also the shape of Conformer's convolution module): pointwise
 110      (expand) -> depthwise -> pointwise (project), single residual around
 111      the whole block, replacing ResBlock1/ResBlock2's parallel dilated-conv
 112      branches entirely (one block per stage, not multiple summed branches).
 113  
 114      Two deliberate departures from the two blocks above, both novel to
 115      this direction (not MarGan): weight_norm instead of MobileNetV2's
 116      BatchNorm (matches every other conv in this Generator, and avoids
 117      BatchNorm's batch-size sensitivity during GAN training), and the
 118      project's own SnakeBeta instead of ReLU6.
 119  
 120      Linear bottleneck (MobileNetV2's own term): the last pointwise conv
 121      has NO activation after it -- the paper's finding that nonlinearities
 122      destroy information when applied to an already-projected-down (here:
 123      back to `channels`, not the expanded `channels*expansion`) representation.
 124      """
 125  
 126      def __init__(
 127          self,
 128          channels: int,
 129          kernel_size: int = 7,
 130          dilation: int = 1,
 131          activation_cls: ActivationCls = SnakeBeta,
 132          expansion: int = 2,
 133      ):
 134          super().__init__()
 135          hidden = channels * expansion
 136          self.pw_expand = weight_norm(Conv1d(channels, hidden, 1))
 137          self.act1 = activation_cls(hidden)
 138          self.dw = weight_norm(
 139              Conv1d(hidden, hidden, kernel_size, dilation=dilation, groups=hidden, padding=get_padding(kernel_size, dilation))
 140          )
 141          self.act2 = activation_cls(hidden)
 142          self.pw_project = weight_norm(Conv1d(hidden, channels, 1))  # linear bottleneck, no activation after
 143          for layer in (self.pw_expand, self.dw, self.pw_project):
 144              layer.apply(init_weights)
 145          # Zero-init pw_project so the block starts as an identity no-op
 146          # (residual passthrough), not a random perturbation from step 0 --
 147          # same graft-without-disturbing convention already used in this
 148          # project (MarGan's Stage A/B, flow_block.py's zero-initialized
 149          # `post` layer). weight_norm splits weight into direction
 150          # (weight_v) and magnitude (weight_g) -- zeroing weight_g alone
 151          # makes the effective weight exactly zero regardless of weight_v.
 152          self.pw_project.weight_g.data.zero_()
 153          self.pw_project.bias.data.zero_()
 154  
 155      def forward(self, x: torch.Tensor, x_mask=None) -> torch.Tensor:
 156          xt = self.pw_expand(x)
 157          xt = self.act1(xt)
 158          if x_mask is not None:
 159              xt = xt * x_mask
 160          xt = self.dw(xt)
 161          xt = self.act2(xt)
 162          if x_mask is not None:
 163              xt = xt * x_mask
 164          xt = self.pw_project(xt)
 165          x = xt + x
 166          if x_mask is not None:
 167              x = x * x_mask
 168          return x
 169  
 170      def remove_weight_norm(self):
 171          for layer in (self.pw_expand, self.dw, self.pw_project):
 172              remove_weight_norm(layer)
```

## `banhmi_train/vits/modules/generator.py`
SHA-256 (bytes) `d92fb3703b21827d0a320f70e30b23af594003fe7092acca5f1315cb7b4ac475`; LF-text `f541d7446403909fa7ed7fcee4f43c307eae28db07a0716da9f43b3e9ba77472`

### L18–L22 — INVERTED_RESBLOCKS
```python
  18  # The inverted-residual resblocks were designed and trained as one bundle
  19  # with SnakeBeta activations and the MRD discriminator (see VitsModel); the
  20  # HiFi-GAN resblocks use LeakyReLU and no MRD. Every released checkpoint
  21  # follows this pairing, so it is fixed here rather than exposed as flags.
  22  INVERTED_RESBLOCKS = ("mb", "mrf")
```

### L26–L56 — Generator signature, defaults, activation selection
```python
  26      def __init__(
  27          self,
  28          initial_channel: int,
  29          resblock: str,
  30          resblock_kernel_sizes: typing.Tuple[int, ...],
  31          resblock_dilation_sizes: typing.Tuple[typing.Tuple[int, ...], ...],
  32          upsample_rates: typing.Tuple[int, ...],
  33          upsample_initial_channel: int,
  34          upsample_kernel_sizes: typing.Tuple[int, ...],
  35          gin_channels: int = 0,
  36          mb_expansion: typing.Union[int, typing.Tuple[int, ...]] = 6,
  37          mb_kernel_size: int = 3,
  38          mb_blocks_per_stage: int = 2,
  39          mb_mrf_kernel_sizes: typing.Tuple[int, ...] = (3, 5, 7),
  40      ):
  41          super().__init__()
  42          # "mb" -- new novelty direction (MobileNetV2-style inverted-residual
  43          # blocks, see ResBlockInverted's docstring), validated by overfit-test
  44          # sweep in test_function/compare_generators.py before wiring here:
  45          # expansion=6/kernel=3/blocks_per_stage=2 (true MobileNetV2 defaults)
  46          # beat both resblock "1" and "2" at a matched parameter budget, and
  47          # zero-initializing ResBlockInverted's last pointwise conv (so each
  48          # block starts as an identity no-op) was what actually fixed training
  49          # instability -- not a smaller learning rate, which only masked it.
  50          # This path is fully separate from "1"/"2" below (own attribute,
  51          # own forward()/remove_weight_norm() branch) so existing "1"/"2"
  52          # checkpoints' state_dict keys (`resblocks.*`) are untouched.
  53          self.resblock_mode = resblock
  54          self.num_kernels = len(resblock_kernel_sizes)
  55          self.conv_pre = Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
  56          activation_cls = SnakeBeta if resblock in INVERTED_RESBLOCKS else LeakyReLUActivation
```

### L58–L73 — upsampling stack
```python
  58          self.ups = nn.ModuleList()
  59          self.pre_up_snakes = nn.ModuleList()
  60          for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
  61              self.pre_up_snakes.append(activation_cls(upsample_initial_channel // (2**i)))
  62              self.ups.append(
  63                  weight_norm(
  64                      ConvTranspose1d(
  65                          upsample_initial_channel // (2**i),
  66                          upsample_initial_channel // (2 ** (i + 1)),
  67                          k,
  68                          u,
  69                          padding=(k - u) // 2,
  70                      )
  71                  )
  72              )
  73  
```

### L74–L141 — block construction mb / mrf / HiFi-GAN
```python
  74          if resblock == "mb":
  75              # mb_expansion can be a single int (same expansion at every
  76              # stage, the original config) or a per-stage tuple -- added so
  77              # the last stage (T=8192, the raw-sample-rate stage) can use a
  78              # smaller expansion than the earlier stages (T=256/2048): a
  79              # profiling pass (see docs -- RTF was ~3.7x baseline at uniform
  80              # expansion=6) found the expand/project pointwise convs' cost
  81              # scales with expansion AND with T, so the same expansion is far
  82              # more expensive at the last stage than the first. Earlier
  83              # stages' T is small enough that keeping expansion=6 there stays
  84              # cheap even though it's the same ratio.
  85              if isinstance(mb_expansion, int):
  86                  mb_expansion = (mb_expansion,) * len(self.ups)
  87              assert len(mb_expansion) == len(self.ups), (
  88                  f"mb_expansion must be an int or a tuple with one entry per upsample stage "
  89                  f"({len(self.ups)}), got {mb_expansion}"
  90              )
  91              self.resblocks = None
  92              self.mb_blocks = nn.ModuleList()
  93              for i in range(len(self.ups)):
  94                  ch = upsample_initial_channel // (2 ** (i + 1))
  95                  self.mb_blocks.append(
  96                      nn.ModuleList(
  97                          ResBlockInverted(ch, kernel_size=mb_kernel_size, activation_cls=activation_cls, expansion=mb_expansion[i])
  98                          for _ in range(mb_blocks_per_stage)
  99                      )
 100                  )
 101          elif resblock == "mrf":
 102              # HiFi-GAN's real MRF mechanism (N branches run in PARALLEL on
 103              # the same input, summed then divided by N -- exactly what the
 104              # "else" branch below does for resblock "1"/"2") but each
 105              # branch is a ResBlockInverted instead of ResBlock1/2, one
 106              # branch per entry in mb_mrf_kernel_sizes. Validated by
 107              # overfit-test sweep (test_function/compare_generators.py's
 108              # `_HiFiGANInvertedMRF`) against "mb" sequential-stacking above,
 109              # across 4 per-stage expansion schedules (docs/
 110              # mbconv_resblock_report.md SS6): at expansion=(1,1,1) this is
 111              # the only MRF schedule where sequential doesn't clearly win on
 112              # both loss_mel and speed -- MRF(1,1,1) trades a small amount
 113              # of speed (still faster than plain resblock "2" in isolated
 114              # generator benchmarks, though those were noisy -- see report)
 115              # against sequential(1,1,1) for a chance at the multi-receptive-
 116              # field mechanism HiFi-GAN's own design actually uses.
 117              if isinstance(mb_expansion, int):
 118                  mb_expansion = (mb_expansion,) * len(self.ups)
 119              assert len(mb_expansion) == len(self.ups), (
 120                  f"mb_expansion must be an int or a tuple with one entry per upsample stage "
 121                  f"({len(self.ups)}), got {mb_expansion}"
 122              )
 123              self.resblocks = None
 124              self.mb_blocks = nn.ModuleList()
 125              for i in range(len(self.ups)):
 126                  ch = upsample_initial_channel // (2 ** (i + 1))
 127                  self.mb_blocks.append(
 128                      nn.ModuleList(
 129                          ResBlockInverted(ch, kernel_size=ks, activation_cls=activation_cls, expansion=mb_expansion[i])
 130                          for ks in mb_mrf_kernel_sizes
 131                      )
 132                  )
 133          else:
 134              resblock_cls = ResBlock1 if resblock == "1" else ResBlock2
 135              self.mb_blocks = None
 136              self.resblocks = nn.ModuleList()
 137              for i in range(len(self.ups)):
 138                  ch = upsample_initial_channel // (2 ** (i + 1))
 139                  for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
 140                      self.resblocks.append(resblock_cls(ch, k, d, activation_cls=activation_cls))
 141  
```

### L142–L169 — final activation, conv_post, forward
```python
 142          self.final_snake = activation_cls(ch)
 143          self.conv_post = Conv1d(ch, 1, 7, 1, padding=3, bias=False)
 144          self.ups.apply(init_weights)
 145  
 146          if gin_channels != 0:
 147              self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)
 148  
 149      def forward(self, x: torch.Tensor, g=None) -> torch.Tensor:
 150          x = self.conv_pre(x)
 151          if g is not None:
 152              x = x + self.cond(g)
 153  
 154          for i, up in enumerate(self.ups):
 155              x = up(self.pre_up_snakes[i](x))
 156              if self.resblock_mode == "mb":
 157                  for block in self.mb_blocks[i]:
 158                      x = block(x)
 159              elif self.resblock_mode == "mrf":
 160                  branches = self.mb_blocks[i]
 161                  x = sum(branch(x) for branch in branches) / len(branches)
 162              else:
 163                  xs = sum(
 164                      self.resblocks[i * self.num_kernels + j](x) for j in range(self.num_kernels)
 165                  )
 166                  x = xs / self.num_kernels
 167  
 168          x = self.conv_post(self.final_snake(x))
 169          return torch.tanh(x)
```

## `banhmi_train/vits/utils/normalization.py`
SHA-256 (bytes) `bfd7a6452714229f0d8d1d4469cd9856f62aa2f6f5f535fc3446fadd3f303420`; LF-text `18ba79b39a4c12c1c1cdb0b3c44192cb1c97cb3941d4ab0f16638aa6c482c20a`

### L25–L38 — LeakyReLUActivation
```python
  25  class LeakyReLUActivation(nn.Module):
  26      """Vanilla HiFi-GAN/VITS activation (no Snake at all), matching the
  27      signature of SnakeBeta so it can be used as a drop-in `activation_cls`
  28      -- used by the Generator with the HiFi-GAN resblocks ("1"/"2").
  29      """
  30  
  31      _SLOPE = 0.1
  32  
  33      def __init__(self, channels: int):
  34          super().__init__()
  35  
  36      def forward(self, x: torch.Tensor) -> torch.Tensor:
  37          return F.leaky_relu(x, self._SLOPE)
  38  
```

### L40–L82 — SnakeBeta
```python
  40  class SnakeBeta(nn.Module):
  41      """Snake-Beta activation (later BigVGAN revision): x + (1/beta) *
  42      sin(alpha * x)^2, with alpha (frequency) and beta (amplitude) as two
  43      *separate* learnable parameters instead of Snake1d's single alpha
  44      reused for both roles.
  45  
  46      Not present in EdgeTTS (which uses plain Snake1d) -- this is a
  47      BanhmiTTS-only addition, used by the Generator with the
  48      inverted-residual resblocks ("mb"/"mrf").
  49      """
  50  
  51      # Bounds alpha/beta to [_min, _max] instead of BigVGAN's usual
  52      # log-space (exp()) reparameterization -- see the TEMPORARY EXPERIMENT
  53      # note below. A hard abs()+clamp() floor has a failure mode log-space
  54      # doesn't: right at the floor, d(1/beta)/dbeta = -1/beta^2, so a floor
  55      # as small as the original 1e-9 turns a single optimizer step that
  56      # pushes beta toward 0 into a ~1e18-magnitude gradient -- enough to
  57      # overflow to Inf under fp16/bf16 autocast well before any global
  58      # grad-norm clip sees it, and Inf/NaN then propagates through every
  59      # downstream layer for the rest of training. 1e-2 keeps 1/beta (and
  60      # its gradient) bounded to a still-generous but finite dynamic range;
  61      # the upper clamp guards the symmetric case where alpha grows
  62      # unbounded and sin(alpha*x)'s gradient (x*cos(alpha*x)) blows up.
  63      _min = 1e-2
  64      _max = 1e2
  65  
  66      def __init__(self, channels: int):
  67          super().__init__()
  68          # TEMPORARY EXPERIMENT (2026-08-26): swapped to EdgeTTS's linear-
  69          # space abs()+clamp() reparameterization (piper_train/vits/modules.py)
  70          # instead of this file's previous log-space exp() one, to test
  71          # whether the reparameterization difference explains a measured
  72          # UTMOS gap. Revert to log_alpha/log_beta + exp() after the test.
  73          # The clamp bounds above were tightened from the original 1e-9
  74          # floor (NaN-prone, see docstring) without reverting the
  75          # experiment itself.
  76          self.alpha = nn.Parameter(torch.ones(1, channels, 1))
  77          self.beta = nn.Parameter(torch.ones(1, channels, 1))
  78  
  79      def forward(self, x: torch.Tensor) -> torch.Tensor:
  80          alpha = self.alpha.abs().clamp(min=self._min, max=self._max)
  81          beta = self.beta.abs().clamp(min=self._min, max=self._max)
  82          return x + (1.0 / beta) * torch.sin(alpha * x) ** 2
```

## `banhmi_train/vits/utils/commons.py`
SHA-256 (bytes) `bda1cc33fa003b3004561ad991a9711505e4011c075adf17e9692d47ed328c98`; LF-text `bd69de014071a947fd8aae0abff7a199e996a3514133d5ba1db348cc2cb0e23f`

### L18–L24 — init_weights, get_padding
```python
  18  def init_weights(module: torch.nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
  19      if module.__class__.__name__.find("Conv") != -1:
  20          module.weight.data.normal_(mean, std)
  21  
  22  
  23  def get_padding(kernel_size: int, dilation: int = 1) -> int:
  24      return (kernel_size * dilation - dilation) // 2
```

## `banhmi_train/vits/training.py`
SHA-256 (bytes) `c61baedeb0f39748d5beee50d2a0df558189c044a69bc233a9c512589962c13c`; LF-text `72130d1cf1d86476084c18a608b1334eab3969caaf3ab67cf9c204c9fd1d7380`

### L198–L214 — discriminator construction incl. MRD
```python
 198          )
 199          if self.hparams.use_vocos:
 200              self.model_d = VocosMultiPeriodDiscriminator()
 201              self.model_d_mrd = VocosMultiResolutionDiscriminator()
 202          else:
 203              self.model_d = MultiPeriodDiscriminator(use_spectral_norm=self.hparams.use_spectral_norm)
 204              self.model_d_mrd = (
 205                  MultiResolutionDiscriminator(use_spectral_norm=self.hparams.use_spectral_norm)
 206                  if self.hparams.resblock in INVERTED_RESBLOCKS
 207                  else None
 208              )
 209          self.model_d_dur = DurationDiscriminator(
 210              in_channels=self.hparams.hidden_channels,
 211              filter_channels=self.hparams.hidden_channels,
 212              kernel_size=3,
 213              p_dropout=self.hparams.p_dropout,
 214              gin_channels=_GIN_CHANNELS,
```

## `banhmi_train/vits/modules/discriminators.py`
SHA-256 (bytes) `1345013d6d27f8ecdbed62eb3a6f2acdec00e83784976752c73e062abb49e5d9`; LF-text `09842a69a6068b9444195f8e00f3b95505b815f4f9293ff720c3cc3694230f5d`

### L1–L12 — module docstring (UnivNet-style MRD, EdgeTTS addition)
```python
   1  """Adversarial discriminators. Two families, both scoring real vs.
   2  generated waveforms and both used together during training (their losses
   3  are summed in the training loop):
   4  
   5  - MultiPeriodDiscriminator (original HiFi-GAN/VITS): reshapes the waveform
   6    into 2D at several fixed periods, so each sub-discriminator specializes
   7    in one periodicity.
   8  - MultiResolutionDiscriminator (UnivNet-style, EdgeTTS addition beyond
   9    vanilla Piper): scores the STFT magnitude at several time-frequency
  10    resolutions instead of the raw waveform.
  11  
  12  Training-only: none of this is part of the exported/ONNX inference model.
```

### L97–L108 — MPD incl. DiscriminatorS
```python
  97  class MultiPeriodDiscriminator(nn.Module):
  98      _PERIODS = (2, 3, 5, 7, 11)
  99  
 100      def __init__(self, use_spectral_norm: bool = False):
 101          super().__init__()
 102          self.discriminators = nn.ModuleList(
 103              [DiscriminatorS(use_spectral_norm)]
 104              + [DiscriminatorP(p, use_spectral_norm=use_spectral_norm) for p in self._PERIODS]
 105          )
 106  
 107      def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
 108          return _run_discriminators(self.discriminators, y, y_hat)
```

### L111–L169 — DiscriminatorR + MultiResolutionDiscriminator
```python
 111  class DiscriminatorR(nn.Module):
 112      """Single-resolution STFT-magnitude discriminator (UnivNet)."""
 113  
 114      def __init__(self, resolution: typing.Tuple[int, int, int], use_spectral_norm: bool = False):
 115          super().__init__()
 116          self.resolution = resolution
 117          _, _, win_length = resolution
 118          self.register_buffer("hann_window", torch.hann_window(win_length))
 119          norm_f = spectral_norm if use_spectral_norm else weight_norm
 120          self.convs = nn.ModuleList(
 121              [
 122                  norm_f(Conv2d(1, 32, (3, 9), padding=(1, 4))),
 123                  norm_f(Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
 124                  norm_f(Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
 125                  norm_f(Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
 126                  norm_f(Conv2d(32, 32, (3, 3), padding=(1, 1))),
 127              ]
 128          )
 129          self.conv_post = norm_f(Conv2d(32, 1, (3, 3), padding=(1, 1)))
 130  
 131      def _spectrogram(self, x: torch.Tensor) -> torch.Tensor:
 132          n_fft, hop_length, win_length = self.resolution
 133          x = x.squeeze(1)
 134          pad = (n_fft - hop_length) // 2
 135          x = F.pad(x, (pad, pad), mode="reflect")
 136          # cuFFT doesn't support half/bf16 input, so this must stay fp32 even
 137          # when the rest of the discriminator runs under autocast.
 138          with torch.autocast(device_type=x.device.type, enabled=False):
 139              spec = torch.stft(
 140                  x.float(), n_fft=n_fft, hop_length=hop_length, win_length=win_length,
 141                  window=self.hann_window, center=False, return_complex=True,
 142              )
 143          return torch.abs(spec).unsqueeze(1)  # [B, 1, Freq, Frames]
 144  
 145      def forward(self, x: torch.Tensor):
 146          fmap = []
 147          mag = self._spectrogram(x)
 148          for layer in self.convs:
 149              mag = F.leaky_relu(layer(mag), _LRELU_SLOPE)
 150              fmap.append(mag)
 151          mag = self.conv_post(mag)
 152          fmap.append(mag)
 153          return torch.flatten(mag, 1, -1), fmap
 154  
 155  
 156  class MultiResolutionDiscriminator(nn.Module):
 157      _DEFAULT_RESOLUTIONS = ((512, 50, 240), (1024, 120, 600), (2048, 240, 1200))
 158  
 159      def __init__(
 160          self,
 161          resolutions: typing.Optional[typing.List[typing.Tuple[int, int, int]]] = None,
 162          use_spectral_norm: bool = False,
 163      ):
 164          super().__init__()
 165          resolutions = resolutions or self._DEFAULT_RESOLUTIONS
 166          self.discriminators = nn.ModuleList(
 167              [DiscriminatorR(r, use_spectral_norm) for r in resolutions]
 168          )
 169  
```

## `banhmi_train/BigVGan/activations.py`
SHA-256 (bytes) `bd3212101bb4b1c01dd64fbf656ec615177a8d3e4469e3ed5b9aa9cfe9b410ce`; LF-text `bd3212101bb4b1c01dd64fbf656ec615177a8d3e4469e3ed5b9aa9cfe9b410ce`

### L1–L15 — provenance note (official BigVGAN port; anti-aliasing remark)
```python
   1  # Ported from the official NVIDIA/BigVGAN repo's activations.py, which is
   2  # itself adapted from https://github.com/EdwardDixon/snake (MIT license).
   3  # Snake: https://arxiv.org/abs/2006.08195 (Liu, Hartwig, Ueda -- "Neural
   4  # Networks Fail to Learn Periodic Functions and How to Fix It").
   5  """Periodic activation functions: Snake (single learnable alpha) and
   6  SnakeBeta (separate alpha/beta). Used *only* wrapped in
   7  `alias_free_torch.act.Activation1d` inside this package's AMPBlocks -- calling
   8  these directly (as `vits.utils.normalization.SnakeBeta` does) omits BigVGAN's
   9  anti-aliasing and is a different, weaker variant (see that file's docstring).
  10  """
  11  import torch
  12  from torch import nn, pow, sin
  13  from torch.nn import Parameter
  14  
  15  
```

### L45–L78 — SnakeBeta (port)
```python
  45  class SnakeBeta(nn.Module):
  46      """SnakeBeta := x + (1/beta) * sin^2(alpha * x). Separates the
  47      frequency role (alpha) from the inverse-magnitude role (beta) into two
  48      independent learnable parameters per channel -- this is the variant
  49      BigVGAN's own released configs (e.g. bigvgan_base_24khz) actually use,
  50      and the one `vits.utils.normalization.SnakeBeta` mirrors (minus AMP)."""
  51  
  52      def __init__(
  53          self,
  54          in_features: int,
  55          alpha: float = 1.0,
  56          alpha_trainable: bool = True,
  57          alpha_logscale: bool = True,
  58      ):
  59          super().__init__()
  60          self.in_features = in_features
  61          self.alpha_logscale = alpha_logscale
  62          if self.alpha_logscale:
  63              self.alpha = Parameter(torch.zeros(in_features) * alpha)
  64              self.beta = Parameter(torch.zeros(in_features) * alpha)
  65          else:
  66              self.alpha = Parameter(torch.ones(in_features) * alpha)
  67              self.beta = Parameter(torch.ones(in_features) * alpha)
  68          self.alpha.requires_grad = alpha_trainable
  69          self.beta.requires_grad = alpha_trainable
  70          self.no_div_by_zero = 1e-9
  71  
  72      def forward(self, x: torch.Tensor) -> torch.Tensor:
  73          alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
  74          beta = self.beta.unsqueeze(0).unsqueeze(-1)
  75          if self.alpha_logscale:
  76              alpha = torch.exp(alpha)
  77              beta = torch.exp(beta)
  78          return x + (1.0 / (beta + self.no_div_by_zero)) * pow(sin(x * alpha), 2)
```

## `configs/banhmi_mb_sequential_111.yaml`
SHA-256 (bytes) `6840425fc043bc619a2f92dc37eeafd6f9a23bfbae10a53a8446b749f0fcaa62`; LF-text `6840425fc043bc619a2f92dc37eeafd6f9a23bfbae10a53a8446b749f0fcaa62`

### L1–L65 — SEQ config (current file)
```yaml
   1  # Sequential (resblock="mb") variant of ResBlockInverted, expansion=(1,1,1)
   2  # -- the schedule that won the overfit-test sweep for the SEQUENTIAL
   3  # (2 blocks stacked, not 3 parallel branches) stacking style, revisited
   4  # after finding MRF(1,1,1)'s parallel-branch RTF disadvantage on real
   5  # hardware (ONNX Runtime/VNNI, long audio) -- see docs/TODO.md item 1 and
   6  # docs/final_4way_comparison_report.md SS3.3. Quick forward-pass-only
   7  # benchmark (untrained) showed sequential staying faster than baseline at
   8  # every tested sequence length (T=32..700), unlike MRF-parallel which
   9  # crosses over to slower at long T -- this config trains it to full 1500
  10  # epochs to confirm with a real, converged checkpoint.
  11  #
  12  # Uses canonical_split.json (training_output/ljspeech/medium/) so this run
  13  # gets the EXACT SAME train/val/test partition as baseline_v2_noclip --
  14  # fixes the train/test-leakage-via-random_split bug at the root (see
  15  # docs/mrf_full_investigation_report.md SS8.2) instead of reconstructing a
  16  # separate correct-for-this-model-only test set after the fact.
  17  #
  18  # Usage:
  19  #   python -m banhmi_train.train --dataset-dir <dir> --config configs/banhmi_mb_sequential_111.yaml --batch-size <N> --max-epochs <N> ...
  20  
  21  # TextEncoder / PosteriorEncoder / Flow / DurationPredictor width -- same as
  22  # configs/default.yaml, unchanged by this novelty (generator-only change).
  23  hidden_channels: 192
  24  inter_channels: 192
  25  filter_channels: 768
  26  n_heads: 2
  27  n_layers: 6
  28  kernel_size: 3
  29  p_dropout: 0.1
  30  
  31  # Generator: resblock "mb" selects sequential-stacking ResBlockInverted
  32  # (see Generator's own comment / mbconv_resblock_report.md for the block
  33  # itself). mb_kernel_size/mb_blocks_per_stage left at Generator's own
  34  # validated defaults (kernel=3, blocks_per_stage=2) -- not repeated here as
  35  # separate knobs. resblock_kernel_sizes/resblock_dilation_sizes below are
  36  # unused in "mb" mode (Generator still requires them positionally) -- left
  37  # at the medium-tier values for when switching back to resblock "2".
  38  resblock: "mb"
  39  mb_expansion: [1, 1, 1]
  40  resblock_kernel_sizes: [3, 5, 7]
  41  resblock_dilation_sizes: [[1, 2], [2, 6], [3, 12]]
  42  upsample_rates: [8, 8, 4]
  43  upsample_initial_channel: 256
  44  upsample_kernel_sizes: [16, 16, 8]
  45  
  46  # SnakeBeta activations (throughout the Generator) and the MRD discriminator
  47  # come with the inverted-residual resblock automatically -- see
  48  # INVERTED_RESBLOCKS in banhmi_train/vits/modules/generator.py.
  49  
  50  # Flow (ResidualCouplingBlock) -- always VITS2-style transformer-in-flow,
  51  # no plain-WN-flow toggle exists anymore.
  52  flow_kernel_size: 5
  53  flow_dilation_rate: 1
  54  flow_n_flows: 4
  55  
  56  # VITS2's noise-scaled MAS -- always active (no toggle), anneals from
  57  # initial to 0 over training via these two knobs.
  58  mas_noise_scale_initial: 0.01
  59  mas_noise_scale_decay: 0.000002
  60  
  61  # PosteriorEncoder (training-only, discarded before ONNX export) -- matches
  62  # EdgeTTS/vanilla Piper's own hardcoded WaveNet depth of 16.
  63  posterior_encoder_kernel_size: 5
  64  posterior_encoder_dilation_rate: 1
  65  posterior_encoder_layers: 16
```

## `configs/banhmi_mrf.yaml`
SHA-256 (bytes) `85d468c4e22313d8cab0a9648fb61df70e513a81cc23650c0a8aef2db194c2ed`; LF-text `85d468c4e22313d8cab0a9648fb61df70e513a81cc23650c0a8aef2db194c2ed`

### L1–L69 — MRF config (current file)
```yaml
   1  # MRF variant of the mbconv novelty direction (configs/banhmi_mbconv.yaml):
   2  # HiFi-GAN's *real* MRF mechanism (N branches run in PARALLEL on the same
   3  # input, summed then divided by N -- what resblock "1"/"2" already do) but
   4  # each branch is a ResBlockInverted (MobileNetV2-style inverted-residual,
   5  # see banhmi_train/vits/utils/resblocks.py) instead of ResBlock1/2's dilated
   6  # convs. resblock="mrf" in banhmi_train/vits/modules/generator.py.
   7  #
   8  # Picked over plain sequential stacking (resblock="mb",
   9  # configs/banhmi_mbconv.yaml) and over the other 3 MRF expansion schedules
  10  # tried, per the full sweep in docs/mbconv_resblock_report.md SS6-SS9:
  11  # expansion=(1,1,1) is the only MRF schedule that stays faster than plain
  12  # HiFi-GAN resblock "2" in isolated generator benchmarks (paired-ratio
  13  # methodology, ~0.43x baseline's time) -- (2,2,1)/(4,4,1)/(6,6,1) all lose
  14  # that speed edge once 3 parallel branches replace 1-2 sequential blocks.
  15  # Quality-wise MRF(1,1,1) (loss_mel=9.0788, 800-step overfit) is close to
  16  # but not better than sequential resblock="mb" at the same expansion
  17  # (8.9742) -- the case for MRF over sequential here is mainly HiFi-GAN
  18  # design-fidelity (real multi-receptive-field mechanism) plus the speed
  19  # margin, not a clean quality win. See the report for the full comparison
  20  # and the noise caveats on the speed numbers.
  21  #
  22  # Usage:
  23  #   python -m banhmi_train.train --dataset-dir <dir> --config configs/banhmi_mrf.yaml --batch-size <N> --max-epochs <N> ...
  24  
  25  # TextEncoder / PosteriorEncoder / Flow / DurationPredictor width -- same as
  26  # configs/default.yaml, unchanged by this novelty (generator-only change).
  27  hidden_channels: 192
  28  inter_channels: 192
  29  filter_channels: 768
  30  n_heads: 2
  31  n_layers: 6
  32  kernel_size: 3
  33  p_dropout: 0.1
  34  
  35  # Generator: resblock "mrf" selects the parallel-branch ResBlockInverted
  36  # path (see Generator's own comment for the mechanism). mb_mrf_kernel_sizes
  37  # defaults to (3,5,7) inside Generator -- matches resblock_kernel_sizes
  38  # below, not repeated here as a separate knob. resblock_kernel_sizes/
  39  # resblock_dilation_sizes below are unused in "mrf" mode (Generator still
  40  # requires them positionally) -- left at the medium-tier values for when
  41  # switching back to resblock "2".
  42  resblock: "mrf"
  43  mb_expansion: [1, 1, 1]
  44  resblock_kernel_sizes: [3, 5, 7]
  45  resblock_dilation_sizes: [[1, 2], [2, 6], [3, 12]]
  46  upsample_rates: [8, 8, 4]
  47  upsample_initial_channel: 256
  48  upsample_kernel_sizes: [16, 16, 8]
  49  
  50  # SnakeBeta activations (throughout the Generator) and the MRD discriminator
  51  # come with the inverted-residual resblock automatically -- see
  52  # INVERTED_RESBLOCKS in banhmi_train/vits/modules/generator.py.
  53  
  54  # Flow (ResidualCouplingBlock) -- always VITS2-style transformer-in-flow,
  55  # no plain-WN-flow toggle exists anymore.
  56  flow_kernel_size: 5
  57  flow_dilation_rate: 1
  58  flow_n_flows: 4
  59  
  60  # VITS2's noise-scaled MAS -- always active (no toggle), anneals from
  61  # initial to 0 over training via these two knobs.
  62  mas_noise_scale_initial: 0.01
  63  mas_noise_scale_decay: 0.000002
  64  
  65  # PosteriorEncoder (training-only, discarded before ONNX export) -- matches
  66  # EdgeTTS/vanilla Piper's own hardcoded WaveNet depth of 16.
  67  posterior_encoder_kernel_size: 5
  68  posterior_encoder_dilation_rate: 1
  69  posterior_encoder_layers: 16
```

## `../piper/src/python/piper_train/vits/models.py`
SHA-256 (bytes) `55f024fecff9068ec1f9136ac428e29dd56c29f30d01e9d1eb2aaf8e54aeb71f`; LF-text `f4fce2a6b46d91d050e80a3015ed6f1b84130a4d36072f8b0d2f56f04b591af1`

### L299–L376 — Piper Generator (reference HiFi-GAN decoder)
```python
 299  class Generator(torch.nn.Module):
 300      def __init__(
 301          self,
 302          initial_channel: int,
 303          resblock: typing.Optional[str],
 304          resblock_kernel_sizes: typing.Tuple[int, ...],
 305          resblock_dilation_sizes: typing.Tuple[typing.Tuple[int, ...], ...],
 306          upsample_rates: typing.Tuple[int, ...],
 307          upsample_initial_channel: int,
 308          upsample_kernel_sizes: typing.Tuple[int, ...],
 309          gin_channels: int = 0,
 310      ):
 311          super(Generator, self).__init__()
 312          self.LRELU_SLOPE = 0.1
 313          self.num_kernels = len(resblock_kernel_sizes)
 314          self.num_upsamples = len(upsample_rates)
 315          self.conv_pre = Conv1d(
 316              initial_channel, upsample_initial_channel, 7, 1, padding=3
 317          )
 318          resblock_module = modules.ResBlock1 if resblock == "1" else modules.ResBlock2
 319  
 320          self.ups = nn.ModuleList()
 321          for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
 322              self.ups.append(
 323                  weight_norm(
 324                      ConvTranspose1d(
 325                          upsample_initial_channel // (2**i),
 326                          upsample_initial_channel // (2 ** (i + 1)),
 327                          k,
 328                          u,
 329                          padding=(k - u) // 2,
 330                      )
 331                  )
 332              )
 333  
 334          self.resblocks = nn.ModuleList()
 335          for i in range(len(self.ups)):
 336              ch = upsample_initial_channel // (2 ** (i + 1))
 337              for j, (k, d) in enumerate(
 338                  zip(resblock_kernel_sizes, resblock_dilation_sizes)
 339              ):
 340                  self.resblocks.append(resblock_module(ch, k, d))
 341  
 342          self.conv_post = Conv1d(ch, 1, 7, 1, padding=3, bias=False)
 343          self.ups.apply(init_weights)
 344  
 345          if gin_channels != 0:
 346              self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)
 347  
 348      def forward(self, x, g=None):
 349          x = self.conv_pre(x)
 350          if g is not None:
 351              x = x + self.cond(g)
 352  
 353          for i, up in enumerate(self.ups):
 354              x = F.leaky_relu(x, self.LRELU_SLOPE)
 355              x = up(x)
 356              xs = torch.zeros(1)
 357              for j, resblock in enumerate(self.resblocks):
 358                  index = j - (i * self.num_kernels)
 359                  if index == 0:
 360                      xs = resblock(x)
 361                  elif (index > 0) and (index < self.num_kernels):
 362                      xs += resblock(x)
 363              x = xs / self.num_kernels
 364          x = F.leaky_relu(x)
 365          x = self.conv_post(x)
 366          x = torch.tanh(x)
 367  
 368          return x
 369  
 370      def remove_weight_norm(self):
 371          print("Removing weight norm...")
 372          for l in self.ups:
 373              remove_weight_norm(l)
 374          for l in self.resblocks:
 375              l.remove_weight_norm()
 376  
```

## `../piper/src/python/piper_train/vits/modules.py`
SHA-256 (bytes) `c3a32fdf18c62b7048f3947b7d04416f791d1e406088c43f776ae1ea7396fda4`; LF-text `0cc35ebf9836de0912ab510fd0647e8c3237d03be8cb7df9938ab8cd828ed58d`

### L323–L375 — Piper ResBlock2
```python
 323  class ResBlock2(torch.nn.Module):
 324      def __init__(
 325          self, channels: int, kernel_size: int = 3, dilation: typing.Tuple[int] = (1, 3)
 326      ):
 327          super(ResBlock2, self).__init__()
 328          self.LRELU_SLOPE = 0.1
 329          self.convs = nn.ModuleList(
 330              [
 331                  weight_norm(
 332                      Conv1d(
 333                          channels,
 334                          channels,
 335                          kernel_size,
 336                          1,
 337                          dilation=dilation[0],
 338                          padding=get_padding(kernel_size, dilation[0]),
 339                      )
 340                  ),
 341                  weight_norm(
 342                      Conv1d(
 343                          channels,
 344                          channels,
 345                          kernel_size,
 346                          1,
 347                          dilation=dilation[1],
 348                          padding=get_padding(kernel_size, dilation[1]),
 349                      )
 350                  ),
 351              ]
 352          )
 353          self.convs.apply(init_weights)
 354  
 355      def forward(self, x, x_mask=None):
 356          for c in self.convs:
 357              xt = F.leaky_relu(x, self.LRELU_SLOPE)
 358              if x_mask is not None:
 359                  xt = xt * x_mask
 360              xt = c(xt)
 361              x = xt + x
 362          if x_mask is not None:
 363              x = x * x_mask
 364          return x
 365  
 366      def remove_weight_norm(self):
 367          for l in self.convs:
 368              remove_weight_norm(l)
 369  
 370  
 371  class Log(nn.Module):
 372      def forward(
 373          self, x: torch.Tensor, x_mask: torch.Tensor, reverse: bool = False, **kwargs
 374      ):
 375          if not reverse:
```

