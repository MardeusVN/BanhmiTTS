"""Draw the checked BanhmiTTS baseline, not the original Piper or VITS2.

Evidence: baseline epoch 1489, hash 921b0f6d...ad7b2; current local source.
No model execution. Produces vector figures and a self-contained PDF dossier.
Run: python BanhmiTTS/docs/figures/draw_baseline_architecture.py
"""
from pathlib import Path
import hashlib
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
ROOT = REPO.parent
INK = '#24374a'
LINE = '#52697d'
TEXT = '#eaf2fc'
AUDIO = '#e9f5ee'
LATENT = '#eeeafa'
TRAIN = '#fff0dd'
LOSS = '#fbe9e9'
WHITE = '#ffffff'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'svg.fonttype': 'none', 'savefig.facecolor': 'white'})


class Drawing:
    def __init__(self, height, title, subtitle):
        self.fig = plt.figure(figsize=(16, height), facecolor='white')
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, 16), ylim=(0, height))
        self.ax.set_axis_off()
        self.texts = []
        self.text(.4, height-.35, title, 17, weight='bold', ha='left')
        self.text(.4, height-.73, subtitle, 10, ha='left')

    def text(self, x, y, s, size=10, weight='normal', ha='center', **kw):
        return self.ax.text(x, y, s, ha=ha, va='center', fontsize=size,
                            fontweight=weight, color=INK, zorder=4, **kw)

    def panel(self, x, y, w, h, title):
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle='round,pad=0,rounding_size=.09',
            facecolor=WHITE, edgecolor='#c5ced7', linewidth=1, zorder=0))
        self.text(x+.18,y+h-.24,title,11.5,weight='bold',ha='left')

    def box(self,x,y,w,h,title,detail='',color=WHITE,size=10):
        self.ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle='round,pad=0,rounding_size=.065',
            facecolor=color,edgecolor=LINE,linewidth=1.05,zorder=2))
        if detail:
            a=self.text(x+w/2,y+h*.73,title,size,weight='bold')
            b=self.text(x+w/2,y+h*.32,detail,size-1,linespacing=1.25)
            self.texts.extend([(a,(x,y,w,h)),(b,(x,y,w,h))])
        else:
            a=self.text(x+w/2,y+h/2,title,size,weight='bold')
            self.texts.append((a,(x,y,w,h)))

    def arrow(self,pts,dashed=False,color=LINE):
        style='--' if dashed else '-'
        if len(pts)>2:
            self.ax.plot(*zip(*pts[:-1]),color=color,lw=1.1,ls=style,zorder=1)
        self.ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',
            mutation_scale=12,lw=1.1,linestyle=style,color=color,
            shrinkA=0,shrinkB=1,zorder=1))

    def line(self,pts):
        self.ax.plot(*zip(*pts),color=LINE,lw=1.1,zorder=1)

    def save(self,stem,pdf):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        # Layout validation: every label must fit its containing node.
        for artist,(x,y,w,h) in self.texts:
            bb=artist.get_window_extent(renderer)
            (left,bottom),(right,top)=self.ax.transData.transform([(x,y),(x+w,y+h)])
            if bb.x0<left+2 or bb.x1>right-2 or bb.y0<bottom+2 or bb.y1>top-2:
                raise ValueError(f'Label outside node: {artist.get_text()}')
        for ext in ('svg','pdf','png'):
            self.fig.savefig(OUT/f'{stem}.{ext}',dpi=300)
        self.fig.savefig(OUT/f'{stem}_preview.png',dpi=110)
        pdf.savefig(self.fig)


def training(pdf):
    d=Drawing(14,'BanhmiTTS baseline: training architecture',
        'Single speaker | baseline epoch 1489 | blue: text; green: audio; purple: latent; orange: training supervision')
    d.panel(.2,6.55,15.6,6.25,'(a) Posterior learning, monotonic alignment, and waveform reconstruction')
    d.box(.5,11.25,2.1,.8,'Phoneme IDs','x; sequence lengths',TEXT)
    d.box(3.25,11.1,2.65,1.1,'Text encoder','Embedding + Transformer\nh: 192 channels',TEXT)
    d.box(6.7,11.1,2.45,1.1,'Prior projection','1 × 1 Conv; 192 → 384\nper-token μp, log σp',LATENT)
    d.box(10.25,10.85,2.4,1.4,'Noise-scaled MAS','Gaussian log-likelihood\nmaximum monotonic path\nA; no gradient',TRAIN)
    d.box(13.45,11.1,1.9,1.1,'Target durations','w = sum over frames\nof alignment A',TRAIN,size=9.5)
    d.arrow([(2.6,11.65),(3.25,11.65)])
    d.arrow([(5.9,11.65),(6.7,11.65)])
    d.arrow([(9.15,11.65),(10.25,11.65)])
    d.arrow([(12.65,11.65),(13.45,11.65)])
    d.text(6.2,12.36,'h also conditions the duration branch in (b)',9)

    d.box(.5,8.9,2.1,.95,'Linear spectrogram','s: 513 × T\nframe lengths',AUDIO)
    d.box(3.25,8.7,2.65,1.3,'Posterior encoder','1 × 1 Conv + 16-layer WN\nprojection → μq, log σq\nreparameterized sampling',AUDIO,size=9.7)
    d.box(6.65,8.98,1.4,.75,'Latent z','192 × T',LATENT)
    d.box(8.85,8.75,2.65,1.2,'Forward flow f','4 × (Transformer coupling\n+ channel flip)\nzp = f(z)',LATENT,size=9.7)
    d.box(12.75,8.85,2.6,1.05,'Expand prior with A','μp, log σp\ntoken → frame resolution',TRAIN,size=9.7)
    d.arrow([(2.6,9.38),(3.25,9.38)])
    d.arrow([(5.9,9.38),(6.65,9.38)])
    d.arrow([(8.05,9.38),(8.85,9.38)])
    d.arrow([(10.18,9.95),(10.18,10.42),(11.45,10.42),(11.45,10.85)])
    d.text(10.06,10.17,'zp',9)
    d.arrow([(12.65,11.05),(13.02,11.05),(13.02,10.3),(14.05,10.3),(14.05,9.9)])
    d.text(14.0,10.52,'A + token prior',9)

    d.box(6.5,7.0,2.0,.95,'Random latent crop','32 frames; index i',LATENT)
    d.box(3.25,7.0,2.65,.95,'HiFi-GAN decoder','3 stages; resblock="2"',AUDIO)
    d.box(.5,7.0,2.1,.95,'Generated waveform','ŷ: 1 × 8,192',AUDIO)
    d.box(12.1,7.0,3.25,.95,'KL loss','zp, log σq, expanded μp / log σp',LOSS,size=9.5)
    d.arrow([(7.35,8.98),(7.35,7.95)])
    d.arrow([(6.5,7.47),(5.9,7.47)])
    d.arrow([(3.25,7.47),(2.6,7.47)])
    d.arrow([(10.18,8.75),(10.18,7.47),(12.1,7.47)])
    d.arrow([(14.05,8.85),(14.05,7.95)])
    d.text(.52,6.75,'The decoder receives z directly during training. The same crop index i is used for reference audio and mel targets.',9.4,ha='left')

    d.panel(.2,3.3,7.2,2.95,'(b) Duration learning (h and w are outputs of panel a)')
    d.box(.5,5.0,1.65,.72,'Text states h','stop gradient',TEXT,size=9.5)
    d.box(.5,3.82,1.65,.75,'MAS durations w','training target',TRAIN,size=9)
    d.box(2.65,4.64,2.35,1.13,'Flow-based SDP','duration NLL\n+ reverse sampling',TEXT,size=10)
    d.box(5.62,5.12,1.4,.65,'NLL loss',color=LOSS,size=10)
    d.box(5.15,3.67,1.88,1.13,'Duration D','h, log(w + ε),\npredicted log w',TRAIN,size=9.3)
    d.arrow([(2.15,5.36),(2.65,5.36)])
    d.arrow([(2.15,4.2),(2.4,4.2),(2.4,4.89),(2.65,4.89)])
    d.arrow([(5.0,5.44),(5.62,5.44)])
    d.arrow([(5.0,4.91),(5.38,4.91),(5.38,4.8)])
    d.arrow([(2.15,4.02),(4.55,4.02),(5.15,4.02)])
    d.text(3.75,3.47,'Duration adversarial losses update SDP and Duration D.',9.1)

    d.panel(7.65,3.3,8.15,2.95,'(c) Waveform adversarial learning')
    d.box(7.95,5.13,2.28,.66,'Reference waveform y',color=AUDIO,size=9.8)
    d.box(10.7,5.02,1.9,.85,'Matched crop','i × 256; 8,192 samples',AUDIO,size=9.0)
    d.box(7.95,4.13,2.28,.66,'Generated waveform ŷ',color=AUDIO,size=9.8)
    d.box(13.17,4.05,2.27,1.35,'Waveform D bank','1 × DiscriminatorS\n5 × DiscriminatorP\nperiods 2 / 3 / 5 / 7 / 11',TRAIN,size=9.1)
    d.arrow([(10.23,5.46),(10.7,5.46)])
    d.arrow([(12.6,5.46),(12.85,5.46),(12.85,5.1),(13.17,5.1)])
    d.arrow([(10.23,4.46),(13.17,4.46)])
    d.text(11.68,3.61,'Waveform LSGAN losses + discriminator feature matching',9.7)

    d.panel(.2,.28,7.2,2.75,'(d) Spectral reconstruction')
    d.box(.5,2.03,2.05,.6,'Reference linear spec',color=AUDIO,size=9.5)
    d.box(.5,.85,2.05,.6,'Generated waveform ŷ',color=AUDIO,size=9.3)
    d.box(3.03,1.85,2.05,.9,'80-band log-mel','from full linear spec;\nmatched 32-frame crop',AUDIO,size=9.3)
    d.box(3.03,.63,2.05,.9,'STFT → log-mel','80 bands; 32 frames',AUDIO,size=9.3)
    d.box(5.7,1.28,1.26,.9,'Mel L1','weight 45',LOSS,size=10)
    d.arrow([(2.55,2.33),(3.03,2.33)])
    d.arrow([(2.55,1.15),(3.03,1.15)])
    d.arrow([(5.08,2.29),(5.38,2.29),(5.38,1.94),(5.7,1.94)])
    d.arrow([(5.08,1.05),(5.38,1.05),(5.38,1.48),(5.7,1.48)])

    d.panel(7.65,.28,8.15,2.75,'(e) Training objectives')
    d.text(11.72,2.29,r'$L_G = L_{adv,audio} + L_{FM} + 45L_{mel} + L_{KL}$',13)
    d.text(11.72,1.77,r'$\quad + L_{SDP} + L_{adv,duration}$',13)
    d.text(11.72,1.13,r'$L_D = L_{D,audio} + L_{D,duration}$',13)
    d.text(11.72,.6,'Feature-matching term includes factor 2; KL coefficient = 1.',9.7)
    d.save('baseline_training_architecture',pdf)
    return d


def inference(pdf):
    d=Drawing(8,'BanhmiTTS baseline: inference architecture',
        'The deployed neural network uses the text encoder, reverse SDP, inverse acoustic flow, and waveform decoder.')
    d.panel(.2,.7,15.6,6.15,'Text-to-waveform synthesis')
    d.box(.45,5.4,1.4,.85,'Input text',color=TEXT)
    d.box(2.3,5.23,2.05,1.17,'Phoneme Encoding','eSpeak-ng → symbol IDs\nBOS / blanks / EOS',TEXT,size=9.5)
    d.box(4.95,5.23,2.3,1.17,'Text encoder','h; per-token\nμp and log σp',TEXT)
    d.box(8.03,5.23,2.28,1.17,'Token-level prior','diagonal Gaussian\n192 latent channels',LATENT,size=9.7)
    d.box(11.12,5.23,2.66,1.17,'Expand prior','μp, log σp → frame level\nusing predicted path',LATENT,size=9.8)
    for a,b in [(1.85,2.3),(4.35,4.95),(7.25,8.03),(10.31,11.12)]:
        d.arrow([(a,5.81),(b,5.81)])
    d.box(.6,3.25,3.25,1.05,'Duration noise','Gaussian εw; noise_scale_w = 0.8',TEXT,size=10)
    d.box(4.95,3.17,2.3,1.2,'SDP: reverse mode','conditioned on h; noise εw\noutput: predicted log w',TEXT,size=9.7)
    d.box(8.03,3.17,2.28,1.2,'Frame durations','exp → length scale → ceil\nlength_scale = 1 by default',TEXT,size=9.1)
    d.box(11.12,3.17,2.66,1.2,'Monotonic path','generate_path(durations)\nframe mask + alignment',LATENT,size=10)
    d.arrow([(6.1,5.23),(6.1,4.37)])
    d.arrow([(3.85,3.77),(4.95,3.77)])
    d.arrow([(7.25,3.77),(8.03,3.77)])
    d.arrow([(10.31,3.77),(11.12,3.77)])
    d.arrow([(12.45,4.37),(12.45,5.23)])
    d.box(11.12,1.14,2.66,1.2,'Prior sampling','zp = μp + σp · εz · sn\nGaussian εz; sn = 0.667',LATENT,size=9.8)
    d.box(8.03,1.14,2.28,1.2,'Inverse flow','z = f⁻¹(zp)\nreverse coupling + flips',LATENT,size=9.8)
    d.box(4.95,1.14,2.3,1.2,'HiFi-GAN decoder','resblock="2"\nupsampling ×8 ×8 ×4',AUDIO)
    d.box(.6,1.14,3.25,1.2,'Synthesized waveform','mono, 22.05 kHz\n1 × (256 × number of frames)',AUDIO,size=10)
    d.arrow([(13.78,5.81),(14.55,5.81),(14.55,1.74),(13.78,1.74)])
    for a,b in [(11.12,10.31),(8.03,7.25),(4.95,3.85)]:
        d.arrow([(a,1.74),(b,1.74)])
    d.text(8,.37,'Posterior encoder, MAS search, and both discriminator families are training-only. Noise scales shown are infer() defaults.',10)
    d.save('baseline_inference_architecture',pdf)
    return d


def decoder(pdf):
    d=Drawing(11,'BanhmiTTS baseline: decoder architecture',
        'HiFi-GAN-style dense residual decoder | resblock="2" | LeakyReLU slope 0.1 | no MobileNet blocks in this baseline')
    d.panel(.2,7.5,15.6,2.3,'(a) Full decoder: 256-fold temporal upsampling')
    d.box(.45,8.05,1.42,1.0,'Latent z','192 × T',LATENT)
    d.box(2.2,8.05,1.55,1.0,'Conv1d','k=7; p=3\n192 → 256',AUDIO)
    for x,num,rate,k,ci,co in [(4.12,1,8,16,256,128),(6.86,2,8,16,128,64),(9.6,3,4,8,64,32)]:
        d.box(x,7.9,2.35,1.3,f'Upsampling stage {num}',
            f'LReLU → ConvTranspose1d\nstride={rate}; k={k}; {ci} → {co}\n3-branch residual fusion',AUDIO,size=9.6)
    d.box(12.3,8.05,1.5,1.0,'LReLU + Conv','k=7; p=3\n32 → 1',AUDIO,size=9)
    d.box(14.18,8.05,1.32,1.0,'Tanh','waveform\n1 × 256T',AUDIO,size=9.5)
    for a,b in [(1.87,2.2),(3.75,4.12),(6.47,6.86),(9.21,9.6),(11.95,12.3),(13.8,14.18)]:
        d.arrow([(a,8.55),(b,8.55)])

    d.panel(.2,1.95,8.9,5.25,'(b) Residual fusion after every transposed convolution')
    d.box(.55,4.18,1.85,1.0,'Stage features u','C × Tstage',AUDIO,size=10)
    for y,k,ds in [(5.7,3,'1, 2'),(4.18,5,'2, 6'),(2.66,7,'3, 12')]:
        d.box(3.2,y,2.63,1.0,f'ResBlock2: kernel {k}',f'two residual steps\ndilations = ({ds})',AUDIO,size=10)
        d.arrow([(2.4,4.68),(2.77,4.68),(2.77,y+.5),(3.2,y+.5)])
        d.line([(5.83,y+.5),(6.27,y+.5),(6.27,4.68)])
    d.box(6.8,4.18,1.85,1.0,'Average','(u₃ + u₅ + u₇) / 3',AUDIO,size=9.8)
    d.arrow([(6.27,4.68),(6.8,4.68)])
    d.text(4.62,2.23,'C = 128 / 64 / 32 across the three stages; branch outputs share one shape.',9.4)

    d.panel(9.4,1.95,6.4,5.25,'(c) One ResBlock2 branch: two dense convolutions')
    d.box(12.0,6.04,2.75,.55,'Input u',color=AUDIO)
    d.box(12.0,4.92,2.75,.76,'LReLU → Conv1d','C → C; kernel k; dilation d₁',AUDIO,size=9.5)
    d.box(12.0,3.22,2.75,.76,'LReLU → Conv1d','C → C; kernel k; dilation d₂',AUDIO,size=9.5)
    for cy in (4.47,2.77):
        d.ax.add_patch(Circle((13.375,cy),.18,facecolor=WHITE,edgecolor=LINE,zorder=3))
        d.text(13.375,cy,'+',14)
    d.arrow([(13.375,6.04),(13.375,5.68)])
    d.arrow([(13.375,4.92),(13.375,4.65)])
    d.arrow([(13.375,4.29),(13.375,3.98)])
    d.arrow([(13.375,3.22),(13.375,2.95)])
    d.arrow([(12.0,6.315),(11.35,6.315),(11.35,4.47),(13.195,4.47)])
    d.arrow([(13.375,4.13),(11.65,4.13),(11.65,2.77),(13.195,2.77)])
    d.arrow([(13.375,2.59),(13.375,2.22)])
    d.text(10.65,5.0,'identity\nresidual',9)
    d.text(10.65,3.23,'identity\nresidual',9)
    d.text(8,1.37,'9 ResBlock2 branches in total; 18 residual Conv1d layers. Each branch has its own kernel and dilation pair.',11)
    d.text(8,.96,'Weight normalization: transposed convolutions and residual convolutions. conv_pre / conv_post are plain Conv1d.',10)
    d.text(8,.53,'The baseline already uses multi-receptive-field fusion. The project model named MRF replaces these dense branches with inverted residual blocks.',9.6)
    d.save('baseline_decoder_architecture',pdf)
    return d


NOTES = [
('Scope and evidence', [
 'Baseline means BanhmiTTS epoch 1489 (validation mel loss 19.7882), not the original Piper lj-med_1000 checkpoint and not the historical epoch-773 baseline.',
 'Checkpoint: /home/capstone/baseline_v2_noclip/checkpoints/best-epoch=1489-val_loss_mel=19.7882.ckpt. SHA-256: 921b0f6d7bfc82e40a056bcf095ae11efeec576c3f21280eb9cd15712b0ad7b2.',
 'On 2026-10-04, the checkpoint was read with weights_only=True and mmap=True; the SHA-256 agrees with the saved 2026-10-01 evidence. Transformer flow and duration-discriminator tensor keys are present. Snake, F0, MRD, and speaker-embedding keys are absent.',
 'Figures describe current source behavior using the baseline checkpoint configuration. They do not establish the historical training commit or reproduce an experiment. Current local source commit: 0a9bec22e314023e7c3a01f52fc8844f9e323e2c; architecture files were clean when inspected.'
 ]),
('Inputs, masks, and speaker scope', [
 'Training inputs are phoneme IDs [B,L], their lengths, cached linear magnitude spectrograms [B,513,T], spectrogram lengths, and reference waveforms [B,1,N]. Length-derived masks exclude padded token and frame positions.',
 'A single speaker is used: n_speakers=1 and gin_channels=0. No speaker embedding or speaker-conditioning branch is instantiated. Inference receives text IDs and lengths after the external phonemization frontend.'
 ]),
('Text encoder and conditional prior (enc_p)', [
 'Embedding table: 256 entries by 192 channels, scaled by sqrt(192). This is vocabulary capacity, not a claim that the dataset contains 256 distinct linguistic phonemes.',
 'Six Transformer encoder blocks, each with 2-head self-attention using relative-position embeddings (window_size=4), residual additions and layer normalization; a convolutional feed-forward network uses 192 -> 768 -> 192 channels, kernel 3, ReLU, and dropout 0.1. window_size limits the relative-position embedding table, not the attention span.',
 'The hidden states h have 192 channels. A 1x1 convolution projects h to 384 channels, split into the diagonal Gaussian prior mean and log standard deviation, each [B,192,L].'
 ]),
('Posterior encoder (enc_q; training only)', [
 'A 1x1 convolution maps 513 spectrogram channels to 192. The WaveNet-style stack contains 16 gated convolution layers with kernel 5, dilation_rate=1 (all dilations equal 1), weight normalization, tanh/sigmoid gating, and residual/skip connections.',
 'A 1x1 projection produces 384 channels for posterior mean and log standard deviation. Reparameterization samples z = mu_q + exp(log_sigma_q) * epsilon, masked to valid frames; z has 192 channels.'
 ]),
('Acoustic normalizing flow', [
 'Four TransformerCouplingLayer modules alternate with four channel flips. Each coupling splits 192 channels into 96/96. The unchanged half passes through a 1x1 projection (96 -> 192), then h + Transformer(h), then a 4-layer WaveNet-style network (kernel 5, dilation 1), and a 1x1 projection (192 -> 96).',
 'Each flow Transformer has 1 encoder block, 2 heads, hidden width 192, convolutional FFN width 384, FFN kernel 1, and dropout 0. The text-encoder Transformer is a separate network with different depth and FFN width.',
 'mean_only=True: the transformed half is x1 + m(x0), not an affine coupling with a learned scale. The reverse subtracts m(x0); log determinant is zero. Channel flips exchange the two halves between transformations.',
 'During training zp=f(z) supplies alignment and KL supervision; the decoder receives a crop of z directly. At inference a text-conditioned sample zp passes through f inverse to obtain the decoder latent.'
 ]),
('Monotonic alignment and duration targets', [
 'MAS maximizes the sum of frame/token Gaussian log-likelihoods computed from zp and the token prior. It runs without gradients. Noise is randn_like(scores) * std(scores) * max(0.01 - global_step * 0.000002, 0). The schedule is expressed in the code global_step, not epochs.',
 'Summing the hard alignment over frames yields token durations w. The same alignment expands token-level prior statistics to frame resolution. The KL calculation consumes zp, posterior log standard deviation, and these expanded prior statistics.',
 'Inference uses duration prediction and generate_path, not MAS search. Duration values are exp(logw) times length_scale, rounded up to integer frames. Current infer() also clamps extreme/nonfinite duration values; this numerical safeguard is not a separate architectural module.'
 ]),
('Flow-based stochastic duration predictor (dp)', [
 'This implementation retains the VITS-style flow-based SDP and adds duration adversarial supervision. It is not the adversarial-only duration predictor described in the VITS2 paper.',
 'Text conditioning detaches h, then applies 1x1 convolution, a 3-layer DDSConv stack, and 1x1 projection, all at width 192. DDSConv uses kernel-3 depthwise convolutions at dilations 1,3,9; channel LayerNorm and GELU; pointwise convolutions; dropout 0.5; residual connections.',
 'The duration-density flow has a 2-channel ElementwiseAffine followed by four ConvFlow/Flip pairs. Each ConvFlow is a rational-quadratic spline coupling with 10 bins and tail bound 5, conditioned by 3-layer DDSConv (kernel 3; width 192; dropout 0).',
 'For training NLL/variational dequantization, the auxiliary posterior encodes target w with post_pre, post_convs, and post_proj, then an ElementwiseAffine plus four ConvFlow/Flip pairs. A sigmoid auxiliary u dequantizes w; Log and the density flow produce the likelihood objective including the posterior correction.',
 'Reverse sampling uses Gaussian duration noise and only the duration-density branch; the auxiliary post_* branch is unused. The current _sample list slicing also omits the first forward ConvFlow, so three ConvFlow modules execute in reverse sampling. The source comment calling this merely a skipped Flip is imprecise.',
 'A reverse sample is used during training for duration adversarial loss, as well as at inference for predicted duration. Current SDP math is forced to float32. Its text conditioning is detached, so duration losses do not backpropagate into enc_p through this branch.'
 ]),
('Duration discriminator (model_d_dur; training only)', [
 'Detached text states pass through two Conv1d(k=3, 192 channels) -> ReLU -> LayerNorm -> Dropout(0.1) blocks. A 1x1 projection maps each real or predicted log-duration from 1 to 192 channels.',
 'The text and duration features concatenate to 384 channels, then pass through two Conv1d/ReLU/LayerNorm/Dropout blocks (384 -> 192 -> 192; k=3), followed by a per-token Linear(192,1) and Sigmoid.',
 'Real input is log(w+1e-6), obtained from MAS; fake input is SDP reverse-mode logw. Least-squares adversarial losses train the SDP and duration discriminator. A separate duration MSE regression objective is not present in this baseline.'
 ]),
('Waveform decoder (dec)', [
 'See the decoder figure. Conv1d(k=7) maps 192 to 256 channels. Three stages apply LeakyReLU(0.1), weight-normalized ConvTranspose1d, and the average of three ResBlock2 branch outputs. Strides 8,8,4; kernels 16,16,8; padding 4,4,2; channels 256->128->64->32.',
 'Each stage uses kernels 3,5,7 with dilation pairs (1,2), (2,6), (3,12), respectively. In each ResBlock2, two consecutive steps independently add Conv(LeakyReLU(input)) back to the step input. These are two convolutions total per branch, not two pairs of convolutions.',
 'Final LeakyReLU and a bias-free Conv1d(k=7, 32->1) precede tanh. Total upsampling is 256, matching the spectrogram hop. For training, 32 latent frames yield 8192 audio samples; inference decodes the predicted frame sequence.',
 'The baseline already has multi-receptive-field fusion, but does not use the project MRF/SEQ inverted-residual decoder. No Snake, F0 conditioning, Vocos, or MRD is active in this baseline.'
 ]),
('Waveform discriminator bank (model_d; training only)', [
 'The class called MultiPeriodDiscriminator contains six networks: one DiscriminatorS on raw waveform and five DiscriminatorP networks with periods 2,3,5,7,11. It does not contain the full three-scale HiFi-GAN MultiScaleDiscriminator.',
 'DiscriminatorS: Conv1d channels 1->16->64->256->1024->1024->1024, kernels 15,41,41,41,41,5, strides 1,4,4,4,4,1, groups 1,4,16,64,256,1; final Conv1d(1024->1,k=3). LeakyReLU slope 0.1 follows each intermediate convolution.',
 'Each DiscriminatorP reflect-pads to a multiple of its period and reshapes waveform into [B,1,N/period,period]. Five Conv2d layers use channels 1->32->128->512->1024->1024, kernels (5,1), temporal strides 3,3,3,3,1; final Conv2d kernel (3,1), 1024->1. Intermediate activations are LeakyReLU(0.1).',
 'Both types use weight normalization in this checkpoint (use_spectral_norm=False), and return discriminator scores plus intermediate feature maps. The same networks process real and generated crops; they are not separate real/fake parameter sets.'
 ]),
('Losses and crop correspondence', [
 'Generator loss is waveform adversarial LSGAN + feature matching + 45*mel_L1 + KL + SDP variational duration loss + duration adversarial LSGAN. feature_loss() already multiplies the summed feature-map L1 term by 2. KL coefficient is 1.',
 'Discriminator loss sums waveform LSGAN and duration LSGAN losses. There is no MRD or F0 loss contribution for this baseline.',
 'Reference mel is computed by applying the 80-band mel filterbank and log compression to the full cached linear spectrogram, then cropped at latent index i for 32 frames. Generated mel is computed from the generated 8192-sample waveform. Reference waveform is sliced at sample i*256 with length 8192.',
 'The waveform decoder receives latent vectors, not mel spectrograms. Mel is used for reconstruction supervision. Inference does not require the reference waveform, linear spectrogram, posterior encoder, MAS, or any discriminator.'
 ]),
('Suggested manuscript paragraph', [
 'The baseline adopts a single-speaker conditional variational architecture comprising a text encoder, a posterior encoder, a normalizing flow, a stochastic duration predictor, and a HiFi-GAN-style waveform decoder. The text encoder produces token-level Gaussian prior statistics, whereas the posterior encoder maps linear magnitude spectrograms to latent representations during training. A normalizing flow with Transformer-enhanced additive coupling layers maps posterior samples to the prior space, and noise-scaled monotonic alignment search establishes text-to-frame correspondence. The resulting durations supervise a flow-based stochastic duration predictor, which additionally receives adversarial supervision from a duration discriminator. The waveform decoder upsamples latent representations through three stages with factors of 8, 8, and 4, using parallel dense residual branches at each stage. Training combines mel reconstruction, KL divergence, duration likelihood, waveform adversarial, feature-matching, and duration adversarial objectives. During inference, predicted durations expand the text-conditioned prior, from which latent samples are drawn and transformed through the inverse flow before waveform generation.'
 ]),
]


def notes_pages(pdf, sections=None, title='Baseline component inventory and evidence'):
    # Readable documentation pages complete the internal component inventory.
    chunks=[]
    for section_title,paragraphs in (NOTES if sections is None else sections):
        chunks.append((section_title,True))
        for paragraph in paragraphs:
            for line in textwrap.wrap(paragraph,102,break_long_words=True,break_on_hyphens=False):
                chunks.append((line,False))
            chunks.append(('',False))
    fig=None
    y=0
    page=0
    def finish_page(current, page_number):
        current.canvas.draw()
        renderer = current.canvas.get_renderer()
        canvas = current.bbox
        for axis in current.axes:
            for artist in axis.texts:
                bb = artist.get_window_extent(renderer)
                if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > canvas.width or bb.y1 > canvas.height:
                    raise ValueError('Text outside PDF page: ' + artist.get_text())
        if page_number == 1:
            preview = 'baseline_inventory_preview.png' if sections is None else 'report_review_preview.png'
            current.savefig(OUT / preview, dpi=110)
        pdf.savefig(current)
        plt.close(current)
    for idx,(line,is_title) in enumerate(chunks):
        # Keep each section heading with at least two lines of its first paragraph.
        if fig is None or y < (1.15 if is_title else .55):
            if fig is not None:
                finish_page(fig, page)
            page+=1
            fig=plt.figure(figsize=(11.69,8.27),facecolor='white')
            ax=fig.add_axes([0,0,1,1]); ax.set(xlim=(0,11.69),ylim=(0,8.27)); ax.set_axis_off()
            ax.text(.55,7.88,title,fontsize=14,fontweight='bold',color=INK)
            ax.text(11.15,.25,f'2026-10-04 / {page}',ha='right',fontsize=8,color=INK)
            y=7.45
        if line:
            ax.text(.55,y,line,fontsize=10 if not is_title else 11.2,
                    fontweight='bold' if is_title else 'normal',color=INK,va='top')
        y-=.225 if not is_title else .32
    if fig is not None:
        finish_page(fig, page)


def provenance():
    paths=[REPO/'configs/default.yaml']
    paths += list((REPO/'banhmi_train/vits/modules').glob('*.py'))
    paths += [REPO/'banhmi_train/vits'/n for n in ('training.py','losses.py')]
    paths += [REPO/'banhmi_train/vits/utils'/n for n in ('attention.py','dds_conv.py','flows.py','normalization.py','resblocks.py','wavenet.py')]
    evidence=ROOT/'paper_revisions/thesis_ptq/evidence_HiFi_MobiNet_v2_2026-10-01/current_evidence.json'
    previous=json.loads(evidence.read_text(encoding='utf-8-sig'))['checkpoints']['baseline1489']
    live=json.loads((OUT/'baseline_checkpoint_inspection_2026-10-04.json').read_text(encoding='utf-8'))
    assert previous['sha256']==live['sha256']
    h=previous['hyper_parameters']
    assert h['resblock']=='2' and h['upsample_rates']==[8,8,4]
    assert h['resblock_kernel_sizes']==[3,5,7]
    assert h['resblock_dilation_sizes']==[[1,2],[2,6],[3,12]]
    assert h['hidden_channels']==192 and h['filter_channels']==768 and h['n_layers']==6
    assert h['posterior_encoder_layers']==16 and h['flow_n_flows']==4
    assert h['segment_size']//h['hop_length']==32
    assert h['use_snake'] is False and h['use_mrd'] is False and h['use_vocos'] is False
    data={'date':'2026-10-04','description':'Current source architecture, checked against baseline checkpoint metadata and current state keys.',
          'source_commit':'0a9bec22e314023e7c3a01f52fc8844f9e323e2c',
          'training_commit':'Not established by this architecture inspection.',
          'checkpoint':live,'checkpoint_hyper_parameters':h,
          'sources':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (OUT/'baseline_architecture_evidence.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    notes='\n\n'.join(title+'\n'+'\n\n'.join(paragraphs) for title,paragraphs in NOTES)
    (OUT/'baseline_architecture_notes.txt').write_text(notes+'\n',encoding='utf-8')
    captions={
      'baseline_training_architecture':'Training architecture of the BanhmiTTS baseline. Posterior latents directly condition the waveform decoder, while their flow-transformed representations support monotonic alignment and KL supervision. The flow-based duration predictor is trained with duration likelihood and duration adversarial objectives. Waveform discrimination uses one scale discriminator and five period discriminators. Mel spectrograms are used only for reconstruction supervision in the illustrated path.',
      'baseline_inference_architecture':'Inference architecture of the BanhmiTTS baseline. Predicted durations determine the monotonic expansion of the text-conditioned Gaussian prior. Samples from the expanded prior pass through the inverse normalizing flow and the HiFi-GAN-style decoder to produce speech. The posterior encoder, MAS search, and discriminators are excluded from inference.',
      'baseline_decoder_architecture':'Waveform decoder of the BanhmiTTS baseline. Three upsampling stages use factors of 8, 8, and 4, respectively. Each stage averages three dense ResBlock2 branches with kernels 3, 5, and 7 and dilation pairs (1,2), (2,6), and (3,12). Each branch consists of two residual convolution steps.'}
    tex=[]
    for stem,caption in captions.items():
        (OUT/f'{stem}.caption.txt').write_text(caption+'\n',encoding='utf-8')
        tex += [r'\begin{figure*}[t]',r'  \centering',
                r'  \includegraphics[width=\textwidth]{'+stem+'.pdf}',
                r'  \caption{'+caption+'}',r'  \label{fig:'+stem.replace('_','-')+'}',r'\end{figure*}','']
    (OUT/'baseline_architecture_figures.tex').write_text('\n'.join(tex),encoding='utf-8')


if __name__=='__main__':
    provenance()
    with PdfPages(OUT/'baseline_architecture_complete.pdf') as pdf:
        for draw in (training,inference,decoder):
            d=draw(pdf); plt.close(d.fig)
        notes_pages(pdf)
    print('Created 3 checked architecture figures (SVG/PDF/PNG), captions, TeX inclusion snippets, source evidence, and the complete PDF dossier.')
