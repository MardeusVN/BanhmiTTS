# Literature review: block nhẹ (depthwise-separable / inverted-residual) trong vocoder và TTS

Ngày tìm kiếm: 04–05/10/2026 (UTC 2026-10-04T17:55Z – 18:15Z). Mục đích: trả lời câu hỏi "đã có công trình nào dùng depthwise-separable hoặc inverted-residual block trong vocoder/TTS chưa?", để **giới hạn đúng claim novelty** của HiFi-MobiNet. Đây là review có phạm vi, không phải systematic review.

Nguồn đã xác minh: [evidence/literature/verified_literature.json](evidence/literature/verified_literature.json). BibTeX: [references.bib](references.bib).

## 1. Chiến lược tìm kiếm

| Mục | Nội dung |
|---|---|
| Công cụ | Web search (một công cụ tổng hợp kết quả, khu vực US); xác minh tại nguồn gốc: trang abstract arXiv (meta `citation_*`), toàn văn HTML ar5iv, Crossref API, Semantic Scholar Graph API, ISCA archive, trang tạp chí, trang demo của tác giả |
| Truy vấn | "depthwise separable convolution lightweight neural vocoder GAN"; "SqueezeWave extremely lightweight vocoders depthwise separable"; "inverted residual MobileNet block HiFi-GAN vocoder generator"; "WaveNeXt ConvNeXt-based fast neural vocoder"; "LightSpeech … depthwise separable"; "lightweight end-to-end TTS multi-band … MB-iSTFT-VITS"; "DeepGAN … depthwise separable HiFi-GAN"; "Vocos … ConvNeXt"; "lightweight HiFi-GAN variant depthwise separable convolution mobile on-device vocoder"; "MobileNetV2 inverted residual blocks speech synthesis vocoder edge device"; "Conformer … convolution module pointwise depthwise"; "iSTFTNet …" |
| Tiêu chí nhận | Vocoder/TTS (hoặc khối tham chiếu trực tiếp) có dùng depthwise-separable, inverted-residual/inverted-bottleneck hay depthwise convolution để giảm chi phí; hoặc mô hình VITS gọn nhẹ (cùng bối cảnh) |
| Quy tắc bằng chứng | Snippet của công cụ tìm kiếm **chỉ dùng để định vị**, không dùng để xác minh. Mỗi nhận định trong bảng có locator và mức xác minh: **FT** = đọc toàn văn; **AB** = đọc abstract tại nguồn hoặc qua API; **MD** = chỉ metadata |
| Không làm | Google Scholar/IEEE Xplore/Scopus không được truy vấn có hệ thống. Không lọc theo năm. Không đọc hết toàn văn mọi bài. Chỉ tình cờ tìm thấy một bài tiếng Trung (Tang et al.); không tìm có chủ đích ngoài tiếng Anh. Một số bài có bản hội nghị nhưng chỉ bản arXiv được mở. |

## 2. Các công trình liên quan (đã xác minh)

### 2.1. Khối gốc

| Công trình | Nội dung liên quan (locator) | Mức | Quan hệ với HiFi-MobiNet |
|---|---|---|---|
| MobileNets (Howard et al., 2017; arXiv:1704.04861) | "MobileNets are based on a streamlined architecture that uses depthwise separable convolutions" (Abstract) | FT | Nguồn của depthwise-separable trong mạng nhẹ |
| MobileNetV2 (Sandler et al., 2018) | Bảng 1 (bottleneck residual block), §3.2–3.4, §4, Bảng 2 (đã kiểm ở [architecture-comparison.md §3](architecture-comparison.md)) | FT | **Nguồn cảm hứng chính** (tác giả xác nhận) |
| ConvNeXt (Liu et al., 2022; arXiv:2201.03545) | Dùng "inverted bottleneck" và "depthwise convolution, a special case of grouped convolution where the number of groups equals the number of channels" (mục thiết kế ResNeXt/inverted bottleneck) | FT | Khối inverted bottleneck đặt depthwise **trước**, khác thứ tự MobileNetV2 mà dự án dùng |
| Conformer (Gulati et al., 2020; arXiv:2005.08100) | "The convolution module contains a pointwise convolution with an expansion factor of 2 projecting the number of channels with a GLU activation layer, followed by a 1-D Depthwise convolution. The 1-D depthwise conv is followed by a Batchnorm and then a swish activation layer." (chú thích Hình 2) | FT | Tiền lệ trong miền speech cho chuỗi pointwise → depthwise 1D (ASR, không phải vocoder) |

### 2.2. Vocoder dùng depthwise-separable hoặc inverted-residual (gần nhất)

| Công trình | Nội dung liên quan (locator) | Mức | Quan hệ |
|---|---|---|---|
| **SqueezeWave** (Zhai et al., 2020; arXiv:2001.05685) | "§3.2 Depthwise convolutions: we replace 1D convolutions in the in_layer with depthwise separable convolutions" (vocoder dạng flow, cải tiến từ WaveGlow) | FT | Depthwise-separable 1D trong vocoder (không phải GAN) |
| **FBWave** (Wu et al., 2020; arXiv:2011.12985) | "we adopted inverted residual blocks to replace the complex WaveNet-like functions used in WaveGlow and SqueezeWave"; "A major difference … is the adoption of **1D inverted residual blocks (IRBs)** in the ConvFlow. IRBs have become the de facto building block for efficient computer vision models" | FT | **Đã dùng inverted residual block 1D trong vocoder** (dạng flow, hướng streaming trên thiết bị edge). Claim "first IRB in a vocoder" **không đúng** |
| WOLONet (Wang & Si, 2022; arXiv:2206.09920) | "a novel lightweight block that uses a location-variable, channel-independent, and depthwise dynamic convolutional kernel" (Abstract) | FT | Vocoder nhẹ dùng depthwise (động) |
| **Tang et al., 2022** (Journal of Signal Processing 38(9):1988–1998) | Abstract: dùng "depthwise separable convolution to replace standard convolutions" trong HiFi-GAN; giảm ~67,72% tham số; tốc độ GPU/CPU tăng 11,72%/28,98% | AB | **Depthwise-separable trong generator HiFi-GAN** |
| **MISRNet** (Kaneko et al., Interspeech 2022) | §1: MISRNets đạt chất lượng tốt hơn "networks with other lightweight modules (i.e., depthwise separable convolution (DSC))"; §3.2(4) + Bảng 5: **HiFi-DSC MOS 3,52 ± 0,12** so với HiFi-MISR 4,07 ± 0,10 (HiFi-GAN V2 là 4,09, Bảng 2); "HiFi-DSC/iSTFT-DSC performed more poorly" | FT | **DSC trong HiFi-GAN đã được dùng làm baseline, và làm giảm MOS** trong thiết lập của họ: LJSpeech 22,05 kHz, vocoder độc lập, HiFi-GAN V2 |
| **DeepGAN** (Jiang et al., ICDSP 2024) | Abstract: "an extension to HiFi-GAN … which utilizes depthwise separable convolution as the primary unit within the network, introduces a novel upsample module, and incorporates a lightweight excitation generation network" | AB (qua Semantic Scholar API; trang ACM trả về 403) | **HiFi-GAN với depthwise-separable làm đơn vị chính.** Đây là công trình gần nhất về ý tưởng |

### 2.3. Vocoder kiểu ConvNeXt (inverted bottleneck có depthwise)

| Công trình | Nội dung liên quan (locator) | Mức | Quan hệ |
|---|---|---|---|
| Vocos (Siuzdak, 2023; arXiv:2306.00814) | §3.2: "Each block consists of a depthwise convolution, followed by an inverted bottleneck that projects features into a higher dimensionality using pointwise convolution. GELU …, and Layer Normalization …" | FT | Generator vocoder dùng khối inverted bottleneck và depthwise (thứ tự ConvNeXt, độ phân giải thời gian thấp, đầu ra iSTFT) |
| WaveNeXt (Okamoto et al., ASRU 2023) | Abstract: thay lớp iSTFT của Vocos bằng lớp tuyến tính học được; dùng ConvNeXt | AB | Như trên |

### 2.4. TTS và VITS gọn nhẹ (bối cảnh)

| Công trình | Nội dung liên quan (locator) | Mức | Quan hệ |
|---|---|---|---|
| MB-iSTFT-VITS (Kawamura et al., 2022; arXiv:2210.15975) | §1: decoder của VITS "is the most computationally expensive"; thay một phần decoder bằng iSTFT và tạo đa băng | FT | Cùng nhận định decoder là phần đắt nhất của VITS; giảm chi phí theo hướng khác (iSTFT) |
| iSTFTNet (Kaneko et al., 2022; arXiv:2203.02395) | Abstract: "we applied our ideas to three HiFi-GAN variants and made the models faster and more lightweight" | FT | Làm nhẹ HiFi-GAN bằng iSTFT |
| LightSpeech (Luo et al., 2021; arXiv:2102.04040) | "we use SepConv as an alternative of vanilla convolution" (không gian tìm kiếm NAS) | FT | Depthwise-separable trong acoustic model TTS |

## 3. Định vị HiFi-MobiNet

**Đã có trước** (không được claim là mới):

- Depthwise-separable convolution trong vocoder: SqueezeWave, WOLONet.
- Depthwise-separable trong **generator HiFi-GAN**: Tang et al. 2022, DeepGAN 2024; MISRNet dùng làm baseline.
- **Inverted residual block 1D trong vocoder:** FBWave 2020.
- Khối inverted bottleneck + depthwise trong generator vocoder: Vocos, WaveNeXt.
- Làm nhẹ decoder của VITS: MB-iSTFT-VITS.

**Điểm khác biệt của HiFi-MobiNet** (chỉ trong phạm vi đã tìm, chưa đối chiếu toàn văn DeepGAN và Tang et al.):

1. Khối theo đúng mẫu **MobileNetV2** (pointwise → depthwise → pointwise tuyến tính, shortcut identity) thay **ResBlock2 trong decoder của một hệ TTS end-to-end kiểu VITS**, không phải một vocoder độc lập.
2. Đi kèm SnakeBeta (không anti-aliasing) và MRD.
3. So sánh trực tiếp hai cách ghép, **song song kiểu MRF** và **nối tiếp**, trên cùng khối.
4. Khám phá expansion từ t = 6 về t = 1 với lý do chi phí theo độ phân giải thời gian.
5. Hướng tới suy luận CPU/ONNX. Kết quả triển khai cuối vẫn còn chờ.

Những điểm này **có thể là đóng góp kỹ thuật/thực nghiệm**, nhưng **chưa đủ để gọi là "novel block" hay "first"**: DeepGAN và Tang et al. chỉ mới được đọc ở mức abstract, có thể chứa thiết kế tương tự.

**Bằng chứng ngược chiều phải thảo luận:** MISRNet cho thấy thay MRF của HiFi-GAN V2 bằng DSC làm **giảm** MOS người nghe (3,52 so với 4,09). Kết quả của HiFi-MobiNet (UTMOSv2 của SEQ/MRF cao hơn baseline) khác thiết lập ở nhiều điểm:

- end-to-end VITS thay vì vocoder độc lập;
- SnakeBeta và MRD;
- khối MobileNetV2 có pointwise trước depthwise và zero-init;
- UTMOSv2 thay vì MOS người nghe;
- số epoch và split khác.

Vì vậy hai kết quả **không mâu thuẫn trực tiếp**, nhưng cũng không thể dùng kết quả của dự án để nói DSC "luôn" giữ được chất lượng.

## 4. Đoạn Related Work đề xuất (tiếng Anh)

> **Lightweight convolutional blocks for speech synthesis.** Depthwise separable convolutions (Howard et al., 2017) and the inverted residual bottleneck of MobileNetV2 (Sandler et al., 2018) are standard tools for reducing the cost of convolutional networks, and related pointwise–depthwise designs appear in speech models such as the Conformer convolution module (Gulati et al., 2020). In neural vocoding, SqueezeWave replaced the 1D convolutions of WaveGlow's WaveNet-like layers with depthwise separable convolutions (Zhai et al., 2020), and FBWave adopted 1D inverted residual blocks in a flow-based streaming vocoder (Wu et al., 2020). For GAN vocoders, depthwise separable convolutions have been used to lighten the HiFi-GAN generator (Tang et al., 2022; Jiang et al., 2024), while Kaneko et al. (2022) reported that a depthwise-separable variant of HiFi-GAN V2 obtained a lower MOS than their multi-input shared residual block. ConvNeXt-style inverted bottlenecks with depthwise convolutions underlie the Fourier-domain vocoders Vocos (Siuzdak, 2023) and WaveNeXt (Okamoto et al., 2023), and other work reduces the cost of the HiFi-GAN or VITS decoder through inverse-STFT output layers (Kaneko et al., 2022; Kawamura et al., 2022). Our work differs in scope rather than in the basic building block: we replace the ResBlock2 groups inside the decoder of an end-to-end VITS-style TTS model with MobileNetV2-pattern blocks, compare parallel multi-receptive-field and sequential arrangements of the same block, and report how the expansion factor was reduced for the high-time-resolution stages.

Ghi chú cho tác giả:

- Câu cuối của đoạn trên là claim khác biệt **về phạm vi**, không phải novelty tuyệt đối.
- Trước khi nộp, nên đọc toàn văn DeepGAN và Tang et al. để chắc chắn hai bài này không đã làm đúng việc thay ResBlock trong VITS. Nếu có, phải sửa câu cuối.
- Phải ghi hai tên cùng là "Kaneko et al. (2022)" (MISRNet và iSTFTNet) thành 2022a/2022b theo style của tạp chí.

## 5. Giới hạn của review

- Không phải systematic review. Chỉ truy vấn qua một công cụ web search, sau đó xác minh từng bài tại nguồn.
- DeepGAN và Tang et al. chỉ đọc abstract. WaveNeXt chỉ đọc abstract. FBWave, SqueezeWave và WOLONet là bản arXiv; chưa kiểm xem có bản đã bình duyệt hay không.
- Có thể còn sót các công trình gần (ví dụ các biến thể HiFi-GAN hoặc VITS nhẹ dùng MobileNet block trong hội nghị khu vực hay tạp chí không tiếng Anh).
- Năm và venue của các bài chỉ có bản arXiv được ghi theo arXiv. Kiểm lại bản hội nghị trước khi nộp; xem cột `note` trong `references.bib`.
