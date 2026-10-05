"""Render the evidence-based review alongside the baseline architecture figures."""
from pathlib import Path
import hashlib
import json
from matplotlib.backends.backend_pdf import PdfPages
from draw_baseline_architecture import notes_pages, ROOT, OUT


SECTIONS = [
('Kết luận đối chiếu report Piper / VITS2 / BanhmiTTS', [
 'Ngày kiểm tra: 04/10/2026. Report được đọc: BanhmiTTS/docs/Piper_VITS2_BanhmiTTS_differences.md. Đã đọc code hiện tại, checkpoint baseline 1489 và Piper gốc, nguồn VITS/VITS2, repo Piper và p0p4k. Không huấn luyện, suy luận, export hoặc chạy lại benchmark. Report gốc và code mô hình được giữ nguyên.',
 'Phần mô tả kiến trúc trong report phần lớn đúng. Những kết luận về tính công bằng, test-set, mức ảnh hưởng của lỗi và các yếu tố gây ra cải thiện chất lượng cần sửa. Các khác biệt với VITS2 không tự động là lỗi của một hệ thống chủ động kế thừa VITS/Piper.'
 ]),
('1. Đúng: baseline hiện tại có các thành phần lấy ý tưởng từ VITS2', [
 'Checkpoint baseline epoch 1489 có trọng số Transformer trong flow và duration discriminator. Cấu hình MAS noise: 0.01 và decay 2e-6. Baseline vẫn dùng linear spectrogram 513 bin, blank token và flow-based SDP. Decoder dùng resblock="2", LeakyReLU, upsampling 8/8/4. Không có F0, Snake, MRD, Vocos hoặc speaker embedding.',
 'VITS2 dùng mel 80 bin và bỏ blank. Bài báo mô tả duration generator với loss adversarial + MSE, huấn luyện riêng; BanhmiTTS dùng flow-based SDP với duration likelihood + adversarial loss, không có duration MSE. Vì vậy tên phù hợp là: a Piper-derived VITS baseline augmented with selected VITS2-inspired components. Nguồn VITS2: https://www.isca-archive.org/interspeech_2023/kong23_interspeech.pdf (mục 2.1 và 3).',
 'Giữ linear spectrogram là lựa chọn kế thừa VITS; mức giảm 0.19 MOS khi thay đầu vào posterior bằng mel thuộc ablation VITS. Đây không phải ablation do nhóm thực hiện. Nguồn: https://arxiv.org/html/2106.06103#S4.SS1'
 ]),
('2. Cần sửa: khẳng định cùng test-set và kiểm soát hoàn toàn', [
 'Đã tính lại giao ID từ hai manifest lưu ngày 01/10: eval_true_testset_500_baseline.json và eval_true_testset_500_mrf.json có 500 ID riêng biệt mỗi file nhưng chỉ giao nhau 21 ID. Hai file ở paper_revisions/thesis_ptq/evidence_S01_S05_2026-10-01/raw/tmp/.',
 'Chuỗi text trong raw ONNX baseline khớp manifest baseline; raw ONNX MRF khớp manifest MRF. Raw SEQ PyTorch và ONNX khớp thứ tự text của baseline. Vì vậy các kết quả cũ được dẫn không thể được mô tả là cả baseline/MRF/SEQ dùng cùng 500 câu.',
 'Trong canonical split được lưu ngày 01/10, manifest MRF có 478 ID thuộc train, 1 thuộc validation và 21 thuộc test. Điều này chứng minh manifest MRF khác canonical test, chưa chứng minh chính checkpoint MRF đã train trên 478 ID đó: cần manifest lịch sử thật của lần train.',
 'Code hiện tại đọc canonical_split.json không chứng minh tất cả checkpoint trước đây đều dùng split này. Nếu nhóm đã chạy lại, phải cung cấp JSON/manifest/log mới để thay kết luận dựa trên bản lưu. Dùng cùng một số module không làm các yếu tố gây nhiễu tự triệt tiêu.',
 'P-value không sửa được khác biệt test-set hoặc không rõ nguồn checkpoint/export. Câu WER ngang nhau nên đổi thành chưa phát hiện khác biệt có ý nghĩa trong phép kiểm định đã dùng; thiếu ý nghĩa thống kê không chứng minh tương đương.'
 ]),
('3. Phát hiện bổ sung: decoder baseline và Piper không giống hệt', [
 'Hai decoder cùng họ HiFi-GAN/ResBlock2, cùng kernel và số kênh theo checkpoint. Tuy nhiên Piper gọi F.leaky_relu(x) ngay trước conv_post, dùng slope mặc định 0.01; BanhmiTTS gọi LeakyReLUActivation với slope 0.1 ở vị trí đó.',
 'Vị trí local: piper/src/python/piper_train/vits/models.py:364; BanhmiTTS/banhmi_train/vits/modules/generator.py:168 và vits/utils/normalization.py:31. Nguồn Piper gốc cũng có khác biệt này: https://github.com/rhasspy/piper/blob/master/src/python/piper_train/vits/models.py#L337 ; mặc định API: https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.leaky_relu.html',
 'Nên viết cùng cấu trúc decoder tổng thể, có khác biệt ở hệ số LeakyReLU cuối. Chưa có thực nghiệm chứng minh đây là nguyên nhân chênh UTMOS. Không sửa activation của checkpoint đã train chỉ để làm hai code giống nhau.'
 ]),
('4. MAS noise: đếm step đúng là điểm cần chú ý, ảnh hưởng chất lượng chưa biết', [
 'Đã đọc mã Lightning 1.7.7 đang cài trong WSL: global_step lấy số optimizer steps; mỗi optimizer cập nhật bộ đếm sau step. Code BanhmiTTS dùng hai optimizer G/D. Với một lượt cập nhật mỗi optimizer trong mỗi batch và không tích lũy gradient, hệ số max(0.01-global_step*2e-6,0) về 0 sau khoảng 2.500 batch.',
 'Đây là khác biệt về đơn vị đếm nếu mong muốn 5.000 batch. Chia global_step cho 2 chỉ thích hợp với đúng lịch optimizer hiện tại; bộ đếm batch/update được định nghĩa rõ sẽ bền vững hơn nếu đổi lịch huấn luyện.',
 'Tỷ lệ khoảng 16 lần là phép quy đổi số ví dụ với giả định effective batch 32 so với 256, không phải phép đo tốc độ hội tụ hay chất lượng. Không suy từ ablation bỏ hoàn toàn noise sang kết luận tác động của lịch ngắn hơn là nhỏ. Nguồn lịch trong paper: VITS2, mục 2.2; bộ đếm đã lưu ở report_verification_evidence_2026-10-04.json.'
 ]),
('5. Linear spectrogram và blank token là khác biệt thiết kế', [
 'Chỉ cần đổi sang mel và bỏ blank nếu mục tiêu là tái lập đúng thiết kế được mô tả trong VITS2. Với baseline kế thừa VITS/Piper, có thể giữ hai lựa chọn này và mô tả chính xác; không có yêu cầu khoa học nào bắt buộc thay chỉ vì chúng khác paper VITS2.',
 'Bỏ blank thay đổi cấu trúc chuỗi token mà checkpoint đã học, nhưng không bắt buộc đổi bảng symbol-to-ID. Câu mất tương thích bảng phoneme là quá rộng. Tương thích lookup table và tương thích phân bố chuỗi đầu vào là hai việc khác nhau.'
 ]),
('6. Phải phân biệt paper VITS2 và bản tái hiện p0p4k', [
 'Report nhận xét đúng rằng BanhmiTTS không trùng toàn bộ cấu hình p0p4k. Trong BanhmiTTS, Transformer trong coupling có 1 lớp, FFN 384, kernel 1. p0p4k ResidualCouplingTransformersLayer2 dùng FFN bằng hidden_channels và kernel nhận từ coupling; config LJSpeech chọn pre_conv, một biến thể khác.',
 'Vì vậy comment khẳng định khớp hoàn toàn Layer2 cần thu hẹp thành cùng thứ tự cấu trúc pre -> residual attention -> WN. Không lấy resblock="1" trong config p0p4k làm bằng chứng rằng đó chính là cấu hình decoder do tác giả paper sử dụng.',
 'Nguồn triển khai cộng đồng: https://github.com/p0p4k/vits2_pytorch/blob/main/models.py ; https://github.com/p0p4k/vits2_pytorch/blob/main/configs/vits2_ljs_base.json . Trang chính thức của bài được kiểm là https://vits-2.github.io/demo/ ; không thấy liên kết code chính thức tại nguồn này. Không cần khẳng định tuyệt đối tác giả chưa từng công bố.'
 ]),
('7. Duration discriminator: padding có vào loss, mức tác động chưa được đo', [
 'Code mask feature trước Linear/Sigmoid nhưng không mask xác suất đầu ra hoặc phép mean trong LSGAN loss. Ở padding, đầu ra là sigmoid(bias). Report đúng về cơ chế này.',
 'Cần bỏ kết luận chỉ tác động nhỏ lên bias: mean trên cả padding làm thay đổi tỷ trọng vị trí hợp lệ; bias cuối được dùng cho cả token hợp lệ. Mức ảnh hưởng phụ thuộc tỷ lệ padding và quá trình học, chưa có ablation để lượng hóa.',
 'Nguồn local: banhmi_train/vits/modules/duration_discriminator.py:43-49 và vits/losses.py:16-35. Chỉ lấy code chung làm bằng chứng cả ba model chịu cùng mức ảnh hưởng là không đủ.'
 ]),
('8. Mel dưới bf16: xác nhận được đường code, chưa xác minh hai con số sai số', [
 'spectrogram_torch ép float32; phép matmul với mel filterbank ở spec_to_mel_torch nằm ngoài vùng autocast bị tắt. Vì vậy nhận định một phần phép biến đổi mel có thể chạy bf16 dưới autocast là có cơ sở. Nguồn: banhmi_train/mel_processing.py:37,72-78 và vits/training.py:534-551.',
 'Chưa có raw log, dữ liệu đầu vào và script đo riêng được xác minh cho cặp sai số mean 0.0017 / max 0.0077. Không coi hai số này là kết quả đã được kiểm độc lập trong lượt này.',
 'Cùng precision không đảm bảo mức tác động lên các cấu hình giống nhau. Không thể quy nguyên nhân chênh UTMOS cho bf16 chỉ từ đường code. So sánh loss giữa hệ thống còn cần thống nhất data, crop, định nghĩa loss, hệ số và chế độ đánh giá.'
 ]),
('9. Piper: checkpoint xác nhận split/precision, chưa xác nhận leakage có lợi bao nhiêu', [
 'Đã đọc checkpoint lj-med_1000.ckpt: epoch=999 (đếm từ 0), global_step=1114000, batch_size=22, precision=32, devices="1", validation_split=0.05, num_test_examples=0, max_phoneme_ids=400. resblock="2", upsampling 8/8/4, use_sdp=True.',
 'Các thông tin này cho thấy không có test holdout được chỉ định trong config và có nguy cơ trùng dữ liệu với phép đánh giá LJSpeech của nhóm. Không có manifest train gốc để xác định chính xác ID trùng. Không được khẳng định mức lợi cho Piper hoặc vì vậy chiến thắng của SEQ là thận trọng hơn.',
 'Audio nghe hợp lý và WER hợp lý không chứng minh đầy đủ lookup table khớp. Cần so toàn bộ mapping, special tokens, frontend/voice, phiên bản phonemizer và chuỗi input nếu muốn khẳng định tương thích tuyệt đối.',
 'Bộ JSON Piper tương ứng với các p-value trong report chưa được xác minh độc lập trong lượt này. Gọi đây là checkpoint Piper công bố hoặc external reference baseline; chỉ riêng nguồn checkpoint không đủ để gọi nó là SOTA.'
 ]),
('10. So sánh các cấu hình và việc cần làm tiếp', [
 'Baseline dùng LeakyReLU và không MRD; MRF/SEQ dùng SnakeBeta và MRD. Vì vậy mức cải thiện chất lượng là của cả cấu hình, không riêng ResBlockInverted. Activation còn ảnh hưởng FLOPs/latency và số tham số; không nên khẳng định các chỉ số hiệu năng hoàn toàn không chịu yếu tố gây nhiễu.',
 'SEQ so với MRF có thể là thiết kế để nghiên cứu cách tổ chức decoder, nhưng các kết quả cũ chưa thành ablation được kiểm soát hoàn toàn khi test-set khác và nguồn MRF ONNX cũ còn chưa nối chắc chắn về checkpoint 1386.',
 'Một checkpoint tốt nhất cho mỗi cấu hình không chứng minh nhóm chỉ từng chạy đúng một lần. Nếu chưa có nhiều seed độc lập, chỉ nên nói kết quả báo cáo chưa lượng hóa độ biến thiên giữa các lần train. P-value trên nhiều câu không thay thế đánh giá nhiều seed.',
 'Ưu tiên tiếp theo: chốt checkpoint và graph hash cho từng hàng; chốt manifest lịch sử; dùng tập đánh giá chung thực sự độc lập; nối JSON/log/command đến từng số; sửa cách gọi baseline và phạm vi kết luận. Thay đổi code huấn luyện là quyết định riêng, không cần thực hiện để hoàn tất sơ đồ kiến trúc hiện có.',
 'Optimizer AdamW/betas/lr nhìn chung khớp ý tưởng báo cáo; 0.999**(1/8) = 0.999874945278..., nên 0.999875 là giá trị làm tròn, không phải đẳng thức chính xác. Đây là chỉnh câu chữ nhỏ.'
 ]),
('Các sản phẩm kiến trúc đã hoàn thành', [
 'baseline_architecture_complete.pdf: sơ đồ huấn luyện, suy luận, decoder và bản kê tất cả module, tensor, activation, loss, mask và nguồn bằng chứng.',
 'Các hình riêng: baseline_training_architecture, baseline_inference_architecture, baseline_decoder_architecture. Mỗi hình có PDF/SVG/PNG và caption tiếng Anh. Mã vẽ: draw_baseline_architecture.py. Nguồn code mô hình không bị sửa trong lượt kiểm tra này.'
 ]),
]


def collect_evidence():
    base=ROOT/'paper_revisions/thesis_ptq/evidence_S01_S05_2026-10-01/raw/tmp'
    names=['eval_true_testset_500_baseline.json','eval_true_testset_500_mrf.json',
           'eval_baseline_fp32_onnx_500_results.json','eval_mrf_fp32_onnx_500_results.json',
           'eval_seq111_fp32_seeded_500_results.json','eval_seq_final_fp32_onnx_results.json']
    data={name:json.loads((base/name).read_text(encoding='utf-8-sig')) for name in names}
    baseline=data[names[0]]; mrf=data[names[1]]
    comparison={'date':'2026-10-04','evidence_scope':'Archived raw manifests/results saved on 2026-10-01; no inference rerun.',
       'files':{n:{'sha256':hashlib.sha256((base/n).read_bytes()).hexdigest(),
                   'count':len(data[n]),
                   'metric_means':{k:sum(float(x[k]) for x in data[n])/len(data[n])
                         for k in ('rtf','utmosv2','wer') if all(k in x for x in data[n])}}
                    for n in names},
       'manifest_id_intersection':len({x['audio_path'] for x in baseline}&{x['audio_path'] for x in mrf}),
       'text_order_checks':{n:{'matches_baseline':[x['text'] for x in data[n]]==[x['text'] for x in baseline],
                              'matches_mrf':[x['text'] for x in data[n]]==[x['text'] for x in mrf]} for n in names[2:]}}
    (OUT/'report_manifest_comparison_2026-10-04.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')


if __name__=='__main__':
    collect_evidence()
    stem='Piper_VITS2_BanhmiTTS_review_2026-10-04'
    (OUT/(stem+'.txt')).write_text('\n\n'.join(t+'\n'+'\n\n'.join(p) for t,p in SECTIONS)+'\n',encoding='utf-8')
    with PdfPages(OUT/(stem+'.pdf')) as pdf:
        notes_pages(pdf,SECTIONS,'Đối chiếu report Piper / VITS2 / BanhmiTTS')
    print('Saved Vietnamese report review (PDF/TXT) and raw-manifest comparison evidence.')
