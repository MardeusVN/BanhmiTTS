# Happy path viết nghiên cứu HiFi-MobiNet

Bộ này dùng cùng nội dung cho Claude Code và Codex, trong hai folder viết độc lập.
Nó hỗ trợ tạo bản thảo có bằng chứng và hồ sơ kiểm tra để bạn duyệt.
Không skill nào bảo đảm hết hallucination, bài đạt Q2, được journal nhận, hoặc đạt yêu cầu FPT khi chưa có rubric.

## 1. Quy trình bắt đầu và kết thúc

Với bạn đã có kết quả, bắt đầu ở intake và evidence audit. Chỉ brainstorm những điểm còn chưa rõ.

| Bước | Skill điều phối hoặc chuyên môn | Đầu ra cần có để đi tiếp |
| --- | --- | --- |
| 1. Intake | research-workflow | Danh sách nguồn, phạm vi bài, thông tin thiếu; phân biệt ghi chú với kết quả gốc |
| 2. Brainstorm khi cần | research-workflow + scientific-critical-thinking | Câu hỏi nghiên cứu, contribution dự kiến, giả định và cách giải thích khác |
| 3. Kiểm bằng chứng | evidence-audit | Claim có ID, nguồn và vị trí chính xác, trạng thái xác minh, giới hạn |
| 4. Plan | research-workflow | Outline riêng cho bài, claim dùng trong từng phần, việc phụ thuộc dữ liệu còn thiếu |
| 5. Cook / viết | research-workflow + scientific-writing | Một phần tiếng Anh trong template .tex, citation thật, bảng/hình có nguồn |
| 6. Audit phần vừa viết | evidence-audit + citation-management | Đối chiếu câu thực tế với nguồn; sửa câu sai phạm vi hoặc thiếu bằng chứng |
| 7. Review | peer-review | Các vấn đề về contribution, phương pháp, confounder, thống kê và diễn giải được xử lý |
| 8. Hoàn thiện | venue-templates | Đối chiếu quy định đích, PDF biên dịch và kiểm hình thức, hồ sơ nguồn và review |
| 9. Tác giả duyệt | Bạn và người hướng dẫn | Xác nhận kết quả, kết luận, tác giả, khai báo và gói chuẩn bị nộp |

Thiếu dữ liệu ở một claim thì giữ claim đó ở trạng thái chưa đủ bằng chứng.
Agent vẫn viết các phần không phụ thuộc dữ liệu thiếu.
Nếu review phát hiện sai, quay lại claim hoặc phần liên quan, không khởi động lại toàn bộ bài.
Viết Abstract và Conclusion sau khi nội dung và kết quả đủ ổn định, rồi audit hai phần này lần nữa.

Bạn có thể chạy hai bài song song, mỗi bài một phiên hoặc một công cụ.
Khi đổi công cụ trên cùng bài, checkpoint trước và tránh hai agent sửa cùng một file đồng thời.
Đừng tự động chuyển số liệu hay câu văn từ journal sang luận văn. Khi bạn yêu cầu dùng chung một kết quả, giữ nguồn gốc và phạm vi của kết quả đó.

Kết thúc một phần nghĩa là phần đó được viết, audit và build nếu có thay đổi LaTeX.
Kết thúc cả bài nghĩa là có gói để tác giả duyệt và danh sách vấn đề còn lại rõ ràng.
Chỉ sau khi bạn duyệt mới có thể gọi đó là gói được tác giả chấp thuận. Gửi bài là hành động riêng cần bạn yêu cầu.

## 2. Ba skill bổ sung

Giữ 8 skill K-Dense đã cài, bổ sung 3 skill riêng cho quy trình này:

- `research-workflow`: nhận yêu cầu, chọn bước đang cần, lập plan và thực hiện từng đơn vị viết.
- `research-compact`: lưu trạng thái vào file, lưu fingerprint của nguồn, tiếp tục qua chat mới hoặc công cụ khác.
- `evidence-audit`: kiểm từng claim bằng nguồn, tìm citation không hỗ trợ câu viết và nguồn đã thay đổi.

Ba skill này là bản tùy chỉnh tại dự án, chưa phải thư viện đã được kiểm chứng qua nhiều người dùng.
Các script được kiểm bằng tình huống file thiếu, nguồn thay đổi, sai project và nguồn ghi chú không đủ cho kết quả.
Kiểm script và frontmatter không chứng minh mọi quyết định của AI sẽ đúng. Dùng thử trên một phần nhỏ trước khi giao toàn bài.

Tôi đã khảo sát [strategic-compact của ECC](https://github.com/affaan-m/everything-claude-code/tree/main/skills/strategic-compact).
Nó có hướng dẫn lưu trạng thái trước khi compact ở mốc công việc.
Bản `research-compact` bổ sung trạng thái claim, giới hạn kết luận và fingerprint của nguồn cho việc viết nghiên cứu.
Không cần cài thêm hook hay dịch vụ ngoài để dùng bộ hiện tại.

## 3. Bộ nhớ được lưu ở đâu

Trong folder tổng `AIP491_GD_Essays_Q2_Synthetic`:

```text
research-state/
  journal/
    CURRENT.md          Bối cảnh ngắn để tiếp tục
    FILES.json          Hash các file tại checkpoint
    history/            Checkpoint trước, xuất hiện sau lần lưu tiếp theo
  essay/
    CURRENT.md
    FILES.json
    history/

AIP491_Hifigan_Paper_Journal/
  .agents/skills/        11 skill cho Codex
  .claude/skills/        Cùng 11 skill cho Claude Code
  RESEARCH_PROJECT.json
  work/claim-ledger.json
  work/writing-plan.md
  work/missing-information.md
  work/review.md

AIP491_Hifigan_Paper_Essays/
  ...                   Cấu trúc skill và hồ sơ riêng tương tự
```

Bạn yêu cầu compact nằm ở folder tổng: `research-state/` đáp ứng việc đó.
File hướng dẫn skill là phần ổn định. Bộ nhớ thay đổi trong quá trình viết nằm riêng để không làm lẫn hai bài.

Checkpoint ghi mục tiêu, bước hiện tại, file sửa, quyết định đã chấp thuận, claim đã/chưa kiểm, nguồn thiếu, mâu thuẫn, kết quả build và bước tiếp theo.
Nó dùng đường dẫn và vị trí nguồn thay vì chép toàn bộ nội dung nguồn vào bộ nhớ.
Hash giúp phát hiện file thay đổi; hash không chứng minh nội dung file đúng.
Các nguồn URL cần ngày truy cập và vị trí đoạn trích; script local không kiểm được nội dung URL có đổi hay không.

Lưu checkpoint sau plan, sau phần đã audit, sau review, trước đổi công cụ hoặc mở phiên mới.
Đừng đợi context đầy mới lưu. Nếu chat bị mất trước khi lưu, agent chỉ phục hồi được phần đã ghi trong file.
Claude Code có `/compact` và hướng dẫn tùy chỉnh thông tin cần giữ. Lưu checkpoint trên đĩa trước khi dùng lệnh đó. [Tài liệu Claude Code](https://code.claude.com/docs/en/best-practices)

## 4. Kiểm hallucination như thế nào

Đây là quy trình kiểm bằng chứng, không phải một nút chấm điểm AI.
Một claim được kiểm cần có câu chính xác, vị trí trong manuscript, nguồn gốc và đoạn/bảng/dòng hỗ trợ nó.

| Trạng thái | Ý nghĩa |
| --- | --- |
| SUPPORTED | Bằng chứng hỗ trợ đúng phạm vi câu viết |
| PARTIAL | Chỉ hỗ trợ một phần; phải thu hẹp hoặc viết lại |
| UNSUPPORTED | Chưa tìm thấy bằng chứng đủ hỗ trợ |
| CONTRADICTED | Nguồn đối chiếu mâu thuẫn với claim |
| NOT_CHECKED | Chưa kiểm nguồn |
| STALE | Nguồn hoặc claim thay đổi sau lần kiểm |

Agent đặt câu hỏi kiểm tra trung lập, đọc nguồn để trả lời, sau đó mới so với câu bản thảo.
Cách thiết kế này tham khảo [Chain-of-Verification](https://arxiv.org/abs/2309.11495), vốn báo cáo giảm hallucination trong các thử nghiệm của nghiên cứu.
Kết quả đó không chứng minh mô hình hiện tại sẽ hết sai trong bài TTS của bạn.

Với kết quả thực nghiệm: kiểm dữ liệu gốc, protocol, split, checkpoint/artifact, runtime, phần cứng, cách tính và đơn vị liên quan.
Với citation: kiểm đúng paper, đúng metadata, và đoạn paper có hỗ trợ đúng câu bạn đang viết.
Với novelty: ghi phạm vi tìm kiếm; không biến “chưa tìm thấy” thành “chưa ai làm”.
Với causality: cần ablation phù hợp; so sánh hai hệ thống khác nhiều thành phần chưa xác định tác động riêng của một thành phần.

Riêng HiFi-MobiNet, cần giữ các điểm sau khi audit:

- UTMOSv2 là điểm dự đoán, không phải human MOS.
- Kết quả PyTorch không tự xác nhận tốc độ/chất lượng của ONNX triển khai.
- So sánh MRF/SEQ cần kiểm activation, discriminator và các khác biệt gây confound.
- Intel N150/Raspberry Pi 5 cần log đo trên thiết bị, không suy ra từ tên sản phẩm.
- Claim “flow advances” trong title cần mô tả cơ chế thực tế và bằng chứng tương ứng.
- JSON/CSV đã mất ở đường dẫn WSL hoặc `/tmp` phải được đánh dấu thiếu, không tái dựng số liệu từ trí nhớ của AI.

`check_evidence.py` chỉ kiểm cấu trúc hồ sơ, project, file, hash, loại bằng chứng và thông tin review đã ghi.
Ledger rỗng sẽ báo chưa có claim được review. Nó không được coi là bài đã qua kiểm tra.
Script không kiểm ngữ nghĩa claim, tính đúng của công thức, sự đầy đủ của ledger hay citation trên Internet.
Những việc đó cần agent đọc nguồn và bạn/người hướng dẫn kiểm các kết luận quan trọng.

Dùng công cụ thứ hai để review claim quan trọng trong phiên mới: đưa nguồn gốc và câu hỏi trung lập trước.
Sau đó mới đối chiếu với bản thảo. Hai AI đồng ý với nhau vẫn có thể cùng sai.
Giữ lại cả bất đồng, bằng chứng phản đối và điểm chưa kiểm.

## 5. Dùng ngay với Claude Code và Codex

Mở đúng folder con. Với CLI:

```bash
cd /Users/vananhduy/Documents/Repository_Git_Hub/AIP491_GD_Essays_Q2_Synthetic/AIP491_Hifigan_Paper_Journal
codex --add-dir ../research-state
```

Hoặc mở folder `AIP491_Hifigan_Paper_Essays` rồi chạy `claude --add-dir ../research-state`.
`--add-dir` cho phép công cụ truy cập folder checkpoint chung khi phiên bắt đầu trong folder con.
Bạn có thể đổi vai hai công cụ. Mở phiên mới sau cài đặt để cập nhật danh sách skill.
Claude Code gọi `/research-workflow`, `/evidence-audit`, `/research-compact`.
Codex gọi `$research-workflow`, `$evidence-audit`, `$research-compact`.
Nếu giao diện chưa nhận tên skill, yêu cầu đọc trực tiếp `SKILL.md` trong `.agents/skills/` hoặc `.claude/skills/`.
Các cú pháp Claude được mô tả trong [tài liệu skills](https://code.claude.com/docs/en/skills).

**Bắt đầu:** dùng prompt sau, thêm tên skill theo công cụ:

```text
Dùng research-workflow cho dự án đang mở, phase intake rồi evidence.
Tôi đã có kết quả. Chỉ brainstorm nếu câu hỏi nghiên cứu hoặc contribution còn thiếu rõ ràng.
Đọc sources/INDEX.md và các nguồn liên quan; chưa viết lại toàn bộ manuscript.
Dùng evidence-audit để tạo claim ledger từ nguồn được cung cấp.
Phân biệt ghi chú với bằng chứng gốc. Không suy diễn dữ liệu thiếu.
Lập work/writing-plan.md và hỏi tối đa 5 thông tin ảnh hưởng lớn nhất.
Tiếp tục phần không phụ thuộc câu trả lời, rồi lưu checkpoint.
```

**Cook một phần:**

```text
Dùng research-workflow, phase write, để thực hiện đơn vị tiếp theo trong writing-plan.
Chỉ viết một phần có đủ bằng chứng vào template .tex của dự án này.
Sau khi viết, chạy evidence-audit trên phần vừa đổi, kiểm citation và số liệu.
Build, kiểm PDF nếu có thay đổi LaTeX, cập nhật plan và lưu checkpoint.
Báo claim chưa đủ bằng chứng cùng dữ liệu tôi cần bổ sung.
```

**Trước compact hoặc đổi công cụ:**

```text
Dùng research-compact để lưu checkpoint của bài đang mở.
Giữ quyết định của tác giả, claim đã/chưa kiểm, mâu thuẫn, nguồn thiếu,
giới hạn kết luận, file thay đổi, kết quả build và bước tiếp theo.
Không đổi trạng thái xác minh khi tóm tắt.
```

**Tiếp tục trong chat mới:**

```text
Dùng research-compact ở chế độ resume cho dự án này.
Kiểm fingerprint và đọc CURRENT.md cùng plan/claim ledger liên quan.
Nếu nguồn đổi, kiểm lại các claim bị ảnh hưởng trước khi viết.
Thực hiện đơn vị tiếp theo có đủ bằng chứng, không mở lại toàn bộ lịch sử.
```

**Kết thúc bài:**

```text
Dùng research-workflow, phase audit, review rồi finalize.
Audit toàn bài gồm abstract, captions, tables và conclusions.
Giải quyết claim không có nguồn, review các confounder và kiểm quy định đích hiện hành.
Build và kiểm PDF. Chuẩn bị gói để tôi duyệt, kèm vấn đề còn tồn tại.
Không đánh dấu tôi đã duyệt nếu tôi chưa xác nhận; không tự gửi bài.
```

Các script không gọi LLM, không cần API key và không truy cập mạng:

```bash
python3 .agents/skills/evidence-audit/scripts/check_evidence.py --project-root .
python3 .agents/skills/research-compact/scripts/checkpoint.py verify --project-root .
```

Claude dùng cùng script trong `.claude/skills/`. Hai bản có nội dung giống nhau.
Checker trả mã khác 0 khi nguồn thiếu, trạng thái chưa giải quyết hoặc checkpoint thay đổi.
Đó là tín hiệu cần xử lý, không phải một “hallucination score”.

## 6. Tối ưu token mà giữ độ đúng

- `AGENTS.md`/`CLAUDE.md` giữ routing và quy tắc quan trọng. Chi tiết template/đề tài chuyển sang `docs/WRITING_CONTEXT.md`.
- Mỗi bước chỉ đọc skill và reference cần cho nhiệm vụ. Không đọc cả 11 skill và mọi tài liệu ngay đầu phiên.
- Dùng ID claim, đường dẫn và locator trong checkpoint. Đọc lại bằng chứng gốc khi cần kết luận từ bằng chứng đó.
- Viết từng phần, review phần đổi và claim phụ thuộc. Cuối bài vẫn audit toàn bộ để phát hiện claim bị bỏ sót.
- Giữ nguyên 8 skill K-Dense và lock phiên bản; tối ưu cách chọn và nạp tài liệu để không làm mất điều kiện kiểm tra của skill gốc.
- Đừng cắt token ở dữ liệu gốc, bước tính lại số liệu, đoạn trích hỗ trợ claim và bằng chứng phản đối quan trọng.

Thiết kế routing ngắn và đọc chi tiết theo nhu cầu phù hợp với hướng dẫn [OpenAI về skills và context](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra).
Sau setup: hướng dẫn thường trực của journal giảm từ 972 xuống 301 từ; essay giảm từ 946 xuống 301 từ.
Ba skill mới có entrypoint khoảng 320–405 từ mỗi skill.
Số từ là thước đo kích thước file, không phải số token thực đo hay mức tiết kiệm toàn phiên.

## 7. Bibliography luận văn đã sửa

Luận văn dài dùng `editable.tex` và `chapters/`.
Thêm reference đã xác minh vào `references/references.bib`.
Conference dùng `@inproceedings`; journal dùng `@article`.
Trong chapter, dùng `\parencite{key}`, `\textcite{key}` hoặc `\cite{key}`.
Chương VIII tự in các reference được cite qua BibLaTeX/Biber.

`references/examples.bib` và `examples/citation-demo.tex` là ví dụ riêng, không tự thêm vào bibliography của luận văn.
Ví dụ HiFi-GAN và VITS được đối chiếu với proceedings chính thức; chưa dùng chúng để xác nhận kết quả của HiFi-MobiNet.
Mặc định author-year, sắp alphabet. Cần rubric của trường để quyết định chuẩn citation bắt buộc.
Xem `CITATIONS_VI.md` trong essay để thêm bib và build. Không thêm References heading hoặc danh sách thủ công thứ hai.
