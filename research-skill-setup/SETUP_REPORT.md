# Báo cáo cài đặt bộ skill nghiên cứu HiFi-MobiNet

Ngày cài: 04/10/2026. Phạm vi: chỉ thiết lập công cụ. Chưa audit kết quả, chưa viết manuscript, chưa chạy thực nghiệm, không sửa code.

## 1. Repository và vị trí cài đặt

| Mục | Giá trị |
|---|---|
| Repository root | `C:/Users/duyng/OneDrive/Documents/Repository/FPT-Graduation-Project/BanhmiTTS` (repo git duy nhất trong workspace; thư mục cha không phải repo) |
| Hệ điều hành / shell | Windows 11 (MINGW64/MSYS, Git Bash 5.3.9); Python dùng để kiểm: 3.13.9 (Windows) |
| Skill cho Codex | `.agents/skills/` (thư mục mới) |
| Skill cho Claude Code | `.claude/skills/` (`.claude/` có sẵn nhưng trống) |
| Lock file và hồ sơ setup | `research-skill-setup/` |
| AGENTS.md / CLAUDE.md trước khi cài | Không có, ở repo, thư mục cha và `~/.claude/` |

## 2. Nguồn ZIP và danh sách skill

| Mục | Giá trị |
|---|---|
| File | `FPT-Graduation-Project/hifi-journal-skills.zip` (1.221.583 byte) |
| SHA-256 | `9e11d021deaedd4d95b8d32faeeca63e368c3d68c79dcf29c77a01bb514e2b19`, **khớp** giá trị mong đợi |
| Nội dung | 334 mục, không có đường dẫn tuyệt đối, `..` hay symlink; giải nén có kiểm mọi đích nằm trong thư mục tạm |
| Nguồn upstream | `https://github.com/K-Dense-AI/scientific-agent-skills`, commit `154988403bb5a18e9d3c0ce4e6d5e2e4b184a298` |

| # | Skill | Nguồn / phiên bản | File (Codex = Claude) |
|---:|---|---|---:|
| 1 | research-workflow | Tùy chỉnh tại dự án, v1.0.0 | 2 |
| 2 | evidence-audit | Tùy chỉnh tại dự án, v1.0.0 | 4 |
| 3 | research-compact | Tùy chỉnh tại dự án, v1.0.0 | 4 |
| 4 | scientific-critical-thinking | K-Dense v1.5 | 9 |
| 5 | scientific-writing | K-Dense v2.3 | 31 |
| 6 | literature-review | K-Dense v1.11 | 12 |
| 7 | citation-management | K-Dense v2.3 | 22 |
| 8 | statistical-analysis | K-Dense v2.0 | 7 |
| 9 | scientific-visualization | K-Dense v1.4 | 18 |
| 10 | peer-review | K-Dense v2.4 | 24 |
| 11 | venue-templates | K-Dense v1.6 | 32 |
| | **Tổng** | | **165 mỗi bên, 330 file** |

## 3. Kiểm tra hash và cài đặt: PASS

| Kiểm tra | Kết quả |
|---|---|
| File giải nén so với `BUNDLE_MANIFEST.json` (trước khi chép) | 332/332 khớp; 0 thiếu; 1 file ngoài manifest là `HAPPY_PATH_RESEARCH_SKILLS.md` (tài liệu, ZIP không khóa hash file này) |
| File đã cài so với `BUNDLE_MANIFEST.json` (sau khi chép) | 332/332 khớp |
| File đã cài so với `SKILLS_LOCK.json` + `LOCAL_SKILLS_LOCK.json` | 330/330 khớp, ở cả hai thư mục |
| Đủ 11 `SKILL.md` mỗi thư mục | 22/22 |
| YAML front matter có `name` (trùng tên thư mục) và `description` | 22/22 |
| Đường dẫn `references/`, `scripts/`, `assets/`, `agents/` được nhắc trong `SKILL.md` | Tất cả tồn tại |
| So sánh Codex với Claude | 165 = 165 file; 0 file chỉ có một bên; 0 file khác nội dung |
| Cú pháp Python (`py_compile`, bytecode ghi ra thư mục tạm) | 88/88 file biên dịch được |
| `--help` của `check_evidence.py`, `checkpoint.py` (cả hai bản) | Exit 0; chỉ in usage |

Không có mismatch nào. Không sửa lock hash.

Chi tiết máy đọc được: [install_log.json](install_log.json) (mọi thao tác chép), [VERIFICATION.json](VERIFICATION.json) (kết quả từng phép kiểm).

## 4. File đã thêm hoặc thay đổi

| Đường dẫn | Thao tác |
|---|---|
| `.agents/skills/<11 skill>/` | Thêm 165 file |
| `.claude/skills/<11 skill>/` | Thêm 165 file |
| `research-skill-setup/BUNDLE_MANIFEST.json`, `SKILLS_LOCK.json`, `LOCAL_SKILLS_LOCK.json`, `HAPPY_PATH_RESEARCH_SKILLS.md` | Thêm, chép nguyên từ ZIP |
| `research-skill-setup/install_skills.py`, `verify_skills.py` | Thêm: script cài/kiểm đã dùng, để tái lập |
| `research-skill-setup/install_log.json`, `VERIFICATION.json`, `SETUP_REPORT.md` | Thêm: hồ sơ setup |
| `AGENTS.md`, `CLAUDE.md` (repo root) | **Tạo mới**, vì trước đó không có; chỉ chứa mục ngắn cho công việc journal |

**Backup:** không cần. Không có file đích nào tồn tại trước, nên không file nào bị thay; script chỉ tạo `backup_<thời gian>/` khi có file khác nội dung. Không xóa gì. Không cài global. Không đặt lock file ở repo root. Không sao chép `RESEARCH_PROJECT.json`.

`banhmi_train/export_onnx.py` đang ở trạng thái đã sửa (`M`) từ trước khi setup; quá trình setup không động đến file này.

## 5. Lệnh thực sự đã chạy

| Lệnh (rút gọn) | Kết quả |
|---|---|
| `git -C BanhmiTTS rev-parse --show-toplevel`; `git rev-parse` ở thư mục cha | Root là `BanhmiTTS`; thư mục cha không phải repo |
| `sha256sum hifi-journal-skills.zip` | Khớp hash mong đợi |
| Python `zipfile`: liệt kê mục, kiểm đường dẫn/symlink, `extractall` vào scratchpad sau khi kiểm từng đích | 334 mục, 0 đáng ngờ |
| `python install_skills.py <extract> <repo>` | Bundle verified; thêm 330 file skill + 4 file setup; 0 unchanged; 0 replaced |
| `python verify_skills.py <repo>` | Mọi phép kiểm ở mục 3 đạt |
| `python <script> --help` cho 4 script (2 skill × 2 bên) | Exit 0 |
| `git check-ignore -v .claude/skills/...` | `.gitignore:21:.claude/`, xem mục 7 |
| Quét import (AST) của 88 script + `importlib.util.find_spec` | Xem mục 6 |
| `git status --short` | Mới: `.agents/`, `AGENTS.md`, `CLAUDE.md`, `research-skill-setup/`; không có thay đổi code mới |

Không chạy `check_evidence.py`/`checkpoint.py` trên repo (chưa có `RESEARCH_PROJECT.json` phù hợp). Không cài dependency, không gọi API, không cài LaTeX.

## 6. Dependency thiếu (chưa cài, chưa cần cho setup)

Kiểm trên Python Windows 3.13.9; môi trường WSL (`/home/capstone/env`) chưa kiểm.

| Module | Trạng thái | Skill dùng |
|---|---|---|
| `pypdf` | **Thiếu** | scientific-visualization |
| `scholarly` | **Thiếu** | citation-management (tìm Google Scholar) |
| `requests`, `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `PIL` | Có | citation-management, literature-review, statistical-analysis, scientific-visualization |

Lock file ghi `optional_dependencies_installed: false`. Một số script citation/literature cần mạng hoặc API; LaTeX cần cho build PDF ở `venue-templates`/`scientific-writing`. Chỉ cài khi một bước cụ thể cần đến.

## 7. Điểm cần tác giả quyết định

1. **`.claude/` bị `.gitignore` (dòng 21) bỏ qua.** Skill cho Claude Code vẫn hoạt động trên máy này, nhưng sẽ không được commit; `.agents/skills/` thì có. Nếu muốn track cả bản Claude, có thể thêm ngoại lệ, ví dụ `!.claude/` rồi `.claude/*` và `!.claude/skills/`. Setup chưa sửa `.gitignore`.
2. **License:** 8 skill K-Dense khai báo MIT trong front matter, nhưng ZIP không kèm file LICENSE riêng; 3 skill tùy chỉnh không khai báo license. Nếu sẽ công bố repo, cần bổ sung thông tin license/attribution cho upstream.
3. **Bối cảnh dự án:** `research-workflow`, `evidence-audit`, `research-compact` đọc `RESEARCH_PROJECT.json`, `docs/WRITING_CONTEXT.md`, `work/` của dự án manuscript. Repo implementation chưa có các file này. Cần quyết định repo này đóng vai nguồn bằng chứng được dự án manuscript tham chiếu, hay có `RESEARCH_PROJECT.json` riêng.

## 8. Cách dùng trong phiên tiếp theo

- Mở **phiên mới** để công cụ nạp danh sách skill.
- Claude Code: `/research-workflow`, `/evidence-audit`, `/research-compact`. Codex: `$research-workflow`, `$evidence-audit`, `$research-compact`. Nếu tên skill chưa được nhận, yêu cầu đọc trực tiếp `SKILL.md` trong `.claude/skills/` hoặc `.agents/skills/`.
- Nếu checkpoint chung nằm ngoài repo, thêm thư mục đó khi khởi động, ví dụ `claude --add-dir <đường dẫn research-state>`.
- Chỉ đọc `SKILL.md` và reference cần cho bước đang làm. Quy trình đầy đủ và prompt mẫu: [HAPPY_PATH_RESEARCH_SKILLS.md](HAPPY_PATH_RESEARCH_SKILLS.md).
- Kiểm lại cài đặt bất cứ lúc nào: `python research-skill-setup/verify_skills.py .`

## 9. Hạn chế

- Setup thành công **không** xác minh bất kỳ kết quả nghiên cứu, claim, citation hay số liệu nào.
- Hash khớp chỉ chứng minh file giống bản trong ZIP, không chứng minh nội dung skill đúng hay phù hợp.
- 3 skill tùy chỉnh chưa được kiểm chứng qua nhiều người dùng. `check_evidence.py` chỉ kiểm cấu trúc và truy vết, không đánh giá tính đúng khoa học.
- `--help` và `py_compile` không chạy logic của script; hành vi thực tế chỉ được kiểm khi có `RESEARCH_PROJECT.json` phù hợp.
