<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/app-icon-dark.png">
    <img src="brand/app-icon.png" width="128" alt="video-production-agent app icon">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo/video-production-agent-wordmark-white.svg">
    <img src="brand/logo/video-production-agent-wordmark-black.svg" height="48" alt="video-production-agent">
  </picture>
</p>

<p align="center"><b>Plans, approves, renders and records a production</b></p>

AI Video Production Orchestrator. `kajisho5/ffmpeg-skill` を **Media Processing Engine (Hands)** として使い、本リポジトリは **Production Brain (Orchestrator)** を担当する。

- 仕様: `docs/MASTER_SPEC.md`、開発ルール: `CLAUDE.md`
- ffmpeg-skill 調査と設計レビュー: `docs/ARCHITECTURE_REVIEW.md`
- Project IR: `docs/project-ir.md`、ADR: `docs/decisions.md`

## Phase 1 の範囲（実装済み）

Request → Requirements → Intent → Analysis(probe / silence / loudness) → Inference → Decision → Plan → Project IR → Validation → Execute(cut / loudness / export via ffmpeg-skill) → QA(probe / loudness / check / look) → Report / Provenance。

未実装（設計のみ）: conference パイプライン本体、Web UI、job queue。

依頼文（brief）から requirement を作る（ADR-061、`requirements_extraction`）: `video-agent plan talk.mp4 --brief "60 s vertical, captions, -14 LUFS"` は brief を `--set` と同じ key（`edit.fit=9:16` / `subtitle=true` / `audio.loudness.target_lufs=-14` / `audio.normalize=true`）に読む。読み手は AI provider（Claude provider、またはチャットのモデルが `--brief-requirements answer.json` で答える host provider）、どちらも無ければ決定的な規則（英語と日本語:「縦型」「字幕」「-14LUFS」など。範囲は `agent/brief.py` と ADR-061）。許可される key は `--set` を検証するコードから導かれ、未知の key・不正な値は理由付きで拒否、key の無いもの（「60秒」のような長さ）は適用せず理由を表示する。明示の `--set` が常に勝つ。AI が読んだ key は AI_GENERATED として記録され、それに基づく変更は CONFIRM になる。解析せずに読みだけ見るなら `video-agent brief "縦型で字幕つき、-14LUFS"`。

素材なしの制作（ADR-150〜153、ロードマップ step 18・19）: 入力ファイルを渡さない `plan` は、文字だけの PV・オープニング・ループ素材の計画になる。`video-agent plan --request "ネオンで、120BPM、15秒、縦型" --copy lines.txt [--music bgm.wav]` は、依頼文を motion の型付きスロット（`motion.style` / `motion.duration` / `motion.bpm` / `aspect` / `loop` / `alpha`。`brand.kit` と `font` はファイルなので `--set` だけ）に読み、各値を描画側の contract が公開する値（スタイル名は hyperframes-skill の style テンプレートと remotion-ffmpeg-skill の `--style` の enum、縦型は 9:16 の 1080x1920、正方形は 1:1）に照らして検査し、CONFIRM の 1 工程（`video.blank_scene`）にする。hyperframes-skill が style テンプレートをコピー（`--copy` は 1 行 1 カードの .txt か title[,subtitle] の .csv）と長さに合わせて伸ばし、拍に揃えて描き、h264（alpha なら ProRes 4444）で書き出す。`--set remotion.comp=Captioned|Titled remotion.project=<dir>` を渡すと remotion-ffmpeg-skill の `pipeline --blank` が描く。render は書き出したファイルを agent 自身で probe し、計画の大きさ・長さ・codec・alpha・音と照らす。長さ・スタイル・コピーが無い、知らないスタイル、ファイルの要るキットやフォントは質問として返し（終了コード 4）、推測しない。`video-agent brief --blank "…"` で読みだけ見られる。

AI（Claude）: `pip install -e '.[ai]'` の上で `VIDEO_AGENT_AI_PROVIDER=anthropic`（資格情報は `ANTHROPIC_API_KEY` か `ant auth login`。モデルは `VIDEO_AGENT_AI_MODEL`、既定 `claude-opus-5-5`）。映像の画像は既定では送らない。`review`（カット点の自己レビュー）で書き出したフレームも見せたいときだけ `VIDEO_AGENT_AI_IMAGES=1` を設定する（ADR-186。フレームは Claude API に送信される）。AI は計測結果と依頼文から制作の推薦を出すだけで、引用の無い推薦は捨てられ、実行の可否は policy と検証が決める（ADR-018 / ADR-049）。未設定なら完全に決定的なパイプラインのまま動く。

チャットの Claude を脳にする（API キー不要、ADR-050）: Claude Code / Claude Desktop など、いま話しているチャットのモデルが推薦を出す。手順は2段で、`plan --ai-brief` が AI に渡す材料（計測結果・引用可能な id・許可された intent・依頼文・規則）を出し、チャットのモデルがそれを読んで JSON で答え、`revise <project> --ai-recommendations answer.json --ai-model claude-code` がその答えを ADR-049 と同じ検証に通して新版にする（受理・却下の内訳を表示）。

- Claude Code: OS の installer が `SKILL.md` を `~/.claude/skills/video-agent` にリンクするので、「この動画を YouTube 用にして」と頼めば上の2段を CLI で回す。MCP で使うなら `claude mcp add video-agent -- video-agent-mcp --workspace ~/video-agent-work`。
- Claude Desktop: `claude_desktop_config.json` に MCP server を追加（`video-agent-mcp` は `pip install -e .` で入る。パスは `which video-agent-mcp` の絶対パス）:

```json
{"mcpServers": {"video-agent": {"command": "/abs/path/to/video-agent-mcp", "args": ["--workspace", "/abs/path/to/video-agent-work"],
  "env": {"VIDEO_AGENT_FFMPEG_SKILL_DIR": "/abs/path/to/ffmpeg-skill"}}}}
```

  tools: `doctor` `skills` `plan`（既定で ai_brief 付き）`revise`（`ai_recommendations` を直接渡す）`validate` `explain` `diff` `approve` `reject` `render` `check` `artifacts`。各 tool は `video-agent --json <command>` を子プロセスで実行するだけ。引数の値は option として読まれない（option は `--flag=value`、入力・project・出力・依頼文は `--` の後ろ。ADR-069）。AI と host brief に渡す計測結果の path は basename だけ。承認は `approve` を別に呼ぶ必要があり、`render` に一括承認は無い。
- MCP の権限（ADR-125）: tool の呼び出しはそれぞれ権限クラスを持ち、有効なクラスだけが走る。既定は `read`（解析・説明・検証・dry run）と `write`（workspace の中に新しい plan を書く、自分の plan に版や承認を足す）。`destructive`（既存ファイルの上書き・削除。例: 同じ入力と profile で `plan` し直すと既存の plan を置き換える、既存の transcript-edit ファイルへの `transcript_edit`）と `publish`（外向き: upload・公開、許可された root の外への書き込み（例: カードの offload を workspace の外のドライブへ）、有料 API の消費（`VIDEO_AGENT_AI_PROVIDER=anthropic` のとき `ai_brief` 無しの `plan` や `ai_recommendations` 無しの `revise`））は明示しないと無効。無効な呼び出しは何もせず、有効にする設定（`--scopes ...`）を書いた構造化エラーを返す。`destructive` / `publish` は有効にしても2段階: 1回目は何を上書き・削除・コピー・消費するかの preview と `confirm_token` を返し、ユーザーが同意した後に同じ引数＋`confirm_token` で呼ぶと実行される。token は1回限り・既定 300 秒で失効・その preview（引数と対象ファイルの中身）に束縛され、別の呼び出しやその後に変わったファイルには使えない。書き込む path（project.json、新しい plan）は symlink と `..` を解決した上で workspace（と `--allow-root` で足した root）の中でなければ拒否する。
  - 設定は CLI > 環境変数 > 設定ファイル > 既定 の順: `--scopes read,write,destructive`（`VIDEO_AGENT_MCP_SCOPES`、`all` で全部）、`--allow-root /abs/dir`（繰り返し可、`VIDEO_AGENT_MCP_ROOTS` は OS の path 区切り）、`--confirm-ttl 120`（`VIDEO_AGENT_MCP_CONFIRM_TTL`、1-3600 秒）、`--config mcp.json`（`VIDEO_AGENT_MCP_CONFIG`。中身は `{"scopes": ["read", "write", "destructive"], "allowed_roots": ["/abs/path/to/projects"], "confirm_ttl_s": 300}`）。
  - Claude Code で上書きも許す: `claude mcp add video-agent -- video-agent-mcp --workspace ~/video-agent-work --scopes read,write,destructive`。読むだけの server: `--scopes read`。
  - Claude Desktop でカードの offload 先（外付けドライブ）を root に足す場合と、publish を有効にする場合:

```json
{"mcpServers": {"video-agent": {"command": "/abs/path/to/video-agent-mcp",
  "args": ["--workspace", "/abs/path/to/video-agent-work", "--allow-root", "/Volumes/Backup"],
  "env": {"VIDEO_AGENT_FFMPEG_SKILL_DIR": "/abs/path/to/ffmpeg-skill", "VIDEO_AGENT_MCP_SCOPES": "read,write,destructive,publish"}}}}
```

  - `tools/list` は各 tool の権限クラスを説明文と `annotations`（`readOnlyHint` / `destructiveHint` / `openWorldHint`）に出し、この server で無効なクラスも書く。publish-skill への upload は従来どおり MCP の tool ではなく、人が打つ `video-agent publish --confirm` だけ（ADR-087）。
- スマホ / Web の Claude アプリ: ローカルの MCP server（stdio）は動かせない。動画ファイルと ffmpeg があるマシンで Claude Code か Claude Desktop を使う。

## セットアップ

```bash
pip install -e .
# ffmpeg-skill を用意（どちらか）
npx ffmpeg-skill                       # ~/.claude/skills/ffmpeg-skill — first Reference Skill（外部 OSS）
git clone https://github.com/kajisho5/media-analysis-skill ../media-analysis-skill   # 観測 Skill（VIDEO_AGENT_MEDIA_ANALYSIS_DIR で指定、任意）
git clone https://github.com/kajisho5/transcription-skill ../transcription-skill     # 認識 Skill（VIDEO_AGENT_TRANSCRIPTION_DIR で指定、任意。engine は pip install "transcription-skill[faster-whisper]"）
git clone --branch claude/video-editing-skill-sd9vgt https://github.com/kajisho5/video-editing-skill ../video-editing-skill   # 編集 Skill（VIDEO_AGENT_VIDEO_EDITING_DIR で指定、任意。PR #1 マージ後は main）
git clone https://github.com/kajisho5/audio-production-skill ../audio-production-skill   # 音声制作 Skill（VIDEO_AGENT_AUDIO_PRODUCTION_DIR で指定、任意。ffmpeg-skill 0.9.1 以上が必要）
export VIDEO_AGENT_FFMPEG_SKILL_DIR=/path/to/ffmpeg-skill
export VIDEO_AGENT_WORKSPACE=./video-agent-work   # 省略可
video-agent doctor
```

Skill の探し方（ADR-069）: 各 Skill は ①`--*-dir` などの明示 ②`VIDEO_AGENT_*_DIR` 環境変数 ③`~/.claude/skills/<name>` ④この agent 自身の source checkout（`src/video_agent` の上に `pyproject.toml` か `.git` がある時だけ）の隣の `<name>` ⑤（CLI 型の Skill は）PATH 上のコマンド、の順で探す。①②が与えられていてそこに無ければ MISSING で、推測には進まない。**カレントディレクトリは見ない**: 以前の `./vendor/<name>` と `../<name>`（作業ディレクトリ基準）は廃止した。展開した素材フォルダなど信頼できない場所で `video-agent doctor` を始めても、そこに置かれたコードは実行されない。上の `git clone ... ../<name>` は agent の checkout の隣なので、どのディレクトリから起動しても見つかる。wheel で入れた agent は ④ が無いので、環境変数か `~/.claude/skills` で指す。Skill の子プロセスには AI provider の資格情報（`ANTHROPIC_*` / `OPENAI_*`）を渡さない。

## 使い方

```bash
video-agent skills                                      # Skill package（ffmpeg-skill / media-analysis / transcription）と production skill の状態、選択された tool
video-agent transcribe input.mp4 --language ja --offline   # transcription-skill で認識 → transcript Observation + SpeechEvent（認識まで。話者・字幕・編集は判断しない）
video-agent plan input.mp4 --profile youtube --kind transcript --language ja   # transcript / SPEECH → speech inference → 発話間の長い無音を削除候補（CONFIRM）として plan に載せる
video-agent plan film.mp4 --kind crop_rectangle            # 黒帯（レターボックス / ピラーボックス）を測り、安定した矩形なら video.crop を CONFIRM で提案（承認するまで切らない、ADR-060）
video-agent explain <ir.json> --step step_trim_<asset>   # decision → inference → SpeechEvent / silence event → observation の証拠 chain
video-agent context <ir.json> --at 10                    # その時刻の Production Context（同時に成立している Event 種別と参照）
video-agent explain <ir.json> --context <ctx_id>         # context → tracks → events → observations、それに乗る inference / decision
video-agent explain <ir.json> --observation <obs_id | tr_id>   # observation → skill → tool → engine → model → transcript → asset → events
video-agent analyze input.mp4
video-agent plan input.mp4 --profile youtube            # → <workspace>/plans/input.youtube.project.json
video-agent plan input.mp4 --profile conference --set audio.loudness.target_lufs=-18
video-agent validate <workspace>/plans/input.youtube.project.json
video-agent render <workspace>/plans/input.youtube.project.json --dry-run
video-agent render <workspace>/plans/input.youtube.project.json            # CONFIRM が残れば WAITING_FOR_APPROVAL (exit 4)
video-agent render <workspace>/plans/input.youtube.project.json --approve all
video-agent preflight <workspace>/plans/input.youtube.project.json   # 書き出し前の点検 (出力先・空き容量・形式と platform の上限・入力の変化・フォント・tool)。何も encode しない。render も自動で実行し、error があれば止まる (--skip-preflight で続行、run に記録)
video-agent render <workspace>/plans/input.youtube.project.json --resume last   # 途中失敗後: 完了済み操作を再利用
video-agent plan allday.mp4 --profile youtube --chunk-seconds 600   # 長尺（30 分以上は既定で 600 s）: 書き出しを frame 単位の区間ごとに行い stream copy でつなぐ（ADR-135）。--chunk-seconds 0 で一括
video-agent render <plan> --resume last   # 止まった render は最初の未完了区間から再開（<job>/chunks.json に区間ごとの状態）
video-agent follow /Volumes/REC/room-a.mkv --profile youtube --interval 10 --settle 30 --deadline-after 30m   # 収録中のファイル（MKV / MPEG-TS / fragmented MP4）を media-analysis-skill follow で追い、完了（--final / --complete-marker / settle）を検出したら plan する。締め切りは完了検出時刻から（ADR-136）。--render で続けて render
video-agent reject  <project> --decision <id> --reason "..."       # 却下（理由必須）→ render は BLOCKED
video-agent revise  <project> [--set audio.loudness.target_lufs=-16]  # Plan v2 を生成（v1 は .v1.json に保存）、PlanDiff を表示
video-agent approve <project> --decision all                       # v2 を承認して render 可能に
video-agent diff    <project>                                      # 前版との PlanDiff
video-agent explain <workspace>/plans/input.youtube.project.json [--decision <id>]
video-agent rename preview /Volumes/SSD1/ev/CAM_B --event ConfName --room "Room A" --camera CamB --evidence ./diarization   # 取り込んだ素材の新しい名前と各項目の根拠（何も変えない、ADR-129）
video-agent rename apply   /Volumes/SSD1/ev/CAM_B --event ConfName --room "Room A" --camera CamB --evidence ./diarization --plan-id <id> --yes   # 確認した計画だけを実行（ingest-skill rename、manifest と ASC MHL も追従）
video-agent rename undo    /Volumes/SSD1/ev/CAM_B --yes   # 元の名前に戻す
video-agent check output.mp4 --platform youtube
video-agent plan /Volumes/CARD_A --set ingest.dest=/Volumes/SSD1/Footage --set ingest.dest=/Volumes/SSD2/Footage --set ingest.project=2026-10-30_event   # カードの offload の plan（何も書かない、ADR-066）
video-agent approve <workspace>/plans/CARD_A.offload.project.json --decision <id>   # 常に CONFIRM。承認するまでコピーしない
video-agent render  <workspace>/plans/CARD_A.offload.project.json                   # ingest-skill が全 destination にコピーして read-back。コピーの clip が asset になる
```

カードの取り込み（ADR-066、ingest-skill）: カード / レコーダーのフォルダを入力にすると offload の plan になる。コピー先は `ingest.dest` で必ず明示し（マウントされた既存のディレクトリだけ。複数は `--set` を繰り返すか JSON list / カンマ区切り）、`ingest.project` / `ingest.hash=sha256|xxh64` / `ingest.name_by=folder|reel` / `ingest.reel` を任意で足す。plan は ingest-skill の `offload --dry-run` と `inventory` だけを呼び（何も書かない）、decision `ingest.offload` は常に CONFIRM。承認後の render が `ingest offload ... --json` を 1 回だけ実行し（自動の再実行は無い）、全 destination の manifest を確かめたうえで、最初の destination のコピーの inventory（収録ごとの clip、分割収録の member の順、reel / card id、hash、カメラの sidecar）を新しい asset と OBSERVED の `ingest_clip` observation（各 destination の manifest と ASC MHL generation、ingest-skill の version、job）にし、agent 自身の解析（probe / silence / loudness）をコピーに走らせる。失敗は ingest-skill の code のまま、agent の kind（CONFLICT / PARTIAL / COPY_FAILED / HISTORY_DAMAGED / SOURCE_CHANGED / ENGINE_MISSING / INVALID_REQUEST …）と destination ごとの内訳付きで報告する。ingest-skill が無ければ step は BLOCKED で handoff が ingest-skill とインストール方法を名指しする。

声の整音（ADR-073、voice-enhance-skill）: audio production path（`audio.production=true`）で `--set voice.isolate=true`（DeepFilterNet3 で声だけを残す。入力は 48 kHz）、`voice.dereverb=true`（WPE で残響を除く）、`voice.bleed_reduce=true`（`audio.mix=true` の各入力を 1 本のマイクとしてマイク被りを減らす）を明示した時だけ計画する。各入力の cut（と filler 除去）の後、audio-production の全工程の前に bleed 低減 → 残響除去 → 声の分離の順で走る。三つとも voice-enhance-skill で EXPERIMENTAL なので常に CONFIRM。engine が無い・48 kHz でない isolate は Skill 自身の code（`ENGINE_UNAVAILABLE` / `MODEL_NOT_FOUND` と install 行、`FFMPEG_SKILL_UNAVAILABLE`）で BLOCK し、何も download しない。voice-enhance-skill が無ければ handoff が名指しする（`VIDEO_AGENT_VOICE_ENHANCE_DIR` で checkout を指す）。

顔のぼかし（ADR-090、detection-skill）: `--set edit.redact_faces=true` で、detection-skill が 0.5 秒ごとに抜いた frame の顔（YuNet）を時間方向につないだ矩形（`detection faces` → `detection tracks`）を analysis kind `face_tracks` として測り、各矩形をその矩形が測られた時間だけぼかす `video.redact_faces` を CONFIRM で提案する（明示の要求でも profile でも AUTO にならない: 出力の絵を取り消せない形で変え、検出器は顔を見落とす）。承認後は区間ごとに ffmpeg-skill の `cut`（frame 精度）→ 矩形ごとに `redact` → `broll` で元の時間位置に戻す（元の尺と音はそのまま）。trim などの時間を変える処理はその後。`edit.redact_faces.mode=blur|pixelate`、`.blur_strength` / `.block_size`、`.every`（秒、既定 0.5）、`.min_score`、`.window`（track を何秒ごとの矩形に分けるか）。顔が見つからなければ何もせず理由を残し、detection-skill（と YuNet のモデルファイル）が無ければ測定を handoff する。誰の顔かは決して特定しない。公開前に出力を人が確認すること。

スライドの切り替わり（ADR-091、slide-sync-skill）: `--set slides.detect=true`（`slides.threshold` / `slides.min_dwell` は slide-sync の detect の値）で、録画の中で絵が一定時間止まった区間を 1 枚のスライドとして測った timeline を analysis kind `slide_timeline`（OBSERVED）と SlideEvent にする。`slides.deck=<deck.pdf|pptx|key|odp>`（`--set` のみ。pptx / key / odp は LibreOffice が要る）を足すと、deck を slide-sync の `import` でページ画像にし、`match` で各スライドに映っているページを確かめる（確信が無ければページは null と理由のまま。前後や deck の順から埋めない）。測定だけで、章立てや挿入はまだ計画しない。slide-sync-skill が無ければ測定を handoff する。

動画と一緒に渡す文書の検証（ADR-095、artifacts-skill）: `--set document.verify=<台本・レポート・スライドなど>`（+ `document.verify.preset=<print-a4|print-letter|slides-16x9|spreadsheet-no-cached-errors|web-no-external>`）で、artifacts-skill の verify が文書を読み取りだけで構造検査する（"TODO" / "Lorem ipsum" / "Click to add title" などの消し忘れを禁じる policy 付き）。承認は不要（何も書かない）。FAIL の検査があれば QA が FAIL になり job は REVIEW で終わる。plan の後に文書が変わっていれば FAIL（別の文書を検査したことになるため）。字幕ファイル（.srt / .vtt / .ass）は subtitle-skill / qc-skill の担当なので受けない。

計測連動モーショングラフィックス（ADR-093、remotion-ffmpeg-skill）: `--set remotion.comp=<Captioned|PeakPulse|Titled|BeatMontage|Karaoke|Pip> remotion.project=<init.py で作った Remotion プロジェクト>`（+ `remotion.captions` / `.options` / `.font_file`、`.beats` / `.conform` / `.fast`）で、編集の後・仕上げの前の絵に remotion-ffmpeg-skill の pipeline（ffmpeg-skill で測って Remotion で描き、timeline と照合）で 1 つの composition を重ねる。必ず承認待ち。尺を変える Jumpcut / Highlights と、画角を変える aspect / width / fit は受けない（後の手順が計画した尺と画角を前提にするため）。プロジェクトの `npm install` が済んでいなければ BLOCK（agent はインストールしない）。Remotion のライセンス（4 人以上の会社は有償）に注意。強調キャプション（ADR-171、remotion-ffmpeg-skill 0.21.0）: `remotion.comp=Emphasis remotion.words=transcript remotion.emphasis_auto=numbers,names`（または `remotion.emphasis=["300", ...]`、`remotion.words=<単語時刻の JSON>`）で、字幕の数字・固有名詞を話した時刻に強調して描く。`edit.youtube_pass`（YouTube風の編集）は `remotion.project` を渡すとこれを計画に載せる（渡さなければ「要 remotion.project」と理由付きで未計画）。効果音（ADR-177）は「効果音」と頼み、`edit.youtube_pass.sfx_library=<sound-design のライブラリ（`library-import --kind sfx --tags pop`、カット用は whoosh）>` を渡したときだけ計画する: sound-design-skill `sfx-cues` の cue sheet（計画のカット点と、文字起こしの数字の語の時刻に置く）→ audio-production `MIX_AT`（1 回 7 個まで、超えたら順に重ねる）→ 絵の下に戻す（`audio_mux`）。必ず承認待ち（ライセンスは申告のまま記録するだけ）。話者へのズーム（ADR-179 / ADR-180）は detection-skill の faces が動くときに計画する: 計画のカット点で区切った区間の 1 つおき（`edit.youtube_pass.punch_in.every`、既定 2）を、そこで測った顔の箱へ `edit.youtube_pass.punch_in.scale`（既定 1.25）で寄る（video-editing の `PUNCH_IN` を範囲ごとに 1 回、必ず承認待ち）。切れ目のない動画（確定した間が無い）は区間が 1 つなので寄らない。1 つの標本に顔が 2 つ映る区間は、どちらが話すかを測っていないので寄らず、決定に理由を書く。`edit.youtube_pass.punch_in=false` で切る。自分で 1 か所だけ寄るのは従来どおり `edit.punch_in`。

BGM（ADR-092、sound-design-skill → audio-production MIX）: audio path（`audio.production=true` と `audio.mix=true`）で `--set bgm.library=<sound-design のライブラリ>`（利用者がライセンス付きで `sound-design library-import` したファイルから選び、mix の長さに合わせて切る / ループする。エンジン不要）か `bgm.prompt="..."`（ACE-Step 1.5 で生成。利用者がエンジンを入れた時だけ）を足すと、sound-design-skill が mix の長さ（最初の入力の長さ）の BGM を作り、audio-production の MIX がそれを最後の入力（`bgm`）として重ねる。音量は `audio.mix.levels`、ダッキングは `audio.mix.duck.input=<bgm の番号>` + `.amount_db`。`bgm.tags` / `bgm.mood` / `bgm.file` / `bgm.crossfade` / `bgm.seed`。BGM の decision は必ず承認待ち（ライセンスは申告のまま、生成した曲は既存曲との類似を調べていない）。sound-design-skill が無い、または生成エンジンが無ければ step は BLOCKED で handoff する。効果音はまだ配線しない。

マイクトラック（ADR-134、audio-production AUTOMIX / MIX_TRACKS、transcription-skill microphones）: 1 本のクリップに付いたマイク（別ファイル、またはクリップの音声の 1 チャンネル）を `--set audio.microphones='[{"name": "Chair", "channel": 0, "pinned": true}, {"name": "Smith", "path": "smith.wav"}, {"name": "通訳", "role": "interp", "language": "jpn", "channel": 3}]'` で宣言する（role は floor / presenter / interp、ほかに speaker / weight_db / gain_db / pan / clip）。Project IR ではクリップの asset に `microphones` として残る。`audio.automix=true`（またはプリセット名 `panel` / `interview`）で、各マイクをクリップのサンプルレートの mono WAV にし（ffmpeg-skill `audio --channel`、3.7.0 以上）、floor / presenter のマイクを audio-production の AUTOMIX（ゲイン共有）で混ぜ、そのミックスを絵の下に入れてから他の編集をする。AUTOMIX の `window_ms` と `max_gain_rate_db_per_s` には Skill 側の既定がないので、agent の値はプロファイルの `automix_presets`（generic.json）に明示値で持ち、計画に PROFILE の requirement として記録する（`audio.automix.window_ms` などで上書き）。`audio.language_tracks=true` で、floor を 1 トラック、各通訳言語を floor（`audio.language_tracks.floor_gain_db`、プリセットは -15 dB）の上に通訳を重ねた 1 トラックとして、言語タグ付きの MKV を本編の横に書く（MIX_TRACKS。絵の trim と同じ範囲で切る）。transcript を測る計画では、マイクのあるクリップはマイクごとに書き起こし（transcription/microphones）、話者はマイクの名前（エンティティメモリに人がいればその綴り）。誰かの発話にかぶった語は `overlapping_segments` に残り、decision `speech.microphones` に記録される。依頼文・brief の「自動ミックス」「パネルの音を整えて」「通訳トラック付きで」「同時通訳」「automix」「interpreter tracks」も、マイクが宣言されていればこの経路を選ぶ。

オーバーレイ画像の下ごしらえ（ADR-077、imagemagick-skill）: `edit.overlay=logo.png` に `--set edit.overlay.prepare.width=320 edit.overlay.prepare.height=180`（両方必須、px）を足すと、video-editing が合成する前に imagemagick-skill の `resize` がその枠に合わせた新しい PNG を作る（`edit.overlay.prepare.mode=fit|fill|exact`、省略時は contract の既定 fit を記録）。`edit.overlay.prepare.pad=none|<色名>|#RRGGBB(AA)`（+ `.gravity`）で fit の結果をちょうど width x height の canvas に `pad` し、`edit.overlay.prepare.strip=true` で最初に GPS / EXIF を `strip`（EXIF の向きは画素に焼き込む）。順序は strip → resize → pad → overlay で、plan step は `image_strip` / `image_prepare`（`imagemagick-skill/resize`）/ `image_pad`、承認は overlay の decision と同じ。語彙（名前・型・enum・既定）は pin した imagemagick-skill contract（`tools/imagemagick/contract_0.8.1.json`）から読み、利用者の画像は書き換えない。`edit.overlay.prepare.*` が無い plan は今までと同じ。imagemagick-skill が無ければ step は BLOCKED で handoff が imagemagick-skill と `npx imagemagick-skill` を名指しする（`VIDEO_AGENT_IMAGEMAGICK_DIR` で checkout を指す。ImageMagick 本体は利用者が入れる）。

吹替（ADR-085、dubbing-skill）: `--set dub.cues=en.srt dub.lang=en`（翻訳済みの cue は利用者が用意する。agent も dubbing-skill も訳さない）で、edits の後の絵の台詞を dubbing-skill の DUB が置き換える（元の音を下げてその上に話す、絵は stream copy）。`dub.engine` / `dub.voice` / `dub.duck` / `dub.voice_gain` / `dub.max_overrun` / `dub.on_unfit` / `dub.source_cues`。実在の人の声を使うなら `dub.reference=voice.wav dub.consent=consent.json`（同意記録 `dubbing/consent@1` は利用者が用意し、agent は作らない。片方だけは拒否）。常に確認が要り（EXPERIMENTAL）、`CONSENT_REQUIRED` は再試行しない。engine が求めるクレジットは ProductionReceipt の `obligations.credit` と report.md に載る。

動くオーバーレイ（ADR-114、hyperframes-skill → motion-graphics-skill `rendered_layer`）: `--set motion.layer=hyperframes hyperframes.template=lower-third hyperframes.values='{"name": "Ada Lovelace", "duration": 8}'`（または `hyperframes.request=<scene request .json>`）を明示した時だけ、hyperframes-skill が template → scene → render で ProRes 4444（alpha 付き）の clip を描き、motion-graphics-skill の `rendered_layer` がそれを置く。`hyperframes.segments=0.5,7,0.5`（IN,LOOP,OUT 秒。template の duration と合計が一致すること。scene request なら `true` でその segments）で `render --segments` になり、element の `in_duration` / `out_duration` / `loop` は hyperframes-skill の segments から決まる（手で指定すると拒否）。位置などは従来の `motion.layer.position` / `.start` / `.end` など。描画は確認が要る（CONFIRM）。hyperframes-skill が無い、または doctor が Node / headless Chromium の不足を言う時は、その理由を書いて BLOCK し、step は handoff になる。

3D レンダ（ADR-080、blender-skill）: agent は実行しない handoff だが、`--set job.render_3d=true job.render_3d.model=robot.glb job.render_3d.preset=1080p job.render_3d.transparent=true` のように引数を付けると、pin した Skill の contract（blender-skill 0.32.0）で analysis 前に検査し、handoff の `contract` に tool（`blender-skill/render`）・引数・不足・出力の行き先（ffmpeg-skill/overlay）を出す。plan は BLOCKED のまま。HTML シーン（hyperframes-skill の `html_scene_render`）は ADR-153 で handoff をやめ、素材なしの制作（下）の adapter になった。

話者の区切り（ADR-086、diarization-skill）: `--set speakers.diarize=true`（+ 分かっていれば `speakers.num_speakers=2`、または `speakers.min_speakers` / `speakers.max_speakers`、別の音声 track は `speakers.audio_stream`）を明示した時だけ、音声のある各入力に diarization-skill の `diarize` を計測として走らせる。結果は匿名の話者 turn（`SPEAKER_00` …、名前ではない）で、`speaker_turns` の Observation（OBSERVED、engine / model / revision / CC-BY-4.0 の attribution 付き）と timeline の SpeakerEvent になる。何も決めず、編集も変えない。pyannote.audio・torch・gated な pipeline directory（`DIARIZATION_PIPELINE_DIR`）が揃わず DIARIZE が ready でない（diarization-skill の doctor による）か、diarization-skill が無ければ、計測は走らず plan は BLOCKED で handoff が diarization-skill と install を名指しする（`VIDEO_AGENT_DIARIZATION_DIR` で checkout を指す）。計測が失敗すれば Skill 自身の code で BLOCK。

公開（ADR-087、publish-skill）: QC gate（`--set qc=true`）と一緒に `--set publish.platform=youtube publish.title=… publish.privacy=unlisted`（`publish.description` / `publish.tags` / `publish.thumbnail=true` / `publish.captions=true` は platform が取る時だけ。platform は publish-skill の contract に uploader があるもの）。計画は常に確認が要り、render は QC 後に publish-skill の offline の plan と dry run だけを行って確認トークンを report に出す（何も upload しない）。upload は `video-agent deliver <artifact>` の後に人が `video-agent publish <artifact> --confirm <token>` を 1 回打つ。agent は upload を再試行しない。

サムネイル（ADR-088）: `thumbnail.text` に加えて `thumbnail.color`（#RRGGBB）、`thumbnail.text2` .. `thumbnail.text4`（それぞれ `.position` / `.font_size` / `.color`）、ロゴ `thumbnail.logo=logo.png`（`.logo.position` 四隅、`.logo.width` px、`.logo.margin`、`.logo.opacity`。縦横比はファイルから読む）。どれかがあれば thumbnail-skill の ThumbnailDocument として 1 枚に描く。

NLE への受け渡し（ADR-089、nle-bridge-skill）: `--set delivery.timeline=otio delivery.nle=export`（または `conform`、`delivery.nle.formats=otio,fcp7,edl,srt`、conform は既定で zip）。実行する project IR をそのまま nle-bridge に渡し、Premiere / Resolve 用の OTIO / FCP7 XML / EDL / SRT（conform なら relink manifest と zip）を artifacts の下に書く。運べないものは warning で残る。editor が返した timeline（OTIO / FCP7 XML / EDL）は `video-agent revise <project> --editor-timeline back.xml` で読み戻す（ADR-098）: nle-bridge `diff --timeline-out` の結果を観測にし、cut を変えた source ごとに CONFIRM の `timeline.editor_cut` を持つ次の版を作る。承認して render すると editor の cut になる。marker の変更は REVIEW、2 本目の picture track・title・新しい媒体・speed の変更・source の並べ替えは理由を付けて拒否する。

Batch selects（ADR-124、Velisa ADR-033）: `video-agent selects <フォルダ | クリップ…>`（MCP `selects`）は 1〜50 本のクリップの全ショットを Skill に測らせ（media-analysis-skill: カット点・ぼけ・露出・手ぶれ・無音・発話、qc-skill: 黒味・静止）、規則 `selects@1` で各ショットを残すか外すかを理由付きで一覧にし、合計の長さを出す。何もレンダリングしない。ユーザーが了承したら `video-agent plan <クリップ…> --set edit.selects=<ファイル>` で CONFIRM の `selects.keep` を作り、承認後に既存の trim + `video.concat` で書き出す。`--max-duration`（点数の高い順に入るだけ、並びはソース順）、`--min-score`、`--max-blur`、`--max-jitter`、`--reject-dead-air`（既定では無音は印を付けるだけ）。

話者 id を字幕と編集まで（ADR-096、roadmap step 8）: `speakers.diarize=true` に `speakers.assign=true` を足すと、transcript も計測し、各入力の計測済み turn を transcription-skill の transcribe に `speaker_turns` として渡す（認識の後に diarization-skill と同じ ASSIGN 規則で合成、Skill の cache には入らない）。transcript の segment は匿名の id（`SPEAKER_00` …）を持ち、合成の記録 `speaker_assignment` が付く。そこから SpeechEvent、字幕の cue（subtitle-skill が "SPEAKER_00: …" と書く）、テイク選択の pick（`speakers`）が id を持つ。`speakers.assign` が無ければ従来どおり speaker_id は null のまま（認識だけで話者を決めることはない）。

終了コード: 0 完了 / 2 検証エラー / 3 BLOCKED / 4 承認待ち / 5 QA FAIL (REVIEW) / 130 中断 (CANCELLED) / 1 その他。revise: 5 = 新版なし。

video-editing-skill 連携（agent → video-editing CLI（contract / stdin request / `--workspace` `--allowed-input`）→ ffmpeg-skill → FFmpeg。agent は command / argv / filter を作らず、Skill の response（sha256 / timeline / OBSERVED probe / commands）を Artifact・provenance に記録する。silence_cleanup の候補 `video-editing/cut` は宣言順 2 番目、両方利用可能なら従来通り ffmpeg-skill/cut）: ADR-028 / MASTER_SPEC「video-editing-skill integration」。編集操作 concat / speed / resize / fit / fill / overlay、明示の trim（`edit.trim=2-10`）と rotate（`edit.rotate=90`、ADR-062）、静止画（タイトルカード / エンドスレート）を仕上げた絵の前か後ろにつなぐ `edit.image_insert=card.png edit.image_insert.duration=3 edit.image_insert.position=before|after`（video-editing-skill IMAGE_INSERT + CONCAT。静止画は絵と同じ大きさ・frame rate の無音 clip、PNG / JPEG 以外は plan 時に拒否、ADR-070）（`--set edit.concat=true edit.speed=2 edit.resize=640 edit.fit=1:1 edit.overlay=logo.png` のような明示 requirement → Decision → Plan → IR `video.*` operation → compiler → video-editing-skill。concat は trimmed 入力を入力順に結合した `programme` を subject にし、以降の操作・loudness・delivery は programme に適用。値域外・曖昧・矛盾（fit+fill）・video stream 無し・capability 欠落は拒否 / BLOCK）: ADR-029 / MASTER_SPEC「video-editing-skill operations」。audio-production-skill 連携（`--set audio.production=true` で asset の音声を subject にする audio path: 既存の無音 decision → `audio.cut`、loudness decision → NORMALIZE（Skill が再測定）、`audio.gain` / `audio.channels=mono|stereo` / `audio.fade_in` / `audio.fade_out` / `audio.concat`（+`.crossfade`）/ `audio.sample_rate`、ADR-063 の `audio.mix`（+`.levels`）/ `audio.noise_reduction.strength_db`（+`.mode`）/ `audio.dynamics.<gate|compressor|limiter>`（+`.<field>`）、ADR-068 の `audio.voice_cleanup=light|medium|strong`（話し声の整え。light / strong は ffmpeg-skill 1.13 以上）、ADR-072 の `audio.filler_remove=ja|en|ja,en`（または `true` + `.words`。`.keep` / `.pad` / `.merge_gap` / `.declick_ms`。transcript の単語時刻（word timestamps を自動で要求）を無音カットの後の時間軸に移して FILLER_REMOVE に渡す。既定の語彙なし、単語時刻の無い segment は BLOCK、常に CONFIRM）と `audio.mix.duck.input` + `.amount_db`（+ `.threshold_db` / `.attack_ms` / `.release_ms`。bed と量は明示必須）は明示 requirement → Decision → Plan → IR `audio.*` → compiler → audio-production-skill。video container は音声のみ納品（`audio.extract` decision、CONFIRM。`audio.production=true` だけでは waive されず、`--set audio.extract=true` か decision の明示承認が必要: ADR-033）、video 編集との同時要求・video preset・audio 無し・実現不能な layout・単独 resample は BLOCK）: ADR-030 / MASTER_SPEC「audio-production-skill integration」。複数ソース同期の観測（`video-agent analyze camA.mp4 recorder.wav --kind sync`: 先頭入力を reference として ffmpeg-skill/sync が測った offset / confidence / drift を `sync` Observation（OBSERVED）として保持し、信頼度が `sync.min_confidence`（既定 0.3）以上なら target の TimelineMap に反映。Decision は生成しない）: ADR-035 / MASTER_SPEC「Multi-source sync observation」。Production Decision Engine（Inference = 何が起きているか / Decision = 制作として何をすべきか / Plan = どう実行するか。decision は evidence 必須・type 語彙・policy 解決の provenance と basis を保持、`video-agent explain --decision <id|subject>` で policy / preference / constraint / intent / evidence / plan step まで辿れる）: ADR-027 / MASTER_SPEC「Production Decision Engine」。Production Plan（Decision / Event → plan → IR の決定論的橋渡し、`video-agent explain --step`）: ADR-021 / MASTER_SPEC §21。Artifact / Delivery / Archive（`video-agent artifacts` / `artifact` / `deliver` / `archive` / `explain --artifact`）: ADR-022 / MASTER_SPEC §36。AI Provider contract（AI は提案のみ、execution authority ではない）: ADR-018 / MASTER_SPEC §42。Revision workflow: `docs/revision.md`。Skill / Capability / Tool と将来 Skill の追加手順: `docs/skills.md`、Gap 分析: `docs/GAP_ANALYSIS_PHASE2.md`。

Policy / Preference / Constraint（`policy/rules.py`）: **Policy** は運用上の規則（例 `silence.leading.approval`）、**Preference** は好み（例 conference の `-16 LUFS`、request の `--set`）、**Constraint** は上書き不可の制約（例 conference の `silence.internal.approval=CONFIRM`、system の preserve_source）。precedence は GLOBAL → … → PROFILE → REQUEST、Constraint に反する下位規則は conflict として `policy.<key>` decision（CONFIRM）になる。decision の `basis` に消費した設定の kind / value / provenance（USER / PROFILE / SYSTEM / DEFAULT）が残る。

監査結果と既知の制限: `docs/AUDIT_PHASE1.md`、最終レビューと Phase 2 開始条件: `docs/PHASE1_FINAL_REVIEW.md`。

## 統合パイプライン（Phase 3、ADR-031 / ADR-032）

subtitle / thumbnail / color-grading / motion-graphics / qc の各 Skill は checkout を環境変数で指す（`VIDEO_AGENT_SUBTITLE_DIR` `VIDEO_AGENT_THUMBNAIL_DIR` `VIDEO_AGENT_COLOR_GRADING_DIR` `VIDEO_AGENT_MOTION_GRAPHICS_DIR` `VIDEO_AGENT_QC_DIR`。thumbnail-skill は `pip install Pillow`）。要求は明示 `--set` のみ。例（講演 3 本をまとめて、無音を整理し、字幕を付け、YouTube 用を作って QC まで）:

```
video-agent plan talk1.mp4 talk2.mp4 talk3.mp4 --profile youtube --kind transcript --language ja \
  --set edit.concat=true --set subtitle=true --set subtitle.burn_in=true --set thumbnail=true --set qc=true
video-agent render <project.json> --approve all
video-agent explain <project.json> --pipeline
video-agent check <artifact.mp4> --platform youtube --qc
```

字幕を焼き込まずにソフト字幕トラック（プレイヤーで切り替えられる字幕）として入れるなら `--set subtitle.mode=mux`（ADR-063。subtitle-skill の render の `mode` そのもの。`subtitle.mode=burn` は `subtitle.burn_in=true` と同じ）。絵と音はコピーのまま。ffmpeg-skill 2.22.4 より前の platform preset の書き出し（youtube など）は字幕ストリームを落とすので、その engine と gif preset では BLOCK になる（generic などで納品する）。2.22.4 以上なら preset の書き出しもトラックを残すので BLOCK しない（ADR-071）。納品物にトラックが残っているかは QA が確かめる。

焼き込み（burn-in）に使う font がその機械に入っていない時は、字幕の文字を持つ font file（.ttf / .otf / .ttc）を workspace の中の directory に置き、`--set subtitle.fonts_dir=<その directory>` で渡す（ADR-107。subtitle-skill 0.9.0 の render の `fonts_dir`。burn-in だけ、workspace の外は拒否）。font が無くて burn-in が拒まれた時は、再試行せずに止まり、この key を案内する。agent が font を選んだり取りに行ったりすることはない。

編集ソフトへの受け渡し（ADR-052）: `--set delivery.timeline=otio`（または `fcpxml` / `edl`、既定 `none`）で、IR の cut list（trim が残す範囲を programme の順に並べたもの、hard cut、source は元の場所を参照）を ffmpeg-skill `render.py --export-timeline` が書き出し、type `TIMELINE` の Artifact になる。speed / colour / graphics などはタイムラインに載らず、decision に名指しされる。switch / grid / audio path は BLOCK。

トランスクリプトからのチャプター（ADR-137）: `--set delivery.chapters=true`（最短 `delivery.chapters.min_seconds`、既定 10 秒）。スライドの無い講演・対談で、AI が話題の変わる segment の番号と見出しを答え、開始時刻は transcript から取る（1 本目は 0:00）。各チャプターは CONFIRM で、冒頭の言葉を根拠として見せる。承認後、ffmpeg-skill `metadata --chapters` が書き出したファイルにチャプターを入れ（ストリームはコピー）、`publish.platform=youtube` なら説明欄にもタイムスタンプを足す。trim があれば programme の時刻に直し、短くなりすぎたものは前のチャプターに含めて理由を残す。速度変更・テイク・複数入力・音声のみの経路・`slides.detect` は BLOCK。

長尺から縦型ショートのセット（ADR-138）: `--set shorts.count=3`（`shorts.platform=shorts|tiktok|reels`、`shorts.max_seconds` 既定 60、`shorts.min_seconds` 既定 10、`shorts.publish=true`）。AI が transcript の segment 番号で各クリップの範囲とフック見出しと引用を答え、時刻は transcript から取る。各クリップは `shorts.clip.<n>` の CONFIRM で、引用を理由として見せる。承認したクリップだけが、render のあと別の project として作られる（trim、9:16 の fill、字幕の焼き込み、フックのカード、プラットフォームの preset、頼めば publish）。話者を追う reframe はまだ中央切り出し。

台本からの荒編（ADR-139）: テイクごとの入力に `--set edit.takes=true edit.takes.script=<台本.txt>`（1 行 1 セリフ）。各テイクを一番近い台本の行に割り当て、行ごとに最良のテイクを台本の順に並べる。台本と違う言い方のテイクは台本と発話を並べて CONFIRM（承認でそのまま、却下でその行を切って撮り直しに回す）。テイクの無い行は `script.missing` として報告する。

進行とエラーの分類（ADR-140）: render は実行中の手順・進捗率・残り時間・チャンクを `<job>/progress.json` に書き、`video-agent status --json`（MCP `status`）で読める。MCP で progressToken 付きの render は `notifications/progress` を送る。失敗には `input` / `environment` / `engine` / `policy` / `transient` のどれか一つの分類と、ツール自身のコード、再試行で直るかどうかが付く。

静止と逆再生（ADR-141）: `--set edit.reverse=true`（絵と音を逆再生）、`--set edit.freeze=2`（最後のフレームを 2 秒止める。`edit.freeze.at=4.5` でその時刻のフレームを止めて続きを再生）。どちらも video-editing-skill の FREEZE / REVERSE を 1 手順ずつ計画する。

文字起こしからの編集（ADR-123）: `video-agent transcript-edit <動画> --transcript <t.json> --remove-segments seg_0003 --remove-words 12-40`（`--keep-*` で残す側を指定、`--subtitles` で字幕も詰め直す。MCP ツール `transcript_edit`）。選んだ文や単語の時刻と前後の隙間は transcription-skill `select` が出す。video-editing-skill `ripple` が、各カットをその隙間の無音とフレームに合わせて置く。この段階では何も切らず、カットごとの秒数・話者・文を一覧にする。ユーザーが承認したら `--set edit.transcript_edit=<ファイル>` で計画する。`transcript.ripple` 決定（CONFIRM 以上）を承認すると、CONDENSE がフレーム単位で切って詰める。書き出しの後、計画が実際に切った位置に合わせて、文字起こし・字幕・EDL を出し直す。

テイク選び（ADR-053）: `--set edit.takes=true` は、同じセリフを撮った複数テイクを transcript の類似（既定 0.6、`edit.takes.similarity`）でセリフごとにまとめる。各テイクは測った事実だけで採点する。transcript からはつなぎ言葉・言い直し・欠け、音声測定からはクリップ・音量・間を見る。sharpness / exposure / 顔は測る adapter が無いので採点しない。セリフごとに最良のテイクを `takes.pick`（得点と根拠の測定つき、CONFIRM）として選び、セリフ順に concat する。`--set edit.takes.music=<入力 index>` を付けると、その入力のビートを ffmpeg-skill `scenes --beats` で測り、つなぎ目（各 pick の out 点）を programme 時刻で最も近い beat に合わせる（既定で最大 0.5 秒、`edit.takes.snap_max_shift`）。AI 推薦（`take_selection`）は pick を差し替えられるが、得点は変えない。`delivery.timeline=otio` はこの cut list をそのまま書き出す。つなぎ目には既定で 10 ms の音声クロスフェードが入る（ADR-054、`edit.takes.crossfade`、0 で無効）。絵の cut 点と長さは動かさず、各テイクの音声を cut の前後に少し延ばして audio-production でつなぎ、ffmpeg-skill `audio.py --replace` で絵に戻す。余裕の無いつなぎ目は hard cut のまま理由を残し、A/V 同期は validator が IR から作り直して確かめる。音楽のミックスはまだ無い。

生成される ProductionPlan（依存関係付き）: trim ×3 → concat → captions.generate（transcript の cue を delivered timeline に写像）→ captions.burn → loudness → export → check → thumbnail → qc ×3（deliverable、sidecar、そして deliverable + sidecar + thumbnail をひとまとめにした納品セット、ADR-065）。QC PASS → artifact は `approved`（READY）、WARN → candidate（policy `qc.warn.promotion`、既定 CONFIRM）、FAIL → `working`（final 昇格不可）。納品セットの検査（qc-skill の kind `delivery_package`: 全員がそろい、空でなく、計画した拡張子で、sidecar / thumbnail が deliverable に付いている）は `qc=true` の gate の一部で、FAIL ならセットの全員が `working` になる（thumbnail もこの検査で gate される）。

モーショングラフィックス（ADR-064 / ADR-078）: motion-graphics-skill の pin した contract が出す 13 element すべてを `--set` で頼める。`motion.title` / `motion.lower_third`（名前）/ `motion.text` / `motion.image`（PNG / JPEG）/ `motion.video`（ピクチャーインピクチャー、クロマキー可）/ `motion.bug` / `motion.chapter` / `motion.sticker` / `motion.hook`（文字）と、スイッチの `motion.progress` / `motion.countdown` / `motion.meme`（`.top` / `.bottom`）/ `motion.shape`（単色の矩形。`.width` / `.height`（偶数）/ `.color` が必須、`.opacity` 等は任意、0.2.7）。それ以外の parameter は contract の名前そのままで `motion.<element>.<parameter>`（例 `motion.text.font_size=64`、`motion.video.chromakey=00FF00`、`motion.countdown.count_from=3`）、値域も contract のまま。`.start` / `.end`（text / image は `.fade` も）。明示した位置（`{x, y}`・margin・scale_width・font_size）は編集後の絵の大きさ（crop / 回転 / fit / grid の後）に収まるかを確かめ、はみ出すなら BLOCK（動かさない）。色は `FFCC00` のような RRGGBB か、motion-graphics-skill の contract の色名（`colors.named`、FFmpeg の 140 色名、大文字小文字を問わない）。`@alpha`（例 `black@0.5`）は overlay の色だけで、テンプレートで描く element（title / lower_third / bug / chapter / progress / countdown / sticker / hook）の色は contract が `alpha: false` と言うので拒否する（ADR-067）。「話者が変わったらカメラを切り替える」は未実装（docs/GAP_ANALYSIS_PHASE2.md §22）。

色の一次補正（ADR-031 / ADR-062 / ADR-076）: color-grading-skill の PRIMARY_CORRECTION の parameter を contract の名前そのままの `--set` key で頼める。`color.exposure`（-3〜3 stop）/ `color.contrast`（0〜2）/ `color.saturation`（0〜2）/ `color.temperature`（2000〜12000 K）/ `color.tint`（-1〜1）/ `color.gamma`（0.1〜10）/ `color.lift`・`color.gain`（-1〜1、shadows / highlights）/ `color.levels_in_black`・`color.levels_in_white`・`color.levels_out_black`・`color.levels_out_white`（整数 0〜255、黒 < 白）/ `color.curves`（curves preset: color_negative / cross_process / darker / increase_contrast / lighter / linear_contrast / medium_contrast / negative / strong_contrast / vintage）。key・型・値域・enum は pin した contract（`tools/color_grading/contract_0.4.0.json`）から読み、plan の時点で検査する（範囲外・小数の levels・enum 外は plan を作らずに拒否）。既定値は無い: 明示した key だけが要求に載り、残りは Skill の「変えない」既定のまま。例: `--set color.gamma=1.2 --set color.levels_in_black=16 --set color.levels_in_white=235 --set color.curves=medium_contrast`。

マスターとの画質比較（ADR-058、qc-skill 0.2.3）: `--set qc=true --set qc.reference_video=master.mov --set qc.reference_metrics=vmaf,ssim`（`psnr` も可。しきい値は任意で `qc.min_vmaf` / `qc.min_ssim` / `qc.min_psnr_db`、無ければ qc-skill の既定 93 / 0.95 / 31 dB）で、video の各 deliverable を指定したマスターと比べる。マスターのフォルダは allowed input root に加わり、qc の報告はマスターの sha256 も agent 自身の計算と一致した時だけ採用される。fps や長さが違う組は qc-skill が UNKNOWN にする（編集した deliverable はマスターと揃わない）。libvmaf の無い ffmpeg では VMAF だけが UNKNOWN になる。

## テスト

```bash
python3 -m unittest tests/test_unit.py          # ffmpeg 不要（FakeAdapter）
python3 -m unittest tests/test_integration.py   # ffmpeg + ffmpeg-skill 必須（合成素材で実レンダー、契約テスト）
python3 evals/run.py                            # 期待 intent / decision / provenance の評価
```

## レイアウト

`src/video_agent/{models,temporal,capabilities,tools/ffmpeg_skill,media,policy,profiles,skills,agent,project,execution,qa,jobs,audit,providers}`、`schemas/project.schema.json`、`profiles/*.json`、`tests/`、`evals/`。
