# Giao thức benchmark Related_Works trên PUMA

## Phạm vi

- Dataset: 206 ROI PUMA đã chuẩn hóa trong `data/processed/folds.csv`.
- So sánh định lượng hiện tại: validation fold 0 gồm 42 ROI.
- Tissue: báo cáo Dice micro theo từng lớp và trung bình 5 lớp.
- Nuclei: báo cáo F1 theo từng lớp, micro F1 và macro F1 bằng bộ ghép centroid 15 pixel của repo.
- Không so sánh trực tiếp Dice tissue với F1 nuclei.

## Quy ước trạng thái

- `completed_trained`: đã train bằng dữ liệu local và đã evaluate.
- `completed_pretrained`: đã chạy checkpoint chính thức trên dữ liệu local, chưa retrain.
- `reference`: baseline hiện tại của project để đối chiếu.
- `analysis_only`: pipeline downstream, không phải mô hình segmentation.
- `blocked`: source hiện tại chưa đủ để chạy đúng paper hoặc phần cứng không đáp ứng.

## Các lệnh đã chạy

### EfficientNet-B0 U-Net

```powershell
python scripts/train_tissue.py `
  --config configs/minimum_baseline.yaml `
  --fold 0 --epochs 20 --image-size 512 --batch-size 2 `
  --model unet --encoder efficientnet-b0 `
  --run-dir runs/related_works/efficient_unet_b0

python scripts/predict_tissue.py `
  --checkpoint runs/related_works/efficient_unet_b0/fold_0/best_checkpoint.pt `
  --manifest data/processed/tissue_masks/manifest_with_masks.csv `
  --fold 0 `
  --output-dir predictions/related_works/efficient_unet_b0/fold_0

python scripts/evaluate_tissue_fold.py `
  --manifest data/processed/tissue_masks/manifest_with_masks.csv `
  --pred-dir predictions/related_works/efficient_unet_b0/fold_0 `
  --fold 0 `
  --output-json reports/related_works_efficient_unet_b0_fold_0.json
```

### nnU-Net chính thức của PUMA

```powershell
$env:nnUNet_raw=(Resolve-Path data/processed).Path
$env:nnUNet_preprocessed=(Resolve-Path data/processed).Path
$env:nnUNet_results=(Resolve-Path Related_Works/01_cellvitpp_nnunet_puma/official/PUMA/Track-1-Submission/nnunet-inference/weights).Path

python Related_Works/01_cellvitpp_nnunet_puma/scripts/predict_nnunet_fold.py `
  --manifest data/processed/tissue_masks/manifest_with_masks.csv `
  --fold 0 `
  --model-dir Related_Works/01_cellvitpp_nnunet_puma/official/PUMA/Track-1-Submission/nnunet-inference/weights/Dataset998_PUMA/nnUNetTrainer__nnUNetPlans__2d_512 `
  --output-dir predictions/related_works/nnunet_official/fold_0

python scripts/evaluate_tissue_fold.py `
  --manifest data/processed/tissue_masks/manifest_with_masks.csv `
  --pred-dir predictions/related_works/nnunet_official/fold_0 `
  --fold 0 `
  --output-json reports/related_works_nnunet_official_fold_0.json
```

Checkpoint nnU-Net là trọng số chính thức nên kết quả này đo khả năng chuyển trực tiếp sang fold local, không phải kết quả retrain từ đầu. Trọng số chính thức có thể đã học từ chính các ROI training nằm trong fold 0 local; do đó kết quả có nguy cơ leakage và chỉ nên dùng để kiểm tra tích hợp hoặc đặt mức trần tham khảo, không dùng như điểm cross-validation công bằng.

### Spatial immune features

```powershell
python Related_Works/04_spatial_immune_outcomes/scripts/compute_spatial_features.py `
  --nuclei-dir predictions/nuclei_refiner/track_1/fold_0 `
  --tissue-dir predictions/tissue_blend_p025_b05/fold_0 `
  --output-csv Related_Works/04_spatial_immune_outcomes/outputs/fold0_spatial_features_retrained.csv `
  --pixel-size-um 0.25
```

## Tạo lại bảng so sánh

```powershell
python scripts/summarize_related_works_benchmark.py `
  --output reports/related_works_model_comparison.csv
```

CSV dùng UTF-8 BOM để mở đúng tiếng Việt trong Excel. Các hàng `blocked` giữ lại lý do cụ thể để không nhầm source code đã clone với một reproduction hoàn chỉnh.

## So sánh với kết quả paper

```powershell
python scripts/summarize_paper_vs_local_results.py `
  --output reports/related_works_paper_vs_local_comparison.csv
```

Bảng này dùng định dạng long-form, mỗi hàng là một metric. Cột `directly_comparable` luôn là `false` ở trạng thái hiện tại vì paper dùng preliminary test, hidden final test hoặc 5-fold CV, trong khi kết quả local dùng fold 0. Cột `comparison_quality` và `interpretation` ghi rõ trường hợp khác split, khác model, proxy hoặc có nguy cơ leakage.

## Giao thức `puma_protocol_v1`

Mọi điểm số mới phải ghi rõ một trong bốn `score_scope`; không được trộn hoặc
so sánh như cùng một evaluation surface:

| `score_scope` | Ý nghĩa |
| --- | --- |
| `fair_cv` | Cross-validation local theo ROI/case, không dùng nhãn validation để train hoặc tạo context. |
| `official_preliminary` | Kết quả từ preliminary test chính thức trên Grand Challenge. |
| `official_final` | Kết quả từ hidden final test chính thức trên Grand Challenge. |
| `diagnostic_pretrained` | Chạy checkpoint pretrained/official trên dữ liệu local; chỉ dùng chẩn đoán vì có thể có leakage. |

Với nuclei, phải ghi rõ phiên bản evaluator và bối cảnh leaderboard. Local parity
được khóa vào Track 1 commit `931247b7afb85fb951ec8c9bab2b9ec97590a1d3`
([source](https://github.com/tueimage/PUMA-challenge-eval-track1/tree/931247b7afb85fb951ec8c9bab2b9ec97590a1d3))
và Track 2 commit `ac4a69ce327f8f0d36e487ca0990ce9756671592`
([source](https://github.com/tueimage/PUMA-challenge-eval-track2/tree/ac4a69ce327f8f0d36e487ca0990ce9756671592)).
Đây là local adaptation/parity cho các hàm metric đã pin, không phải exact
reproduction của toàn bộ Docker evaluator hay hidden leaderboard. Mã evaluator
gốc được check-in bởi ban tổ chức tính F1 cho từng ảnh/ROI rồi lấy trung bình;
repository này khóa bề mặt đó dưới tên `official_per_roi`. Tuy nhiên,
[winner announcement chính thức](https://puma.grand-challenge.org/winner-announcement/)
nói rõ ý định của ban tổ chức là cộng TP/FP/FN trước khi tính F1 và công bố cả
`Summed Macro F1` lẫn `Macro F1` trung bình. Vì vậy `official_per_roi` và
`aggregate_counts` là hai bề mặt được đặt tên rõ ràng, không giá trị nào được gọi
là headline chính thức duy nhất nếu thiếu qualifier về evaluator/leaderboard.
Xem [nguồn evaluator gốc đã pin](https://github.com/tueimage/PUMA-challenge-eval-track1/blob/931247b7afb85fb951ec8c9bab2b9ec97590a1d3/evaluate.py),
đoạn cộng F1 theo từng ảnh rồi chia cho số ảnh. Các con số đã khóa trong repo
không bị thay đổi hồi tố. Với tissue, `aggregation_method=tissue_micro` gộp pixel
support theo từng class rồi mới tính Dice.

`diagnostic_error_by_tissue` phân tầng TP/FN theo tissue tại GT centroid và FP
theo tissue tại predicted centroid. Diagnostic này dùng ground-truth tissue chỉ
ở evaluation, phải reconstruct đúng ROI counts, không được ghi vào OOF context
manifest, không được dùng làm model input, và không thay đổi headline metric.

Mọi so sánh base/refiner phải có cùng `base_prediction_id`. Nếu khác base
prediction, thay đổi không còn là ablation cô lập và phải được báo cáo như hai
pipeline khác nhau.

### Producer-rooted OOF lineage contract `puma_oof_v3`

Mọi OOF context mới phải dùng `puma_oof_v3`. Validator dispatch qua protocol
registry và chỉ chứng nhận producer khi record bind đúng completed ledger-v2
training row (ledger path/hash và row hash), task/track/model/run, checkpoint
path/hash, hash-bound effective config, heldout fold/canonical split được derive,
authoritative fold manifest, exact heldout sample IDs, và pure-inference
prediction directory. Tissue producer hiện có validator cho exact
`*_tissue_mask.tif` + bound metadata, allowed integer labels, và không chấp nhận
file thừa. Nuclei producer interface đã được đăng ký nhưng fail closed cho tới khi
completed checkpoint/prediction lineage tương ứng tồn tại. Legacy refiner vẫn
chưa được OOF-certified; task này không materialize OOF manifest.

### Legacy structural OOF contract `puma_oof_v2` (not certification)

Context prediction chỉ được chứng nhận OOF khi mỗi record dùng exact-key schema
`puma_oof_v2`, có đủ các trường proof sau và audit checksum/exclusion đã pass:

```text
schema_version, created_at_utc, sample_id, sample_fold, task, model_id,
training_folds,
checkpoint_path, checkpoint_sha256, prediction_path, prediction_sha256,
label_mapping_version, config_sha256, preprocessing_sha256,
source_kind, source_task, consumer_task, inference_run_id,
prediction_metadata_path, prediction_metadata_sha256, seed
```

Mọi fingerprint SHA-256 phải là đúng 64 ký tự hex và `created_at_utc` phải là
ISO-8601 UTC có timezone. `source_kind` chỉ nhận `model_prediction`;
`source_task` và `consumer_task` phải khác nhau, và `task` phải khớp
`source_task`. CLI lấy mapping authoritative `sample_id -> fold` trực tiếp từ
hai cột bắt buộc `sample_id`, `fold` của `folds.csv`; sample ID phải là string
không rỗng và duy nhất, còn fold phải là plain integer trong range `0-4`.
`sample_fold` của từng record phải khớp mapping authoritative trước khi exclusion
được kiểm tra, và chính authoritative fold không được xuất hiện trong
`training_folds`. Mọi training fold ID phải duy nhất và nằm trong range `0-4`;
sample IDs phải đầy đủ và checkpoint/prediction/metadata hashes phải khớp.

File JSON tại `prediction_metadata_path` phải là object, có hash khớp record,
và liên kết đúng `inference_run_id`, checkpoint path/hash, `config_sha256`,
`preprocessing_sha256`, fold, `training_folds` (so sánh exact sau khi
set-normalize/order-normalize), cùng membership của `sample_id` trong
`predicted_sample_ids`. Prediction và prediction metadata phải nằm dưới root
prediction được cho phép. Prediction path được resolve rồi đối chiếu exact với
các ground-truth artifact từ folds/tissue manifests; không dùng substring để
quyết định leakage. Các nguồn bị cấm gồm tissue mask, tissue annotation và
nuclei annotation.

CLI audit mặc định chỉ cho phép artifact dưới `predictions` và đọc ground-truth
paths từ hai manifest chuẩn. Mỗi output phải dùng path mới vì CLI tạo file độc
quyền và từ chối overwrite:

```powershell
$env:PYTHONPATH='src'; python scripts/audit_oof_manifest.py `
  --manifest manifests/oof/<complete-puma-oof-v3>.json `
  --allowed-prediction-root predictions `
  --output-json reports/protocol_v1/oof_audits/<new-puma-oof-v3-audit>.json
```

## Versioned end-to-end experiment ledger (v2)

`reports/experiments_v2.csv` uses the exact `puma_experiment_ledger_v2`
schema. Training and evaluation are separate immutable record types linked by
`upstream_record_id`: a training record may leave prediction/report/gate fields
blank, but it is never counted as end-to-end evidence. An evaluation record is
valid only when it links a completed training record and verifies the exact
checkpoint, prediction directory, protocol report, evaluator/schema, metrics,
and optional gate identity plus hashes.

Gate Task-8 `tissue_b1_vs_locked_baseline_fold0.json` là historical gate-v1,
được giữ nguyên và chỉ an toàn trong historical audit đã cố định. Mọi promotion
mới dùng `puma_tissue_gate_v2`, bind baseline/candidate bound-report-v3 hashes,
scope/split/evaluator/sample identities, support facts và recompute decision;
không tin riêng field `passed=true`.

Future training opts in explicitly with `--ledger-v2`; legacy `--ledger`
behavior remains available. After evaluation, register the immutable artifacts
without mutating the training row or report:

Code/config/data manifests point to content-addressed `provenance_v2`
snapshots, not mutable live workspace files. Concurrent ledger writers are
serialized by an interprocess lock that covers validation through atomic
replacement.

```powershell
$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/register_evaluation_v2.py `
  --ledger-v2 reports/experiments_v2.csv `
  --record-id <unique-evaluation-record-id> `
  --training-record-id <completed-training-record-id> `
  --task tissue `
  --track 1 `
  --checkpoint <best-checkpoint.pt> `
  --predictions <prediction-directory> `
  --report <protocol-report.json> `
  --bound-report reports/protocol_v1/bound_reports_v3/<new-bound-report>.json `
  --gate reports/protocol_v1/gates/<validated-puma-tissue-gate-v2>.json `
  --evaluator-revision <current-registry-commit-and-source-hash-aware-revision> `
  --metric-schema-version puma_tissue_micro_pinned_v2
```

Registration also requires the requested checkpoint to appear explicitly in
the completed upstream run summary and reconciles expected fold samples against
prediction metadata, actual `*_tissue_mask.tif` outputs, and report cardinality.

The checked-in historical v2 ledger is deliberately limited to the four Task 8
training records and the two full B0/B1 evaluations. Audit it and create the
next protocol-audit version at exclusive paths; the v1 ledger and protocol
audits v1/v2 remain immutable:

```powershell
$env:PYTHONPATH='src'; python scripts/audit_ledger_v2.py --ledger-v2 reports/experiments_v2.csv --output-json reports/protocol_v1/ledger_v2_audit.json
$auditCheck = "reports/protocol_v1/protocol_audit_v6_fix1_verify_$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')).json"
$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/audit_protocol.py --folds data/processed/folds.csv --tissue-manifest data/processed/tissue_masks/manifest_with_masks.csv --ledger reports/experiments.csv --ledger-v2 reports/experiments_v2.csv --ledger-v2-audit reports/protocol_v1/ledger_v2_audit.json --audit-version puma_protocol_audit_v6_fix1 --output-json $auditCheck
```

Audit report ghi rõ `authoritative_fold_mapping_used`,
`authoritative_fold_mapping_size`, và `authoritative_fold_matches`; report không
có mapping authoritative hợp lệ không thể có `passed=true`. Audit hợp lệ exit
`0`; audit fail-closed exit `2` sau khi ghi report. Exact-key schema v1 thiếu các
trường lineage trên không được chấp nhận im lặng. Refiner legacy hiện chưa có
complete OOF materialization/audit artifact nên chưa được fair-certified.

`local adaptation` nghĩa là code/model của paper đã được điều chỉnh cho manifest,
split, evaluator hoặc training stack local. Chỉ dùng `exact reproduction` khi
kiến trúc, preprocessing, weights/training recipe, split và evaluator đều khớp
đúng nguồn; nếu thiếu một điều kiện phải ghi rõ adaptation/proxy và không tuyên
bố tương đương với kết quả paper hoặc hidden leaderboard.
