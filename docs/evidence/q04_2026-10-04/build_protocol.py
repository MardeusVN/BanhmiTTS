"""Record prospective Q04 protocol from audited manifests, without model execution."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
audit = json.loads((HERE / 'Q04_DATA_AUDIT.json').read_text(encoding='utf-8'))
scorers = json.loads((HERE / 'CURRENT_SCORER_IDENTITY.json').read_text(encoding='utf-8'))


def record(name):
    path = HERE / name
    data = path.read_bytes()
    return {'path': name, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}


def save(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


protocol = {
    'protocol_id': 'q04-v0.1',
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'prospective_recipe_with_frozen_candidate_inputs_and_unresolved_gates',
    'ready_for_final_evaluation': False,
    'new_model_experiments_executed': False,
    'user_reporting_decision': 'Report both LJSpeech-500 and Harvard-720 as separate result blocks.',
    'harvard_historical_selection_use': 'unconfirmed',
    'historical_result_policy': 'Retain original scores, dataset identity, runtime and historical/exploratory limitations; do not relabel as this protocol.',
    'evidence': [record(x) for x in ['Q04_DATA_AUDIT.json', 'CURRENT_SCORER_IDENTITY.json', 'RESULT_DATASET_MAP.csv']],
    'inputs': {
        'lj500_baseline': {**record('manifests/lj500_baseline.frozen.jsonl'), 'n': 500, 'role': 'observed_historical_evaluation', 'held_out_for_all_models': False},
        'lj500_mrf': {**record('manifests/lj500_mrf.frozen.jsonl'), 'n': 500, 'role': 'observed_historical_evaluation', 'held_out_for_all_models': False},
        'harvard720': {**record('manifests/harvard720.frozen.jsonl'), 'n': 720, 'role': 'shared_external_evaluation_already_observed', 'independent_of_selection_verified': False},
        'calibration': {**record('manifests/calibration60.candidate.jsonl'), 'n': 60, 'role': 'candidate_only', 'historical_training_membership_verified': False},
        'ptq_selection': {**record('manifests/ptq_selection.candidate.jsonl'), 'n': 98, 'role': 'candidate_only', 'historical_training_exclusion_verified': False},
    },
    'content_checks': {'normalizer': ['ToLowerCase', 'RemovePunctuation', 'RemoveMultipleSpaces', 'Strip', 'ReduceToListOfListOfWords'],
                       'keys': ['utterance_id', 'normalized_text', 'phoneme_ids'],
                       'not_checked': ['audio_fingerprint', 'near_duplicate_semantics', 'all_historical_training_corpora']},
    'audio': {'sample_rate': 22050, 'channels': 1, 'format': 'WAV_PCM16',
              'conversion': 'clip(x * 32767 / max(max(abs(x)), 0.01), -32767, 32767).astype(int16)',
              'common_persisted_source_for_scorers': True, 'external_silence_trimming': False,
              'record_before_conversion': ['num_samples', 'peak', 'rms', 'finite', 'shape']},
    'synthesis': {'batch_size': 1, 'scales': [0.667, 1.0, 0.8], 'run_seeds': [1234, 1235, 1236],
                  'seed_formula': 'int.from_bytes(sha256(UTF8("q04-v0.1|<purpose>|<utterance_id>|<run_seed>")).digest()[:4], "big")',
                  'purposes': ['synthesis', 'asr', 'utmos-crop-0', 'utmos-crop-1', 'utmos-crop-2'],
                  'reset_rng_per_item': ['python', 'numpy', 'torch'],
                  'onnx_rng_policy': 'Unresolved until graph/runtime repeatability check; identical seeds do not prove paired noise.',
                  'repeatability_verified': False},
    'asr': {'model': 'small', 'device': 'cpu', 'input': 'persisted WAV path; loader resamples to 16000 Hz',
            'weight': scorers['weights'][0],
            'transcribe_kwargs': {'language': 'en', 'task': 'transcribe', 'fp16': False,
              'temperature': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 'compression_ratio_threshold': 2.4,
              'logprob_threshold': -1.0, 'no_speech_threshold': 0.6, 'condition_on_previous_text': True,
              'initial_prompt': None, 'carry_initial_prompt': False, 'word_timestamps': False,
              'beam_size': None, 'best_of': None},
            'remaining_defaults': 'Bound to snapshotted Whisper source; record resolved options at execution.'},
    'utmosv2': {'config': 'fusion_stage3', 'fold': 0, 'checkpoint_seed': 42, 'weight': scorers['weights'][1],
                'input': 'SoundFile float32 read from same persisted WAV; data=wave,sr=22050',
                'predict_kwargs': {'sr': 22050, 'device': 'cpu', 'predict_dataset': 'sarulab',
                  'num_workers': 0, 'batch_size': 1, 'num_repetitions': 1, 'remove_silent_section': False},
                'dataset_config_silence_flag_must_be_false': True,
                'outer_crop_repetitions': 3, 'aggregation': 'mean crops within WAV, then synthesis repetitions within utterance, then utterances'},
    'scorer_identity_observed_now': record('CURRENT_SCORER_IDENTITY.json'),
    'metrics': {'primary_wer': 'macro utterance WER; average repeats within utterance before averaging utterances',
                'secondary_wer': 'corpus WER from explicit S/D/I/H counts; preserve per-repeat totals',
                'wer_upper_clipping': False, 'utmos_label': 'predicted UTMOSv2, not human MOS',
                'rtf': 'latency of each inference / duration of its corresponding output',
                'separate_datasets': True, 'paired_unit': 'utterance ID with verified identical reference',
                'training_seed_variability_established': False},
    'failure_policy': {'statuses': ['success', 'inference_error', 'invalid_audio', 'scorer_error'],
                       'numeric_wer_sentinel_on_failure': None,
                       'report_counts': ['expected', 'success', 'failed'],
                       'no_best_of_audio_regeneration': True,
                       'scorer_retry': 'Same WAV and seed; log reason and attempts.'},
    'ptq_selection': {'quality_thresholds': None, 'selection_rule': None,
                      'policy': 'Declare thresholds and tie-breaks on development data before selection; test sets cannot choose scopes.'},
    'benchmark_handoff_Q07': {'devices': ['Intel N150', 'Raspberry Pi 5'], 'batch_size': 1,
                             'intra_op_threads': 2, 'inter_op_threads': 1,
                             'warmup_runs': 5, 'timing_repetitions': 3,
                             'timer': 'model inference only; pipeline timer reported separately',
                             'scoring_inside_timed_process': False, 'device_execution_verified': False},
    'unresolved_gates': [
        {'id': 'data_provenance', 'closed': False, 'detail': 'Training/validation membership across historical phases, especially MRF and original Piper, is not established.'},
        {'id': 'harvard_selection_history', 'closed': False, 'detail': 'Whether prior Harvard scores influenced checkpoint/decoder/PTQ/inference choices is unconfirmed.'},
        {'id': 'ptq_acceptance_rule', 'closed': False, 'detail': 'Numerical thresholds and selection rule require declaration before validation selection (Q06).'},
        {'id': 'artifact_lineage', 'closed': False, 'detail': 'Exact checkpoint-to-ONNX-to-PTQ lineage and compatibility require Q05/Q06.'},
        {'id': 'runner_and_rng', 'closed': False, 'detail': 'Unified evaluation runner, sample-rate fix, failure handling, scorer compatibility and repeatability require implementation/verification (Q06/Q08).'},
    ],
}
save('PROTOCOL_Q04_v0.1.json', protocol)
save('RUN_RECORD_TEMPLATE.json', {
    'template_only': True, 'protocol': record('PROTOCOL_Q04_v0.1.json'), 'run_id': None,
    'timestamp_utc': None, 'argv': None, 'source_sha256_or_commit': None,
    'checkpoint_sha256': None, 'fp32_onnx_sha256': None, 'ptq_onnx_sha256': None,
    'calibration_manifest_sha256': None, 'selection_manifest_sha256': None,
    'evaluation_manifest_sha256': None, 'scorer_identity_sha256': None,
    'platform_and_environment': None, 'runtime_provider_threads': None, 'rng_policy_verified': False,
    'results_per_item': [],
    'required_item_fields': ['utterance_id', 'reference', 'reference_normalized', 'synthesis_repeat',
      'seeds', 'wav_path', 'wav_sha256', 'sample_rate', 'audio_duration_s', 'peak_raw', 'rms_raw',
      'synth_time_s', 'rtf', 'asr_text', 'asr_text_normalized', 'S', 'D', 'I', 'H',
      'wer', 'utmos_crop_scores', 'utmos_mean', 'status', 'error', 'retry_log'],
})
print('Saved protocol v0.1 and run-record template; readiness remains false.')
