#!/usr/bin/env python3
"""Validation-only CTC prefix beam decoding with a train-only gloss bigram LM."""

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.training.train_trivis_ctc_v4 import (
    CTCSequenceDataset,
    DilatedCTCModel,
    MANIFEST,
    REPORT_DIR,
    collate_sequences,
    decode_greedy,
    levenshtein,
    load_cached_sequences,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = (
    ROOT
    / "research_checkpoints/trivis_ctc_v4/"
    "trivis_ctc_transcript_disjoint_dilated_tcn_v1_validation_seed123_best.pt"
)


def build_bigram_lm(manifest, token_to_id, smoothing=1.0):
    unigram_counts = np.zeros(len(token_to_id) + 1, dtype=np.float64)
    bigram_counts = Counter()
    context_counts = Counter()
    for sequence in manifest.loc[
        manifest["split_v4"].eq("train"), "normalized_gloss_sequence"
    ].astype(str):
        ids = [token_to_id[token.strip()] for token in sequence.split(" | ") if token.strip()]
        np.add.at(unigram_counts, ids, 1)
        previous = None
        for token_id in ids:
            if previous is not None:
                bigram_counts[(previous, token_id)] += 1
                context_counts[previous] += 1
            previous = token_id

    unigram_counts[0] = 0
    total = unigram_counts.sum()
    if total == 0:
        raise ValueError("Cannot build a gloss language model from empty training data.")
    unigram_probs = unigram_counts / total
    unigram_log_probs = np.full(len(unigram_counts), -np.inf, dtype=np.float64)
    present = unigram_probs > 0
    unigram_log_probs[present] = np.log(unigram_probs[present])
    conditional_log_probs = {
        pair: math.log(
            (count + smoothing * unigram_probs[pair[1]])
            / (context_counts[pair[0]] + smoothing)
        )
        for pair, count in bigram_counts.items()
    }
    return unigram_log_probs, conditional_log_probs


def _logadd(left, right):
    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    return float(np.logaddexp(left, right))


def ctc_prefix_beam_decode(beam_width, candidate_ids, candidate_log_probs,
                           blank_log_probs, unigram_log_probs,
                           conditional_log_probs, lm_weight):
    beams = {(): (0.0, -math.inf, 0.0)}
    for frame_index in range(len(blank_log_probs)):
        next_beams = {}

        def add(prefix, blank_score, nonblank_score, lm_score):
            previous = next_beams.get(prefix)
            if previous is None:
                next_beams[prefix] = (blank_score, nonblank_score, lm_score)
            else:
                next_beams[prefix] = (
                    _logadd(previous[0], blank_score),
                    _logadd(previous[1], nonblank_score),
                    previous[2],
                )

        blank_score = float(blank_log_probs[frame_index])
        for prefix, (prob_blank, prob_nonblank, lm_score) in beams.items():
            total_score = _logadd(prob_blank, prob_nonblank)
            add(prefix, total_score + blank_score, -math.inf, lm_score)

            for token_id, acoustic_score in zip(
                candidate_ids[frame_index], candidate_log_probs[frame_index]
            ):
                token_id = int(token_id)
                acoustic_score = float(acoustic_score)
                if prefix and token_id == prefix[-1]:
                    add(
                        prefix,
                        -math.inf,
                        prob_nonblank + acoustic_score,
                        lm_score,
                    )
                    source_score = prob_blank
                else:
                    source_score = total_score

                if source_score == -math.inf:
                    continue
                if prefix:
                    transition_log_prob = conditional_log_probs.get(
                        (prefix[-1], token_id), unigram_log_probs[token_id]
                    )
                else:
                    transition_log_prob = unigram_log_probs[token_id]
                next_prefix = prefix + (token_id,)
                next_lm_score = lm_score + lm_weight * float(transition_log_prob)
                add(
                    next_prefix,
                    -math.inf,
                    source_score + acoustic_score,
                    next_lm_score,
                )

        ranked = sorted(
            next_beams.items(),
            key=lambda item: _logadd(item[1][0], item[1][1]) + item[1][2],
            reverse=True,
        )
        beams = dict(ranked[:beam_width])
    return list(max(
        beams.items(),
        key=lambda item: _logadd(item[1][0], item[1][1]) + item[1][2],
    )[0])


def sequence_metrics(predictions, references):
    distance = sum(
        levenshtein(prediction, reference)
        for prediction, reference in zip(predictions, references)
    )
    reference_tokens = sum(len(reference) for reference in references)
    exact = sum(prediction == reference for prediction, reference in zip(predictions, references))
    return {
        "samples": len(references),
        "gloss_error_rate": round(distance / max(1, reference_tokens), 6),
        "exact_sequence_accuracy": round(exact / max(1, len(references)), 6),
        "reference_gloss_tokens": reference_tokens,
    }


def decode_batch(logits, beam_width, top_k, unigram_log_probs,
                 conditional_log_probs, lm_weights):
    log_probs = logits.float().log_softmax(dim=-1)
    candidate_values, candidate_ids = torch.topk(
        log_probs[:, :, 1:], k=top_k, dim=-1
    )
    candidate_ids = candidate_ids + 1
    candidate_ids = candidate_ids.cpu().numpy()
    candidate_values = candidate_values.cpu().numpy()
    blank_values = log_probs[:, :, 0].cpu().numpy()
    greedy = decode_greedy(logits)
    decoded_by_weight = {weight: [] for weight in lm_weights}

    for sample_index in range(log_probs.shape[0]):
        for weight in lm_weights:
            decoded_by_weight[weight].append(
                ctc_prefix_beam_decode(
                    beam_width,
                    candidate_ids[sample_index],
                    candidate_values[sample_index],
                    blank_values[sample_index],
                    unigram_log_probs,
                    conditional_log_probs,
                    weight,
                )
            )
    return greedy, decoded_by_weight


def run_decoder_smoke_tests():
    # A blank is required between identical output labels in a CTC path.
    frames = np.log(
        np.array(
            [
                [0.01, 0.98, 0.01],
                [0.98, 0.01, 0.01],
                [0.01, 0.98, 0.01],
            ],
            dtype=np.float64,
        )
    )
    ids = np.tile(np.array([1, 2]), (3, 1))
    scores = np.log(
        np.array([[0.98, 0.01], [0.01, 0.01], [0.98, 0.01]], dtype=np.float64)
    )
    blanks = frames[:, 0]
    unigram = np.array([-np.inf, -math.log(2), -math.log(2)])
    decoded = ctc_prefix_beam_decode(4, ids, scores, blanks, unigram, {}, 0.0)
    if decoded != [1, 1]:
        raise AssertionError(f"CTC repeated-label smoke test failed: {decoded}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--lm-weights", type=float, nargs="+", default=[0.0, 0.15, 0.3])
    parser.add_argument("--limit", type=int, help="Decode only the first N validation examples.")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--confirm-test-once",
        action="store_true",
        help="Permit one frozen-test evaluation with the validation-selected decoder.",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.batch_size < 1 or args.beam_width < 1 or args.top_k < 1:
        raise ValueError("Batch size, beam width, and top-k must be positive.")
    if any(weight < 0 for weight in args.lm_weights):
        raise ValueError("LM weights must be non-negative.")
    if args.split == "test":
        if not args.confirm_test_once:
            raise ValueError("Test evaluation requires --confirm-test-once.")
        if args.limit is not None or args.lm_weights != [0.0]:
            raise ValueError(
                "The frozen-test run must evaluate the validation-selected "
                "acoustic-only decoder on the full test split."
            )
        if args.beam_width != 8 or args.top_k != 8:
            raise ValueError(
                "The frozen-test run must use validation-selected beam-width 8 and top-k 8."
            )
    elif args.confirm_test_once:
        raise ValueError("--confirm-test-once is only valid with --split test.")
    run_decoder_smoke_tests()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("model_type") != "dilated_tcn_v1":
        raise ValueError("This evaluation expects a dilated_tcn_v1 checkpoint.")
    if checkpoint.get("target_unit", "gloss") != "gloss":
        raise ValueError("This bigram decoder only supports gloss-token CTC checkpoints.")
    manifest = pd.read_csv(MANIFEST)
    if manifest["key"].duplicated().any():
        raise ValueError("Transcript-disjoint manifest contains duplicate recording keys.")
    transcript_splits = manifest.groupby("normalized_transcript_v4")["split_v4"].nunique()
    if (transcript_splits > 1).any():
        raise ValueError("Transcript leakage detected in the v4 manifest.")
    token_names = checkpoint["token_names"]
    token_to_id = {gloss: index for index, gloss in enumerate(token_names)}
    train_glosses = sorted(
        {
            gloss.strip()
            for sequence in manifest.loc[
                manifest["split_v4"].eq("train"), "normalized_gloss_sequence"
            ].astype(str)
            for gloss in sequence.split(" | ")
            if gloss.strip()
        }
    )
    expected_names = ["<blank>"] + train_glosses
    if token_names != expected_names:
        raise ValueError("Checkpoint vocabulary does not match the v4 training split.")

    features_by_split, targets_by_split, cache_stats = load_cached_sequences(
        manifest, (args.split,), token_to_id
    )
    features = features_by_split[args.split]
    references = targets_by_split[args.split]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive.")
        features = features[: args.limit]
        references = references[: args.limit]
    if not references:
        raise ValueError("No validation sequences are available for decoding.")
    dataset = CTCSequenceDataset(features, references)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_sequences,
        pin_memory=torch.cuda.is_available(),
    )

    unigram_log_probs, conditional_log_probs = build_bigram_lm(manifest, token_to_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DilatedCTCModel(len(token_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    greedy_predictions = []
    decoded_predictions = {weight: [] for weight in args.lm_weights}
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_features, _, _, _ in loader:
            logits = model(batch_features.to(device))
            greedy, decoded = decode_batch(
                logits,
                args.beam_width,
                args.top_k,
                unigram_log_probs,
                conditional_log_probs,
                args.lm_weights,
            )
            greedy_predictions.extend(greedy)
            for weight, predictions in decoded.items():
                decoded_predictions[weight].extend(predictions)
    elapsed = time.perf_counter() - started

    result = {
        "experiment": "validation-only CTC prefix beam with training-only gloss bigram LM",
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.split,
        "test_evaluation_authorized_once": args.split == "test",
        "test_used_for_selection": False,
        "training_only_language_model": True,
        "language_model": {
            "type": "additive-smoothed bigram with unigram fallback",
            "smoothing": 1.0,
            "training_sequences": int(manifest["split_v4"].eq("train").sum()),
            "observed_bigrams": len(conditional_log_probs),
        },
        "decoder": {
            "beam_width": args.beam_width,
            "top_k_nonblank_tokens_per_frame": args.top_k,
            "lm_weights": args.lm_weights,
        },
        "split_cache_stats": cache_stats[args.split],
        "examples_decoded": len(references),
        "inference_and_decoding_seconds": round(elapsed, 2),
        "examples_per_second": round(len(references) / elapsed, 2),
        "greedy": sequence_metrics(greedy_predictions, references),
        "prefix_beam": {
            str(weight): sequence_metrics(predictions, references)
            for weight, predictions in decoded_predictions.items()
        },
        "examples": [
            {
                "reference": [token_names[token] for token in reference],
                "greedy": [token_names[token] for token in greedy],
                "prefix_beam": {
                    str(weight): [token_names[token] for token in predictions[index]]
                    for weight, predictions in decoded_predictions.items()
                },
            }
            for index, (reference, greedy) in enumerate(
                zip(references, greedy_predictions)
            )
            if index < 20
        ],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.beam_width == 8 and args.top_k == 8:
        report_name = (
            "dilated_tcn_v1_prefix_beam_test_once.json"
            if args.split == "test"
            else "dilated_tcn_v1_prefix_beam_validation.json"
        )
    else:
        report_name = (
            f"dilated_tcn_v1_prefix_beam{args.beam_width}_top{args.top_k}_"
            f"{'test_once' if args.split == 'test' else 'validation'}.json"
        )
    report_path = REPORT_DIR / report_name
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "examples"},
                     ensure_ascii=False, indent=2))
    print(f"Report: {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
