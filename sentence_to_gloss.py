"""Conservative Vietnamese sentence to available VSL gloss conversion."""

import re
import unicodedata
from typing import Dict, Iterable, List, Optional


def normalize_gloss_lookup_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", str(text)).lower()
    normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


class VietnameseToGlossConverter:
    def __init__(
        self,
        lexicon: Dict[str, dict],
        available_glosses: Iterable[str],
        aliases: Optional[Dict[str, str]] = None,
    ):
        self.lexicon = {
            normalize_gloss_lookup_text(key): value for key, value in lexicon.items()
        }
        self.available = {
            normalize_gloss_lookup_text(gloss): gloss for gloss in available_glosses
        }
        self.aliases = {
            normalize_gloss_lookup_text(source): normalize_gloss_lookup_text(target)
            for source, target in (aliases or {}).items()
        }
        self.max_words = max(
            (len(term.split()) for term in (*self.lexicon, *self.available, *self.aliases)),
            default=1,
        )

    def convert(self, text: str) -> dict:
        words = normalize_gloss_lookup_text(text).split()
        segments = []
        aliases_applied = []
        index = 0

        while index < len(words):
            segment = None
            unsupported_segment = None
            upper = min(self.max_words, len(words) - index)
            for width in range(upper, 0, -1):
                source = " ".join(words[index:index + width])
                alias = self.aliases.get(source)
                target = alias or source
                available_gloss = self.available.get(target)
                if available_gloss is not None:
                    segment = self._segment(
                        source,
                        available_gloss,
                        available=True,
                        alias=alias is not None,
                    )
                    if alias is not None:
                        aliases_applied.append({
                            "input": source,
                            "gloss": available_gloss,
                        })
                    index += width
                    break

                if source in self.lexicon and unsupported_segment is None:
                    unsupported_segment = self._segment(
                        source, None, available=False
                    )

            if segment is None and unsupported_segment is not None:
                segment = unsupported_segment
                index += len(segment["text"].split())

            if segment is None:
                word = words[index]
                segment = self._segment(word, None, available=False)
                index += 1
            segments.append(segment)

        applied_rules = []
        self._apply_social_formula(segments, applied_rules)
        self._apply_frequency_order(segments, applied_rules)
        self._apply_negative_order(segments, applied_rules)
        self._apply_question_order(segments, applied_rules)
        self._apply_time_order(segments, applied_rules)

        glosses = [segment["gloss"] for segment in segments if segment["gloss"]]
        unmatched = [segment["text"] for segment in segments if not segment["gloss"]]
        unrecognized = [
            segment["text"] for segment in segments
            if not segment["gloss"] and not segment["known"]
        ]
        return {
            "gloss_sequence": glosses,
            "unmatched_tokens": unmatched,
            "unrecognized_tokens": unrecognized,
            "aliases_applied": aliases_applied,
            "applied_rules": applied_rules,
        }

    def _segment(self, text: str, gloss: Optional[str], available: bool, alias=False):
        lexical = self.lexicon.get(normalize_gloss_lookup_text(gloss or text), {})
        return {
            "text": text,
            "gloss": gloss if available else None,
            "available": available,
            "known": bool(lexical) or alias,
            "pos": lexical.get("pos", ""),
            "subcat": lexical.get("subcat", ""),
        }

    @staticmethod
    def _record(rule_id: str, description: str, applied_rules: list) -> None:
        applied_rules.append({
            "rule_id": rule_id,
            "taxonomy": "heuristic",
            "description": description,
        })

    def _apply_social_formula(self, segments: list, applied_rules: list) -> None:
        for index, segment in enumerate(segments[:-3]):
            if segment["text"] != "cảm ơn":
                continue
            recipient, auxiliary, action = segments[index + 1:index + 4]
            if (
                segment["gloss"]
                and recipient["pos"] in ("PRON", "NOUN")
                and auxiliary["text"] == "đã"
                and action["pos"] == "VERB"
                and recipient["gloss"]
                and action["gloss"]
            ):
                del segments[index + 2]
                self._record(
                    "R_S2G_THANKS",
                    "Drops Vietnamese perfective auxiliary in the thanks + recipient + action sign sequence.",
                    applied_rules,
                )
                return

    def _apply_frequency_order(self, segments: list, applied_rules: list) -> None:
        for index in range(len(segments) - 1):
            current, following = segments[index:index + 2]
            if (
                current["subcat"] == "frequency"
                and following["pos"] in ("VERB", "ADJ")
                and current["gloss"]
                and following["gloss"]
            ):
                segments[index], segments[index + 1] = following, current
                self._record(
                    "R_S2G_FREQUENCY",
                    "Moves a frequency adverb after its available predicate.",
                    applied_rules,
                )
                return

    def _apply_negative_order(self, segments: list, applied_rules: list) -> None:
        for index in range(len(segments) - 1):
            current, following = segments[index:index + 2]
            if (
                current["pos"] == "NEG"
                and following["pos"] in ("VERB", "ADJ")
                and current["gloss"]
                and following["gloss"]
            ):
                segments[index], segments[index + 1] = following, current
                self._record(
                    "R_S2G_NEGATION",
                    "Moves Vietnamese pre-predicate negation after the available predicate.",
                    applied_rules,
                )
                return

    def _apply_question_order(self, segments: list, applied_rules: list) -> None:
        question_indices = [
            index for index, segment in enumerate(segments)
            if segment["pos"] == "Q_MARKER" and segment["gloss"]
        ]
        if question_indices and question_indices[-1] != len(segments) - 1:
            question_segments = [segments[index] for index in question_indices]
            segments[:] = [
                segment for index, segment in enumerate(segments)
                if index not in question_indices
            ] + question_segments
            self._record(
                "R_S2G_WH_FINAL",
                "Places available wh-question glosses at the end of the sequence.",
                applied_rules,
            )

    def _apply_time_order(self, segments: list, applied_rules: list) -> None:
        time_indices = [
            index for index, segment in enumerate(segments)
            if segment["pos"] == "TIME" and segment["gloss"]
        ]
        if time_indices and time_indices != list(range(len(time_indices))):
            time_segments = [segments[index] for index in time_indices]
            segments[:] = [
                segment for index, segment in enumerate(segments)
                if index not in time_indices
            ]
            segments[0:0] = time_segments
            self._record(
                "R_S2G_TIME_TOPIC",
                "Fronts available time expressions as a topic-time heuristic.",
                applied_rules,
            )
