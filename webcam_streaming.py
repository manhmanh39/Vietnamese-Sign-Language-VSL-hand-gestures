from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
from threading import RLock
import time
from typing import Callable, Deque, Dict, Optional, Tuple

import numpy as np


@dataclass
class _Session:
    history: Deque[Optional[Tuple[str, float]]] = field(default_factory=deque)
    current_gloss: Optional[str] = None
    last_emitted: Optional[str] = None
    missed_updates: int = 0
    updated_at: float = field(default_factory=time.monotonic)


class WebcamStreamSmoother:
    def __init__(
        self,
        confidence_threshold: float = 0.30,
        min_votes: int = 2,
        window_size: int = 5,
        release_after_misses: int = 2,
        max_sessions: int = 128,
        session_ttl_seconds: float = 300.0,
    ):
        if window_size < 1 or min_votes < 1 or min_votes > window_size:
            raise ValueError("Smoother window_size and min_votes must be positive and compatible.")
        self.confidence_threshold = confidence_threshold
        self.min_votes = min_votes
        self.window_size = window_size
        self.release_after_misses = release_after_misses
        self.max_sessions = max_sessions
        self.session_ttl_seconds = session_ttl_seconds
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._lock = RLock()

    def update(self, session_id: str, prediction: Dict) -> Dict:
        if not session_id:
            raise ValueError("session_id must not be empty.")

        now = time.monotonic()
        with self._lock:
            self._expire_sessions(now)
            session = self._sessions.get(session_id)
            if session is None:
                session = _Session(history=deque(maxlen=self.window_size))
                self._sessions[session_id] = session
            else:
                self._sessions.move_to_end(session_id)
            session.updated_at = now

            gloss = str(prediction.get("gloss") or "")
            confidence = float(prediction.get("confidence") or 0.0)
            threshold = float(
                prediction.get("abstention_threshold", self.confidence_threshold)
            )
            accepted = (
                prediction.get("status") == "recognized"
                and bool(gloss)
                and confidence >= threshold
            )
            if accepted:
                session.history.append((gloss, confidence))
                session.missed_updates = 0
            else:
                session.history.append(None)
                session.missed_updates += 1
                if session.missed_updates >= self.release_after_misses:
                    session.history.clear()
                    session.current_gloss = None
                    session.last_emitted = None

            votes: Dict[str, list[float]] = {}
            for item in session.history:
                if item is not None:
                    votes.setdefault(item[0], []).append(item[1])

            winner = None
            if votes:
                winner = max(
                    votes,
                    key=lambda key: (len(votes[key]), sum(votes[key]) / len(votes[key])),
                )
            stable = (
                winner
                if winner is not None and len(votes[winner]) >= self.min_votes
                else None
            )
            emitted = None
            if stable is not None:
                session.current_gloss = stable
                if stable != session.last_emitted:
                    emitted = stable
                    session.last_emitted = stable
            elif session.missed_updates >= self.release_after_misses:
                session.current_gloss = None
                session.last_emitted = None

            return {
                "status": "recognized" if session.current_gloss else "uncertain",
                "stable_gloss": session.current_gloss,
                "emitted_gloss": emitted,
                "candidate_gloss": gloss or None,
                "stability_votes": len(votes.get(session.current_gloss, []))
                if session.current_gloss
                else 0,
                "history_size": len(session.history),
            }

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def _expire_sessions(self, now: float) -> None:
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.updated_at > self.session_ttl_seconds
        ]
        for session_id in expired:
            del self._sessions[session_id]
        while len(self._sessions) >= self.max_sessions:
            self._sessions.popitem(last=False)


class WebcamPoseSessionCache:
    def __init__(
        self,
        tracker_factory: Callable[[], object],
        frame_extractor: Callable[[object, np.ndarray], np.ndarray],
        tracker_closer: Callable[[object], None],
        max_sessions: int = 4,
        max_frames_per_session: int = 64,
        session_ttl_seconds: float = 300.0,
    ):
        if max_sessions < 1 or max_frames_per_session < 1:
            raise ValueError("Pose cache limits must be positive.")
        self.tracker_factory = tracker_factory
        self.frame_extractor = frame_extractor
        self.tracker_closer = tracker_closer
        self.max_sessions = max_sessions
        self.max_frames_per_session = max_frames_per_session
        self.session_ttl_seconds = session_ttl_seconds
        self._sessions: OrderedDict[str, Dict] = OrderedDict()
        self._lock = RLock()

    def update(self, session_id: str, frames_rgb: np.ndarray) -> Tuple[np.ndarray, int]:
        if not session_id:
            raise ValueError("session_id must not be empty.")
        if len(frames_rgb) == 0:
            raise ValueError("At least one RGB frame is required.")

        now = time.monotonic()
        with self._lock:
            self._expire_sessions(now)
            session = self._sessions.get(session_id)
            if session is None:
                while len(self._sessions) >= self.max_sessions:
                    _, expired = self._sessions.popitem(last=False)
                    self.tracker_closer(expired["tracker"])
                session = {
                    "tracker": self.tracker_factory(),
                    "frames": OrderedDict(),
                    "updated_at": now,
                }
                self._sessions[session_id] = session
            else:
                self._sessions.move_to_end(session_id)
                session["updated_at"] = now

            keypoints = []
            new_frames = 0
            for frame in frames_rgb:
                digest = hashlib.sha256()
                digest.update(str(frame.shape).encode("ascii"))
                digest.update(frame.tobytes())
                key = digest.digest()
                landmarks = session["frames"].get(key)
                if landmarks is None:
                    landmarks = np.asarray(
                        self.frame_extractor(session["tracker"], frame),
                        dtype=np.float32,
                    )
                    if landmarks.shape != (75, 3):
                        raise ValueError(
                            "Pose frame extractor must return keypoints with shape (75, 3)."
                        )
                    session["frames"][key] = landmarks
                    new_frames += 1
                else:
                    session["frames"].move_to_end(key)
                keypoints.append(landmarks)

            while len(session["frames"]) > self.max_frames_per_session:
                session["frames"].popitem(last=False)
            return np.stack(keypoints), new_frames

    def reset(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is not None:
                self.tracker_closer(session["tracker"])

    def _expire_sessions(self, now: float) -> None:
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session["updated_at"] > self.session_ttl_seconds
        ]
        for session_id in expired:
            session = self._sessions.pop(session_id)
            self.tracker_closer(session["tracker"])
