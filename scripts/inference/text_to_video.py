"""Simple Text‑to‑Video demo endpoint.

For the MVP we map any incoming Vietnamese text to a placeholder video.
In a full implementation this would:
  1. Translate text → gloss (seq2seq model).
  2. Lookup or generate a pose sequence for each gloss.
  3. Render the pose sequence into a video (avatar or 3‑D model).

Here we just return the same short demo video for any request.
"""
import os
from pathlib import Path

PLACEHOLDER_VIDEO = Path(__file__).resolve().parents[2] / "frontend" / "static" / "placeholder.mp4"

def ensure_placeholder():
    """Create a 3‑second colour video with overlaid text if it does not exist.
    Uses moviepy, which is available in the sandbox (pip install moviepy).
    """
    if PLACEHOLDER_VIDEO.exists():
        return
    try:
        from moviepy.editor import ColorClip, TextClip, CompositeVideoClip
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "moviepy"])
        from moviepy.editor import ColorClip, TextClip, CompositeVideoClip
    # 3‑second blue background
    bg = ColorClip(size=(640, 360), color=(30, 144, 255), duration=3)
    txt = TextClip("Demo video", fontsize=48, color='white').set_position('center').set_duration(3)
    video = CompositeVideoClip([bg, txt])
    video.write_videofile(str(PLACEHOLDER_VIDEO), fps=24, codec='libx264', audio=False, verbose=False, logger=None)

if __name__ == "__main__":
    ensure_placeholder()
    print(f"Placeholder video ready at {PLACEHOLDER_VIDEO}")
