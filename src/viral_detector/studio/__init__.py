"""Manual clip studio: an editable spec per clip and a renderer that turns it into video.

The AI pipeline writes the first spec for each clip; the dashboard's Studio view edits it
(trim on words, cut out words, caption fixes and style, framing, title) and re-renders.
The source video is never modified, and every saved spec is kept so edits can be undone.
"""
