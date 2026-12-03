# Monetization and licensing notes (faceless, synthetic-voice, AI-assisted videos)

Researched 2026-12-03. Re-check the linked pages before relying on them; policies change.

## What YouTube pays for (YouTube Partner Program)
- **"Inauthentic content"** (renamed from "repetitious content", July 2025; clarified 16 July 2026) is the main risk.
  It covers mass-produced, generic, repetitive or template-based videos, including content that AI, CGI or templates make with little variation.
  Two other types in the July 2026 clarification: content built to be distressing or emotionally manipulative, and AI personas of real people on finance, legal or medical topics.
  A channel with too much of any of these can lose monetization. "Too much" is not defined.
- **Eligible:** shared intro/outro, shared format, if each video has its own storyline, focus or concept. Series channels are fine.
- **Not eligible:** near-identical videos, the same situation/outcome repeated from a template, slideshows or scrolling text with little substance, AI content with no creator insight.
- **Reused content:** needs significant original commentary or change. Applies even when you have permission.
- Faceless is allowed. Synthetic voice is allowed. What matters is original value per video, not the tools.

Sources: [Monetization policies](https://support.google.com/youtube/answer/1311392), [TechCrunch, 20 Jul 2026](https://techcrunch.com/2026/07/20/youtube-clarifies-policies-around-ai-slop-and-upsetting-videos/), [Tubefilter](https://www.tubefilter.com/2026/07/13/youtube-inauthentic-content-monetization-policy-update/).

## Disclosure of altered or synthetic content
- Required when content is realistic and AI-made or meaningfully altered: a real person made to say or do something, altered real events or places, a realistic scene that did not happen, or music that is the main focus.
- **Not required:** clearly unrealistic or animated content (our stylized 3D scenes), captions, upscaling, audio repair, cloning your own voice, using AI for scripts, titles, thumbnails or ideas.
- Disclosure does not limit reach or monetization.
- Our pipeline is stylized 3D animation with synthesized sound: normally no label needed. Add the label if a video ever includes a realistic voice of a real person or realistic footage.

Source: [Disclosing use of altered or synthetic content](https://support.google.com/youtube/answer/14328491).

## What this means for our pipeline
1. **Vary every video.** Different script, shot list, scene, camera and narration. Reuse the engine and template, never the story. Put a variety check in the shot-list generator before scale-up.
2. **Add real narration with a point of view** (Kokoro voiceover and captions in `audio.py`); silent loops of one scene are the highest-risk shape.
3. **No real people's likeness or voice.** Characters are original; the voice is Kokoro (Apache-2.0 model).
4. **Avoid distress/shock bait** and avoid finance/legal/medical advice from an AI persona.
5. **Keep a per-video record** (shot list, script, licence list) so a manual review can be answered quickly.

## Asset licences
- **Sound and music:** generated in `audio.py` (original, no attribution). If CC0 packs are added later, record source and licence in `licences.json`; only CC0/Unlicense/public-domain/original.
- **3D props:** CC0 packs only (see `check_licenses.py`).
- **Voice:** Kokoro-82M, Apache-2.0. Model files are fetched in CI from the kokoro-onnx release page; do not commit them.
- **YouTube Content ID:** original synthesized audio avoids claims; do not use commercial music.

## Other platforms (not researched in depth)
TikTok, Instagram and Facebook have their own AI-label and originality rules; check before cross-posting.
