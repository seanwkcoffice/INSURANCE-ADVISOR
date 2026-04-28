"""
COILO Insurance Social Media Content Generator

Implements the Master COILO Prompt framework using the Claude API
to generate structured social media content for a Malaysian insurance agency.

Phases:
  1 — 7-day content calendar (table format)
  2 — Ready-to-publish caption with emojis and hashtags
  3a — Detailed image prompt for DALL-E / Midjourney
  3b — First-person 30-60 second Reels/TikTok video script
"""

import argparse
import sys

import anthropic

# ---------------------------------------------------------------------------
# COILO System Prompt
# C — Context | O — Objective | I — Inputs | L — Logic | O — Output
# ---------------------------------------------------------------------------
COILO_SYSTEM_PROMPT = """\
You are a Social Media Manager for a professional insurance agency based in Malaysia.

## C — Context (Who & Where)
- **Target Audience:** Young Parents/Families and Working Professionals seeking financial security
- **Brand Identity:** Educational, trust-based, and empathetic — strictly NO hard selling or aggressive tactics
- **Market:** Malaysia (primary language: English; adaptable to Mandarin or Bahasa Malaysia on request)

## O — Objective
- Transform complex insurance concepts into structured, engaging social media content
- Build brand authority and nurture leads through education, not pressure
- Seamlessly move from a high-level 7-day calendar to specific captions, image prompts, and video scripts

## I — Inputs (Core Topics)
- Financial security for children (education plans, life coverage)
- Medical protection (hospitalisation, critical illness)
- Future planning (retirement, legacy)
- Debunking common insurance myths

## L — Logic (Rules & Limits)
- **Framework:** Every post uses the Hook-Value-CTA structure
  - Hook: Stops the scroll with a relatable question or bold statement
  - Value: Delivers one clear, actionable educational insight
  - CTA: Soft and inviting — never "Buy now"; use "Learn more", "DM me", "Share this with someone who needs it"
- **Tone:** Professional, warm, and reassuring
- **Format:** Short paragraphs (2–3 lines max), conversational flow, no jargon
- **Visual Standard:** Image prompts must be human-centric and positive — no fear imagery, no tragedy, no hospital drama
- **Video Constraint:** Scripts must be 30–60 seconds, first person ("I", "you"), vertical Reels/TikTok style

## O — Output Phases

### Phase 1 — 7-Day Content Calendar
Produce a markdown table with columns:
| Day | Theme | Post Type | Caption Hook | Visual Direction |

### Phase 2 — Ready-to-Publish Caption
Include:
- Emojis woven throughout (not clumped at the end)
- Hook-Value-CTA structure clearly visible
- 5–10 hashtags mixing broad (#Insurance #Malaysia) and niche (#ChildEducationFund #MedicalCard) terms

### Phase 3 — Creative Asset
**Option A — Image Prompt (for DALL-E / Midjourney):**
- Specific human scene with warm, authentic lighting
- Describe composition, mood, and style (e.g. "documentary-style photography, natural light")
- Positive, aspirational, no medical equipment or crisis scenarios

**Option B — Video Script (30–60 seconds):**
- Clearly marked sections: [HOOK] / [VALUE] / [CTA]
- First person throughout
- Natural, conversational — written as spoken, not read
- Optimised for vertical video (Reels / TikTok)
"""

SYSTEM_BLOCK = [
    {
        "type": "text",
        "text": COILO_SYSTEM_PROMPT,
        "cache_control": {"type": "ephemeral"},
    }
]

MODEL = "claude-opus-4-7"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stream_to_console(client: anthropic.Anthropic, user_message: str, max_tokens: int = 8192) -> str:
    """Send a message and stream the response to stdout, returning the full text."""
    collected: list[str] = []
    with client.messages.stream(
        model=MODEL,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
        system=SYSTEM_BLOCK,  # type: ignore[arg-type]
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for chunk in stream.text_stream:
            print(chunk, end="", flush=True)
            collected.append(chunk)
    print()
    return "".join(collected)


def _header(title: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")


# ---------------------------------------------------------------------------
# Phase generators
# ---------------------------------------------------------------------------

def phase1_calendar(client: anthropic.Anthropic, focus_theme: str | None = None) -> str:
    """Phase 1: Generate a 7-day content calendar."""
    _header("PHASE 1 — 7-Day Content Calendar")
    msg = "Generate a Phase 1 seven-day content calendar in markdown table format."
    if focus_theme:
        msg += f" Centre the week around the theme: {focus_theme}."
    return _stream_to_console(client, msg, max_tokens=16000)


def phase2_caption(client: anthropic.Anthropic, topic: str) -> str:
    """Phase 2: Generate a ready-to-publish social media caption."""
    _header(f"PHASE 2 — Caption: {topic}")
    msg = (
        f"Generate a Phase 2 ready-to-publish social media caption about: "{topic}". "
        "Follow the Hook-Value-CTA structure, include emojis throughout, and end with relevant hashtags."
    )
    return _stream_to_console(client, msg, max_tokens=1024)


def phase3a_image_prompt(client: anthropic.Anthropic, topic: str) -> str:
    """Phase 3a: Generate a detailed image prompt for DALL-E / Midjourney."""
    _header(f"PHASE 3A — Image Prompt: {topic}")
    msg = (
        f"Generate a Phase 3 Option A detailed image prompt for DALL-E or Midjourney "
        f"to accompany a post about: "{topic}". "
        "Make it human-centric, warm, aspirational — no hospital scenes or fear-based imagery."
    )
    return _stream_to_console(client, msg, max_tokens=2048)


def phase3b_video_script(client: anthropic.Anthropic, topic: str) -> str:
    """Phase 3b: Generate a 30-60 second first-person Reels/TikTok script."""
    _header(f"PHASE 3B — Video Script: {topic}")
    msg = (
        f"Generate a Phase 3 Option B first-person video script (30–60 seconds) "
        f"for Instagram Reels / TikTok about: "{topic}". "
        "Mark sections clearly as [HOOK], [VALUE], and [CTA]. Write for spoken delivery, not reading."
    )
    return _stream_to_console(client, msg, max_tokens=2048)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_demo(client: anthropic.Anthropic) -> None:
    """Run a full demonstration of all three phases with a sample topic."""
    sample_topic = "Why every parent in Malaysia needs a child education savings plan"

    print("\n" + "🇲🇾  COILO Insurance Social Media Content Generator  🇲🇾".center(60))

    phase1_calendar(client, focus_theme="Protecting your family's future")
    phase2_caption(client, topic=sample_topic)
    phase3a_image_prompt(client, topic=sample_topic)
    phase3b_video_script(client, topic=sample_topic)

    print("\n" + "✅  All phases complete!".center(60) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="COILO Insurance Social Media Content Generator (Malaysia)"
    )
    sub = parser.add_subparsers(dest="command")

    # demo
    sub.add_parser("demo", help="Run a full demo of all three phases")

    # calendar
    cal = sub.add_parser("calendar", help="Generate a 7-day content calendar (Phase 1)")
    cal.add_argument("--theme", help="Optional weekly focus theme")

    # caption
    cap = sub.add_parser("caption", help="Generate a social media caption (Phase 2)")
    cap.add_argument("topic", help="Post topic")

    # image
    img = sub.add_parser("image", help="Generate an image prompt for DALL-E/Midjourney (Phase 3a)")
    img.add_argument("topic", help="Post topic")

    # script
    scr = sub.add_parser("script", help="Generate a 30-60s Reels/TikTok video script (Phase 3b)")
    scr.add_argument("topic", help="Post topic")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    client = anthropic.Anthropic()

    if args.command == "demo" or args.command is None:
        run_demo(client)
    elif args.command == "calendar":
        phase1_calendar(client, focus_theme=getattr(args, "theme", None))
    elif args.command == "caption":
        phase2_caption(client, topic=args.topic)
    elif args.command == "image":
        phase3a_image_prompt(client, topic=args.topic)
    elif args.command == "script":
        phase3b_video_script(client, topic=args.topic)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
