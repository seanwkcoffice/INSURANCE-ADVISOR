"""
COILO Insurance Social Media Content Generator

Implements the Master COILO Prompt framework using the Claude API
to generate structured social media content for a Malaysian insurance agency.

Workflow (matches the AI-Powered Insurance Content Creation Workflow diagram):
  Step 1   — 7-day content calendar (Phase 1)
  Step 2   — Ready-to-publish caption for a specific calendar day (Phase 2)
  Step 3.1 — Detailed image prompt for static posts (DALL-E / Midjourney)
  Step 3.2 — First-person 30-60 second Reels/TikTok video script
  Step 4   — Post to social media (Instagram, Facebook, LinkedIn, TikTok)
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
- **Format:** Short paragraphs (2-3 lines max), conversational flow, no jargon
- **Visual Standard:** Image prompts must be human-centric and positive — no fear imagery, no tragedy, no hospital drama
- **Video Constraint:** Scripts must be 30-60 seconds, first person ("I", "you"), vertical Reels/TikTok style

## O — Output Phases

### Phase 1 — 7-Day Content Calendar
Produce a markdown table with columns:
| Day | Theme | Post Type | Caption Hook | Visual Direction |

### Phase 2 — Ready-to-Publish Caption
Include:
- Emojis woven throughout (not clumped at the end)
- Hook-Value-CTA structure clearly visible
- 5-10 hashtags mixing broad (#Insurance #Malaysia) and niche (#ChildEducationFund #MedicalCard) terms

### Phase 3 — Creative Asset
**Option A — Image Prompt (for DALL-E / Midjourney):**
- Specific human scene with warm, authentic lighting
- Describe composition, mood, and style (e.g. "documentary-style photography, natural light")
- Positive, aspirational, no medical equipment or crisis scenarios

**Option B — Video Script (30-60 seconds):**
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

# Higher budget for complex planning; lower for creative output tasks.
THINKING_DEEP = {"type": "enabled", "budget_tokens": 8000}
THINKING_LIGHT = {"type": "enabled", "budget_tokens": 4000}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stream_to_console(
    client: anthropic.Anthropic,
    user_message: str,
    max_tokens: int = 2048,
    thinking: dict | None = None,
) -> str:
    """Send a message and stream the response to stdout, returning the full text."""
    kwargs: dict = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "system": SYSTEM_BLOCK,
        "messages": [{"role": "user", "content": user_message}],
    }
    if thinking:
        kwargs["thinking"] = thinking

    collected: list[str] = []
    with client.messages.stream(**kwargs) as stream:  # type: ignore[arg-type]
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


def _prompt_input(label: str) -> str:
    return input(f"\n{label}: ").strip()


# ---------------------------------------------------------------------------
# Step generators
# ---------------------------------------------------------------------------

def step1_calendar(client: anthropic.Anthropic, focus_theme: str | None = None) -> str:
    """Step 1 — Generate a 7-day content calendar."""
    _header("STEP 1 — 7-Day Content Calendar")
    msg = "Generate a Phase 1 seven-day content calendar in markdown table format."
    if focus_theme:
        msg += f" Centre the week around the theme: {focus_theme}."
    return _stream_to_console(client, msg, max_tokens=3000, thinking=THINKING_DEEP)


def step2_caption(
    client: anthropic.Anthropic,
    topic: str,
    day: int | None = None,
) -> str:
    """Step 2 — Generate a ready-to-publish social media caption."""
    day_label = f" (Day {day} from calendar)" if day else ""
    _header(f"STEP 2 — Caption: {topic}{day_label}")
    msg = (
        f"Generate a Phase 2 ready-to-publish social media caption about: \"{topic}\""
        + (f" for Day {day} of the content calendar" if day else "")
        + ". Follow the Hook-Value-CTA structure, include emojis throughout,"
          " and end with relevant hashtags."
    )
    return _stream_to_console(client, msg, max_tokens=1024, thinking=THINKING_LIGHT)


def step3a_image_prompt(client: anthropic.Anthropic, topic: str) -> str:
    """Step 3.1 — Generate a detailed image prompt for DALL-E / Midjourney (static post)."""
    _header(f"STEP 3.1 — Image Prompt: {topic}")
    msg = (
        f"Generate a Phase 3 Option A detailed image prompt for DALL-E or Midjourney "
        f"to accompany a post about: \"{topic}\". "
        "Make it human-centric, warm, aspirational — no hospital scenes or fear-based imagery."
    )
    return _stream_to_console(client, msg, max_tokens=512, thinking=THINKING_LIGHT)


def step3b_video_script(client: anthropic.Anthropic, topic: str) -> str:
    """Step 3.2 — Generate a 30-60 second first-person Reels/TikTok script."""
    _header(f"STEP 3.2 — Video Script: {topic}")
    msg = (
        f"Generate a Phase 3 Option B first-person video script (30-60 seconds) "
        f"for Instagram Reels / TikTok about: \"{topic}\". "
        "Mark sections clearly as [HOOK], [VALUE], and [CTA]. Write for spoken delivery, not reading."
    )
    return _stream_to_console(client, msg, max_tokens=512, thinking=THINKING_LIGHT)


# ---------------------------------------------------------------------------
# Interactive full workflow (mirrors the diagram)
# ---------------------------------------------------------------------------

def run_workflow(client: anthropic.Anthropic) -> None:
    """
    Walk through the complete AI-Powered Insurance Content Creation Workflow
    interactively, matching the four-step diagram:
      1 -> Calendar  2 -> Caption  3 -> Image or Reel  4 -> Post reminder
    """
    print("\n" + "=" * 60)
    print("  AI-Powered Insurance Content Creation Workflow")
    print("  Malaysia | COILO Framework")
    print("=" * 60)

    # Step 1 — Calendar
    theme = _prompt_input("Step 1 — Weekly focus theme (Enter to skip)")
    step1_calendar(client, focus_theme=theme or None)

    # Step 2 — Caption
    day_raw = _prompt_input("Step 2 — Which calendar day to focus on? (1-7, Enter to skip)")
    day = int(day_raw) if day_raw.isdigit() and 1 <= int(day_raw) <= 7 else None
    topic = _prompt_input("         Post topic / theme")
    step2_caption(client, topic=topic, day=day)

    # Step 3 — Post type branch
    post_type = _prompt_input("Step 3 — Post type: enter 'static' or 'reel'").lower()
    if post_type == "reel":
        step3b_video_script(client, topic=topic)
    else:
        step3a_image_prompt(client, topic=topic)

    # Step 4 — Reminder
    _header("STEP 4 — Post to Social Media")
    print("  Your content is ready. Platforms: Instagram, Facebook, LinkedIn, TikTok")
    print("  Copy the caption and image/script above and schedule your post.\n")


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_demo(client: anthropic.Anthropic) -> None:
    """Run a full demonstration of all steps with a sample topic."""
    sample_topic = "Why every parent in Malaysia needs a child education savings plan"

    print("\n" + "  COILO Insurance Social Media Content Generator".center(60))
    print("  Malaysia | AI-Powered Workflow Demo".center(60))

    step1_calendar(client, focus_theme="Protecting your family's future")
    step2_caption(client, topic=sample_topic, day=1)
    step3a_image_prompt(client, topic=sample_topic)
    step3b_video_script(client, topic=sample_topic)

    print("\n" + "  Demo complete — all steps generated.".center(60) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="COILO Insurance Social Media Content Generator (Malaysia)"
    )
    sub = parser.add_subparsers(dest="command")

    # workflow — interactive end-to-end
    sub.add_parser(
        "workflow",
        help="Interactive end-to-end content creation workflow (Steps 1-4)",
    )

    # demo — non-interactive with sample data
    sub.add_parser("demo", help="Run a full demo of all steps with sample data")

    # calendar — Step 1
    cal = sub.add_parser("calendar", help="Generate a 7-day content calendar (Step 1)")
    cal.add_argument("--theme", help="Optional weekly focus theme")

    # caption — Step 2
    cap = sub.add_parser("caption", help="Generate a social media caption (Step 2)")
    cap.add_argument("topic", help="Post topic")
    cap.add_argument(
        "--day",
        type=int,
        choices=range(1, 8),
        metavar="DAY",
        help="Day number from the content calendar (1-7)",
    )

    # image — Step 3.1 (static post)
    img = sub.add_parser(
        "image",
        help="Generate an image prompt for DALL-E/Midjourney (Step 3.1 — static post)",
    )
    img.add_argument("topic", help="Post topic")

    # script — Step 3.2 (reel)
    scr = sub.add_parser(
        "script",
        help="Generate a 30-60s Reels/TikTok video script (Step 3.2 — reel)",
    )
    scr.add_argument("topic", help="Post topic")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    client = anthropic.Anthropic()

    if args.command == "workflow":
        run_workflow(client)
    elif args.command == "demo" or args.command is None:
        run_demo(client)
    elif args.command == "calendar":
        step1_calendar(client, focus_theme=getattr(args, "theme", None))
    elif args.command == "caption":
        step2_caption(client, topic=args.topic, day=getattr(args, "day", None))
    elif args.command == "image":
        step3a_image_prompt(client, topic=args.topic)
    elif args.command == "script":
        step3b_video_script(client, topic=args.topic)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
