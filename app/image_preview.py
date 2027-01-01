"""Local preview CLI for generated editorial illustrations.

This tool never publishes to Telegram and never writes to the bot database.

Examples::

    # Show the safe English image prompt without calling the image service
    python -m app.image_preview --item 42 --prompt-only

    # Generate and save a preview image for an existing database item
    python -m app.image_preview --item 42 --out /tmp/preview.png

    # Generate from ad-hoc text without a database
    python -m app.image_preview --title "..." --text "..." --out /tmp/preview.png
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Any, Mapping

from .config import ConfigError, Settings, load_settings
from .db import Database
from .images import (
    generate_image,
    validate_generated_image,
    write_image_prompt,
)
from .llm import LLMClient
from .redaction import sanitize_text
from .repository import Repository
from .sources import ImageError

log = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.image_preview",
        description="Preview a safe generated editorial illustration without publishing.",
    )
    parser.add_argument("--item", type=int, default=None, help="existing item id from SQLite")
    parser.add_argument("--title", default="", help="ad-hoc news title (when --item is not used)")
    parser.add_argument("--text", default="", help="ad-hoc news text (when --item is not used)")
    parser.add_argument("--category", default="", help="optional category for ad-hoc text")
    parser.add_argument("--out", default="", help="output image path (required unless --prompt-only)")
    parser.add_argument("--prompt-only", action="store_true", help="print the safe prompt and exit")
    parser.add_argument("--base-dir", default=None, help="project directory (default: auto)")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--env", default=None, help="path to .env")
    return parser


def _load_item(settings: Settings, item_id: int) -> Mapping[str, Any]:
    db_path = Path(settings.db_path)
    if not db_path.exists():
        raise ValueError("database file not found")
    db = Database(db_path, readonly=True)
    try:
        row = Repository(db, secrets=settings.secrets()).get_item(item_id)
    finally:
        db.close()
    if row is None:
        raise ValueError(f"item #{item_id} not found")
    return row


async def run_preview(
    settings: Settings,
    item: Mapping[str, Any],
    *,
    out_path: str = "",
    prompt_only: bool = False,
    llm: Any | None = None,
    client: Any | None = None,
) -> tuple[int, str]:
    """Run one preview; returns (exit_code, message). Never raises ImageError."""
    if llm is None and settings.chain:
        llm = LLMClient.from_settings(settings)
    prompt_result = await write_image_prompt(llm, item, context="image_preview")
    if prompt_result.prompt is None:
        return 3, "scene skipped: story marked sensitive or unsafe; no image generated"
    if prompt_only:
        return 0, f"scene_source={prompt_result.source}\n{prompt_result.prompt}"
    if not out_path:
        return 2, "--out is required unless --prompt-only is used"
    if not settings.image_gen.enabled:
        reason = settings.image_gen.disabled_reason or "not configured"
        return 2, f"image generation disabled: {reason}"
    try:
        raw, mime = await generate_image(settings.image_gen, prompt_result.prompt, client=client)
        width, height = validate_generated_image(
            raw, mime, max_bytes=settings.image_max_bytes, size=settings.image_gen.size,
        )
    except ImageError as exc:
        return 1, f"image generation failed: {exc}"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    return 0, (
        f"saved preview: {out} | mime={mime} | bytes={len(raw)} | "
        f"dims={width}x{height} | scene_source={prompt_result.source}"
    )


async def _cli() -> int:
    args = _parser().parse_args()
    try:
        settings = load_settings(
            base_dir=args.base_dir, env_file=args.env, config_file=args.config
        )
        settings.validate()
    except ConfigError as exc:
        print(f"config error: {sanitize_text(str(exc))}")
        return 2
    try:
        if args.item is not None:
            item: Mapping[str, Any] = _load_item(settings, args.item)
        else:
            if not args.title.strip() and not args.text.strip():
                print("provide --item ID or --title/--text")
                return 2
            item = {
                "id": 0,
                "title": args.title,
                "summary": args.text,
                "category": args.category,
            }
    except ValueError as exc:
        print(str(exc))
        return 2
    code, message = await run_preview(
        settings, item, out_path=args.out, prompt_only=args.prompt_only,
    )
    print(sanitize_text(message, settings.secrets()))
    return code


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(asyncio.run(_cli()))
