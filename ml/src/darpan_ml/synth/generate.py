"""Sample generators (receipts and eight screenshot classes) and the dataset writer."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal

from faker import Faker
from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from darpan.schema import DarpanDoc
from darpan_ml.synth import screens
from darpan_ml.synth.render import GENERATOR, Capture, Renderer, build_doc, words_filter

Kind = Literal[
    "receipt",
    "chat",
    "web_page",
    "mobile_app",
    "code_ide",
    "dashboard_chart",
    "payment_confirmation",
    "dialog_error",
    "spreadsheet",
]
KINDS: tuple[Kind, ...] = (
    "receipt",
    "chat",
    "web_page",
    "mobile_app",
    "code_ide",
    "dashboard_chart",
    "payment_confirmation",
    "dialog_error",
    "spreadsheet",
)

_ENV = Environment(
    loader=PackageLoader("darpan_ml.synth", "templates"),
    autoescape=select_autoescape(["html", "j2"]),
    undefined=StrictUndefined,
)
_ENV.filters["words"] = words_filter

_GOODS = (
    "Basmati Rice 1kg",
    "Toor Dal 500g",
    "Whole Wheat Atta",
    "Sunflower Oil 1L",
    "Masala Chai",
    "Paneer 200g",
    "Curd 400g",
    "Brown Bread",
    "Butter 100g",
    "Mixed Fruit Jam",
    "Green Tea",
    "Notebook A5",
    "Ball Pen Blue",
    "Pencil Box",
    "USB Cable",
    "Phone Cover",
    "Hand Soap",
    "Shampoo 180ml",
    "Toothpaste",
    "Detergent 1kg",
    "Plain Dosa",
    "Masala Dosa",
    "Veg Biryani",
    "Filter Coffee",
    "Samosa",
    "Mango Lassi",
    "Idli Plate",
    "Chole Bhature",
    "Paratha",
    "Cold Drink",
    "Biscuits Pack",
    "Chocolate Bar",
    "Almonds 250g",
    "Honey 500g",
    "Tomato Ketchup",
    "Pasta 500g",
)
_PAYMENTS = ("Paid by Cash", "Paid by Card ****", "Paid by UPI", "Paid by Wallet")
_FOOTERS = ("Thank you, visit again!", "Goods once sold are not returned", "Have a nice day")
_FONTS = ("'Courier New', monospace", "Arial, sans-serif", "Georgia, serif", "monospace")
_CHAT_WORDS = [
    "ok",
    "sure",
    "thanks",
    "please",
    "send",
    "me",
    "the",
    "details",
    "tomorrow",
    "morning",
    "meeting",
    "is",
    "at",
    "noon",
    "can",
    "you",
    "call",
    "when",
    "free",
    "today",
    "got",
    "it",
    "will",
    "reach",
    "soon",
    "dinner",
    "tonight",
    "lunch",
    "bring",
    "documents",
    "payment",
    "done",
    "check",
    "this",
    "photo",
    "bill",
    "amount",
    "pending",
    "reminder",
    "office",
    "home",
    "train",
    "late",
    "early",
    "yes",
    "no",
    "maybe",
    "great",
    "see",
    "you",
    "later",
    "happy",
    "birthday",
    "congratulations",
    "delivery",
    "arrived",
    "package",
    "parcel",
    "invoice",
    "number",
    "address",
    "confirm",
    "cancel",
    "change",
    "time",
    "place",
    "okay",
    "fine",
    "good",
    "evening",
]
_CENT = Decimal("0.01")


def _money(value: Decimal) -> str:
    return f"{value.quantize(_CENT, ROUND_HALF_UP):.2f}"


def make_receipt(rng: random.Random, fake: Faker) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Return ``(receipt, style, width)`` with arithmetically consistent amounts."""
    items = []
    subtotal = Decimal(0)
    for _ in range(rng.randint(2, 9)):
        qty = rng.randint(1, 4)
        unit = Decimal(rng.randint(10, 400)) + Decimal(rng.choice([0, 0.5, 0.99, 0.25]))
        line = unit * qty
        subtotal += line
        items.append({"name": rng.choice(_GOODS), "qty": qty, "price": _money(line)})
    tax_rate = rng.choice([0, 5, 12, 18])
    tax = subtotal * tax_rate / 100
    when = date(2025, 1, 1) + timedelta(days=rng.randint(0, 700))
    payment = rng.choice(_PAYMENTS)
    if "****" in payment:
        payment += f"{rng.randint(0, 9999):04d}"
    receipt = {
        "merchant": fake.company().upper(),
        "address": f"{fake.street_address()}, {fake.city()}".replace("\n", " "),
        "date_iso": when.isoformat(),
        "date_text": when.strftime("%d/%m/%Y")
        + f" {rng.randint(8, 21):02d}:{rng.randint(0, 59):02d}",
        "items": items,
        "subtotal": _money(subtotal),
        "tax_rate": tax_rate,
        "tax": _money(tax),
        "total": _money(subtotal + tax),
        "payment": payment,
        "footer": rng.choice(_FOOTERS),
    }
    paper = rng.choice(["#ffffff", "#fdfbf3", "#f7f7f2", "#fffef8"])
    style: dict[str, Any] = {
        "width": rng.randint(300, 460),
        "pad": rng.randint(14, 28),
        "paper": paper,
        "backdrop": rng.choice(["#ffffff", "#e9e9e9", paper]),
        "ink": rng.choice(["#111111", "#222222", "#1a1a2e"]),
        "font": rng.choice(_FONTS),
        "size": rng.randint(12, 17),
    }
    return receipt, style, int(style["width"])


def make_chat(rng: random.Random, fake: Faker) -> tuple[dict[str, Any], dict[str, Any], int]:
    messages = []
    minute = rng.randint(0, 59) + 60 * rng.randint(7, 20)
    for _ in range(rng.randint(5, 14)):
        minute = min(minute + rng.randint(0, 6), 23 * 60 + 59)
        text = fake.sentence(nb_words=rng.randint(2, 14), ext_word_list=list(_CHAT_WORDS))
        if rng.random() < 0.25:
            text += f" Rs {rng.randint(50, 5000)} by {rng.randint(1, 12)} pm."
        messages.append(
            {
                "direction": rng.choice(["in", "out"]),
                "text": text,
                "time": f"{minute // 60:02d}:{minute % 60:02d}",
            }
        )
    chat = {
        "contact": fake.first_name(),
        "day": rng.choice(["Today", "Yesterday", "Monday", "Friday"]),
        "messages": messages,
    }
    light = rng.random() < 0.7
    style: dict[str, Any] = {
        "width": rng.randint(340, 430),
        "wallpaper": "#ece5dd" if light else "#0f1a1f",
        "ink": "#111111" if light else "#e8edef",
        "bar": rng.choice(["#075e54", "#2b5278", "#4a4a8a", "#0a7d6e"]),
        "bubble_in": "#ffffff" if light else "#1f2c33",
        "bubble_out": "#dcf8c6" if light else "#005c4b",
        "font": rng.choice(["Arial, sans-serif", "Verdana, sans-serif", "sans-serif"]),
        "size": rng.randint(13, 16),
    }
    return chat, style, int(style["width"])


_MAKERS: dict[str, Callable[[random.Random, Faker], tuple[dict[str, Any], dict[str, Any], int]]] = {
    "receipt": make_receipt,
    "chat": make_chat,
    "web_page": screens.make_web_page,
    "mobile_app": screens.make_mobile_app,
    "code_ide": screens.make_code_ide,
    "dashboard_chart": screens.make_dashboard_chart,
    "payment_confirmation": screens.make_payment_confirmation,
    "dialog_error": screens.make_dialog_error,
    "spreadsheet": screens.make_spreadsheet,
}


def render_sample(
    renderer: Renderer, kind: Kind, seed: int, index: int, name: str | None = None
) -> tuple[Capture, DarpanDoc]:
    """Render sample ``index`` of ``kind`` deterministically from ``seed``."""
    sample_seed = seed * 1_000_003 + index
    rng = random.Random(sample_seed)
    fake = Faker("en_IN")
    fake.seed_instance(sample_seed)
    data, style, width = _MAKERS[kind](rng, fake)
    html = _ENV.get_template(f"{kind}.html.j2").render(r=data, s=style)
    capture = renderer.render(html, width)
    filename = name or f"{kind}_{index:05d}.png"
    return capture, build_doc(capture, filename, template=f"{kind}-v0", seed=sample_seed)


def generate(
    kind: Kind, count: int, out_dir: Path, seed: int = 0, renderer: Renderer | None = None
) -> int:
    """Write ``count`` samples: ``images/*.png``, ``labels/*.json`` and ``index.jsonl``.

    Pass ``renderer`` to reuse an open browser; otherwise one is started for the call.
    """
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    index_lines = []

    def write_all(r: Renderer) -> None:
        for i in range(count):
            capture, doc = render_sample(r, kind, seed, i)
            stem = f"{kind}_{i:05d}"
            (out_dir / "images" / f"{stem}.png").write_bytes(capture.png)
            (out_dir / "labels" / f"{stem}.json").write_text(
                doc.model_dump_json(indent=1), encoding="utf-8", newline="\n"
            )
            index_lines.append(
                json.dumps(
                    {"id": stem, "image": f"images/{stem}.png", "label": f"labels/{stem}.json"}
                )
            )

    if renderer is not None:
        write_all(renderer)
    else:
        with Renderer() as own:
            write_all(own)
    (out_dir / "index.jsonl").write_text(
        "\n".join(index_lines) + "\n", encoding="utf-8", newline="\n"
    )
    summary = {
        "id": f"synth-{kind}",
        "kind": kind,
        "split": "synthetic",
        "count": count,
        "seed": seed,
        "generator": GENERATOR,
        "license": "MIT",
        "restriction": "permissive",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return count
