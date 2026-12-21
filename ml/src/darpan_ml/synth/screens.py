"""Data and style makers for the seven screenshot classes.

Each maker returns ``(data, style, width)`` for a template of the same name. Variants inside a
class (skins, layouts, themes) are chosen by the seeded RNG, so a class is not one template.
Text is plain English from fixed word lists; the point is the layout, not the prose.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

from faker import Faker

Maker = tuple[dict[str, Any], dict[str, Any], int]

_WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "that",
    "for",
    "it",
    "with",
    "as",
    "was",
    "on",
    "are",
    "this",
    "by",
    "be",
    "from",
    "at",
    "or",
    "an",
    "have",
    "not",
    "your",
    "we",
    "can",
    "will",
    "more",
    "about",
    "new",
    "service",
    "product",
    "team",
    "report",
    "system",
    "data",
    "account",
    "customer",
    "support",
    "design",
    "order",
    "price",
    "free",
    "offer",
    "quality",
    "project",
    "update",
    "release",
    "feature",
    "settings",
    "security",
    "privacy",
    "payment",
    "delivery",
    "shipping",
    "return",
    "policy",
    "contact",
    "home",
    "help",
    "learn",
    "start",
    "build",
    "share",
    "open",
    "search",
    "results",
    "review",
    "plan",
    "monthly",
    "annual",
    "users",
    "growth",
    "today",
    "best",
    "simple",
    "fast",
    "secure",
    "reliable",
    "modern",
    "global",
    "local",
    "trusted",
    "popular",
]
_NAV = ("Home", "Products", "Pricing", "About", "Blog", "Docs", "Support", "Contact", "Careers")
_ITEMS = (
    "Wireless Mouse",
    "Desk Lamp",
    "Notebook Set",
    "Water Bottle",
    "Backpack",
    "Headphones",
    "Phone Stand",
    "Coffee Mug",
    "Yoga Mat",
    "Keyboard",
)
_CTA = ("Get started", "Sign up", "Learn more", "Buy now", "Subscribe", "Try free")
_ACCENTS = ("#2563eb", "#059669", "#7c3aed", "#dc2626", "#d97706", "#0891b2")
_SANS = ("Arial, sans-serif", "Verdana, sans-serif", "Georgia, serif", "'Trebuchet MS', sans-serif")


def prose(rng: random.Random, n: int) -> str:
    words = [rng.choice(_WORDS) for _ in range(n)]
    return (" ".join(words)).capitalize() + "."


def _slug(text: str) -> str:
    return text.lower().replace(" ", "-")


def make_web_page(rng: random.Random, fake: Faker) -> Maker:
    brand = fake.company().split(",")[0].split()[0]
    variant = rng.choice(["article", "shop", "landing"])
    nav = rng.sample(_NAV, rng.randint(4, 6))
    data: dict[str, Any] = {
        "variant": variant,
        "brand": brand,
        "nav": nav,
        "url": f"https://www.{brand.lower()}.com/{_slug(nav[0])}",
        "tab": f"{brand} | {nav[0]}",
        "title": prose(rng, rng.randint(4, 8)).rstrip("."),
        "lead": prose(rng, rng.randint(10, 18)),
        "paras": [prose(rng, rng.randint(24, 46)) for _ in range(rng.randint(2, 4))],
        "cta": rng.choice(_CTA),
        "cards": [
            {
                "name": rng.choice(_ITEMS),
                "price": f"${rng.randint(9, 199)}.{rng.choice(['00', '49', '99'])}",
                "blurb": prose(rng, rng.randint(4, 8)),
            }
            for _ in range(rng.choice([3, 4, 6]))
        ],
        "features": [
            {"name": prose(rng, 2).rstrip("."), "text": prose(rng, rng.randint(8, 14))}
            for _ in range(3)
        ],
        "footer": [rng.choice(_NAV) for _ in range(4)],
    }
    style: dict[str, Any] = {
        "width": rng.randint(900, 1280),
        "accent": rng.choice(_ACCENTS),
        "font": rng.choice(_SANS),
        "dark": rng.random() < 0.2,
        "chrome": rng.choice(["#dee1e6", "#e8eaed", "#cfd8dc"]),
    }
    return data, style, int(style["width"])


_APPS = ("bank", "food", "settings", "mail")


def make_mobile_app(rng: random.Random, fake: Faker) -> Maker:
    kind = rng.choice(_APPS)
    titles = {"bank": "Accounts", "food": "Nearby", "settings": "Settings", "mail": "Inbox"}
    rows: list[dict[str, str]] = []
    for _ in range(rng.randint(5, 9)):
        if kind == "bank":
            rows.append(
                {
                    "a": fake.company().split(",")[0],
                    "b": fake.date_this_year().strftime("%d %b"),
                    "c": f"{rng.choice(['-', '+'])}{rng.randint(20, 9000)}.00",
                }
            )
        elif kind == "food":
            rows.append(
                {
                    "a": f"{fake.last_name()} Kitchen",
                    "b": f"{rng.randint(1, 9)}.{rng.randint(0, 9)} km - {rng.randint(15, 45)} min",
                    "c": f"{rng.randint(3, 5)}.{rng.randint(0, 9)} stars",
                }
            )
        elif kind == "settings":
            rows.append(
                {
                    "a": rng.choice(
                        [
                            "Wi-Fi",
                            "Bluetooth",
                            "Notifications",
                            "Display",
                            "Sound",
                            "Battery",
                            "Storage",
                            "Privacy",
                            "Language",
                            "Accessibility",
                            "Security",
                        ]
                    ),
                    "b": prose(rng, rng.randint(2, 4)).rstrip("."),
                    "c": "",
                }
            )
        else:
            rows.append(
                {
                    "a": fake.name(),
                    "b": prose(rng, rng.randint(3, 6)).rstrip("."),
                    "c": f"{rng.randint(7, 21):02d}:{rng.randint(0, 59):02d}",
                }
            )
    data: dict[str, Any] = {
        "kind": kind,
        "title": titles[kind],
        "time": f"{rng.randint(7, 21):02d}:{rng.randint(0, 59):02d}",
        "battery": f"{rng.randint(12, 100)}%",
        "rows": rows,
        "tabs": rng.sample(["Home", "Search", "Cards", "Profile", "Orders", "Chats", "More"], 4),
        "hero": prose(rng, 3).rstrip("."),
        "cta": rng.choice(_CTA),
    }
    style: dict[str, Any] = {
        "width": rng.choice([360, 375, 390, 412, 414]),
        "accent": rng.choice(_ACCENTS),
        "dark": rng.random() < 0.3,
        "font": rng.choice(["Arial, sans-serif", "Verdana, sans-serif", "sans-serif"]),
    }
    return data, style, int(style["width"])


_PY = (
    ["import", "os", "sys"],
    ["from", "pathlib", "import", "Path"],
    [
        "def",
        "load(path):",
    ],
    ["return", "[line.strip()", "for", "line", "in", "open(path)]"],
    ["class", "Parser:"],
    ["for", "item", "in", "items:"],
    ["if", "item", "is", "None:", "continue"],
    ["total", "+=", "item.price", "*", "item.qty"],
    ["print(f'done:", "{total}')"],
    ["result", "=", "{'ok':", "True,", "'count':", "len(items)}"],
    ["# TODO:", "handle", "errors"],
)
_JS = (
    ["const", "fs", "=", "require('fs');"],
    ["async", "function", "fetchData(url)", "{"],
    ["const", "res", "=", "await", "fetch(url);"],
    ["return", "res.json();"],
    ["items.forEach((item)", "=>", "{"],
    ["console.log(item.name,", "item.price);"],
    ["export", "default", "App;"],
    ["// handle", "the", "response"],
    ["let", "total", "=", "0;"],
    ["if", "(!ok)", "throw", "new", "Error('failed');"],
)


def _kind_of(token: str) -> str:
    if token in {
        "import",
        "from",
        "def",
        "class",
        "return",
        "for",
        "in",
        "if",
        "is",
        "const",
        "let",
        "async",
        "function",
        "await",
        "export",
        "default",
        "new",
        "throw",
    }:
        return "kw"
    if token.startswith(("#", "//")):
        return "cm"
    if token.startswith(("'", '"', "f'")) or token.endswith("'):") or token.endswith("');"):
        return "st"
    return "id"


def make_code_ide(rng: random.Random, fake: Faker) -> Maker:
    lang = rng.choice(["python", "javascript"])
    snippets = _PY if lang == "python" else _JS
    ext = "py" if lang == "python" else "js"
    lines = []
    indent = 0
    for _ in range(rng.randint(14, 30)):
        toks = list(rng.choice(snippets))
        if rng.random() < 0.2:
            indent = max(0, indent - 1)
        lines.append({"indent": indent, "toks": [{"t": t, "k": _kind_of(t)} for t in toks]})
        if toks[-1].endswith((":", "{")):
            indent = min(indent + 1, 4)
    files = [f"{fake.word()}.{ext}" for _ in range(rng.randint(4, 7))]
    data: dict[str, Any] = {
        "files": files,
        "open": files[0],
        "tabs": files[: rng.randint(1, 3)],
        "lines": lines,
        "first": rng.randint(1, 40),
        "branch": rng.choice(["main", "dev", "feature/ui"]),
        "lang": lang.capitalize(),
        "pos": f"Ln {rng.randint(1, 60)}, Col {rng.randint(1, 80)}",
    }
    dark = rng.random() < 0.7
    style: dict[str, Any] = {
        "width": rng.randint(820, 1200),
        "dark": dark,
        "size": rng.randint(12, 15),
        "side": rng.randint(150, 220),
    }
    return data, style, int(style["width"])


def make_dashboard_chart(rng: random.Random, fake: Faker) -> Maker:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    n = rng.randint(6, 12)
    kpis = [
        {
            "label": rng.choice(["Revenue", "Users", "Orders", "Sessions", "Churn", "Profit"]),
            "value": f"{rng.choice(['$', '', ''])}{rng.randint(1, 999)},{rng.randint(100, 999)}",
            "delta": f"{rng.choice(['+', '-'])}{rng.randint(1, 30)}.{rng.randint(0, 9)}%",
        }
        for _ in range(rng.randint(3, 4))
    ]
    series = [rng.randint(15, 100) for _ in range(n)]
    data: dict[str, Any] = {
        "title": rng.choice(["Overview", "Sales dashboard", "Analytics", "Performance"]),
        "kpis": kpis,
        "months": months[:n],
        "bars": series,
        "pie": [
            {"name": rng.choice(["Direct", "Search", "Social", "Email", "Referral"]), "pct": p}
            for p in (45, 30, 25)
        ],
        "rows": [
            {
                "a": fake.name(),
                "b": rng.choice(["Paid", "Pending", "Failed", "Shipped"]),
                "c": f"${rng.randint(20, 900)}.00",
            }
            for _ in range(rng.randint(3, 6))
        ],
        "side": rng.sample(["Overview", "Reports", "Customers", "Billing", "Settings"], 4),
    }
    style: dict[str, Any] = {
        "width": rng.randint(900, 1280),
        "accent": rng.choice(_ACCENTS),
        "dark": rng.random() < 0.35,
        "font": rng.choice(_SANS),
    }
    return data, style, int(style["width"])


_BANKS = ("State Bank", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Bank", "Canara Bank")


def make_payment_confirmation(rng: random.Random, fake: Faker) -> Maker:
    when = date(2025, 1, 1) + timedelta(days=rng.randint(0, 700))
    amount = rng.randint(10, 25000)
    payee = fake.name()
    provider = rng.choice(["okaxis", "ybl", "paytm", "oksbi"])
    handle = f"{payee.split()[0].lower()}{rng.randint(10, 99)}@{provider}"
    data: dict[str, Any] = {
        "skin": rng.choice(["green", "purple", "blue"]),
        "status": rng.choice(["Payment successful", "Paid successfully", "Transaction successful"]),
        "amount": f"{rng.choice(['₹', 'Rs. '])}{amount:,}",
        "amount_norm": f"{amount}.00",
        "payee": payee,
        "handle": handle,
        "txn": f"T{when.strftime('%y%m%d')}{rng.randint(10**9, 10**10 - 1)}",
        "upi": str(rng.randint(10**11, 10**12 - 1)),
        "date_text": when.strftime("%d %b %Y")
        + f", {rng.randint(1, 12)}:{rng.randint(10, 59)} "
        + rng.choice(["am", "pm"]),
        "date_iso": when.isoformat(),
        "bank": f"{rng.choice(_BANKS)} {rng.randint(1000, 9999)}",
        "note": rng.choice(["", "Rent", "Dinner", "Groceries", "Recharge"]),
    }
    style: dict[str, Any] = {
        "width": rng.choice([360, 375, 390, 412]),
        "font": rng.choice(["Arial, sans-serif", "Roboto, sans-serif", "sans-serif"]),
        "dark": rng.random() < 0.2,
    }
    return data, style, int(style["width"])


_ERRORS = (
    "The application has stopped responding.",
    "Unable to connect to the server. Check your network settings.",
    "File not found. The path may have been moved or deleted.",
    "An unexpected error occurred while saving your changes.",
    "You do not have permission to open this file.",
    "Out of memory. Close other programs and try again.",
    "The requested page could not be found.",
    "Update failed. Please try again later.",
)


def make_dialog_error(rng: random.Random, fake: Faker) -> Maker:
    variant = rng.choice(["win", "mac", "web404", "toast"])
    message = rng.choice(_ERRORS)
    code = f"0x{rng.randint(0, 0xFFFFFF):06X}"
    data: dict[str, Any] = {
        "variant": variant,
        "title": (
            rng.choice(["Page not found", "Something went wrong", "Access denied", "Unavailable"])
            if variant == "web404"
            else rng.choice(["Error", "Warning", "Application Error", "Connection lost", "Oops"])
        ),
        "message": message,
        "code": code,
        "detail": f"Error code: {code}",
        "buttons": rng.choice(
            [["OK"], ["Retry", "Cancel"], ["Try again", "Close"], ["Ok", "Details"]]
        ),
        "app": fake.company().split(",")[0],
        "number": rng.choice(["404", "500", "403", "503"]),
    }
    style: dict[str, Any] = {
        "width": rng.randint(640, 1000),
        "backdrop": rng.choice(["#2b3a55", "#d9dde3", "#3b3b3b", "#cfe3f1"]),
        "accent": rng.choice(["#dc2626", "#d97706", "#2563eb"]),
        "font": rng.choice(["Arial, sans-serif", "'Segoe UI', Tahoma, sans-serif", "sans-serif"]),
        "dark": rng.random() < 0.25,
    }
    return data, style, int(style["width"])


def make_spreadsheet(rng: random.Random, fake: Faker) -> Maker:
    n_cols = rng.randint(5, 9)
    n_rows = rng.randint(12, 24)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_cols]
    heads = [
        rng.choice(
            [
                "Name",
                "Item",
                "Date",
                "Qty",
                "Price",
                "Total",
                "Region",
                "Status",
                "Owner",
                "Score",
                "Notes",
                "Cost",
            ]
        )
        for _ in range(n_cols)
    ]
    rows = []
    for _ in range(n_rows):
        row = []
        for h in heads:
            if h in {"Qty", "Score"}:
                row.append(str(rng.randint(1, 200)))
            elif h in {"Price", "Total", "Cost"}:
                row.append(f"{rng.randint(10, 9000)}.{rng.choice(['00', '50', '99'])}")
            elif h == "Date":
                row.append(fake.date_this_year().strftime("%d-%m-%Y"))
            elif h in {"Name", "Owner"}:
                row.append(fake.first_name())
            elif h in {"Item", "Notes"}:
                row.append(rng.choice(_ITEMS).split()[0])
            else:
                row.append(rng.choice(["North", "South", "East", "West", "Done", "Open", "Late"]))
        rows.append(row)
    sel_r, sel_c = rng.randint(0, n_rows - 1), rng.randint(0, n_cols - 1)
    data: dict[str, Any] = {
        "letters": list(letters),
        "heads": heads,
        "rows": rows,
        "sel": [sel_r, sel_c],
        "cellref": f"{letters[sel_c]}{sel_r + 2}",
        "formula": rows[sel_r][sel_c],
        "sheets": rng.sample(["Sheet1", "Summary", "Data", "Q1", "Q2", "Archive"], 3),
        "file": f"{fake.word()}.xlsx",
    }
    style: dict[str, Any] = {
        "width": rng.randint(760, 1200),
        "dark": rng.random() < 0.15,
        "accent": rng.choice(["#217346", "#1a73e8", "#0f9d58"]),
        "font": rng.choice(["Calibri, Arial, sans-serif", "Arial, sans-serif"]),
        "size": rng.randint(12, 14),
    }
    return data, style, int(style["width"])
