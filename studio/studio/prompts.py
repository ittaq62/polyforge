"""Turning a free-form (often French) request into an image prompt that lifts well into 3D."""
from __future__ import annotations

import json
import re

from . import config

CATEGORIES = ["character", "creature", "animal", "prop", "weapon", "vehicle", "building",
              "furniture", "nature", "food", "scene", "other"]

SYSTEM = """You are the prompt engineer of a text-to-3D tool for video game assets.
The user describes ONE 3D asset, usually in French. Answer with ONE JSON object and nothing else, keys in this order:
{
  "literal_en": "exact English translation of the request, every noun and adjective kept",
  "details_en": "3 to 6 short comma-separated surface details: materials, colors, finish, ornaments",
  "name_fr": "short natural French name, 1 to 5 words, correct French grammar (e.g. Chevalier en armure, Potion violette, Char d'assaut)",
  "category": "one of: character, creature, animal, prop, weapon, vehicle, building, furniture, nature, food, scene, other",
  "humanoid": true or false,
  "size_m": number
}
Rules:
- For a short request, literal_en is an exact translation: never drop, generalize or replace a word (elfique = elven, en bois = wooden, cerclé de fer = banded with iron, à chenilles = on caterpillar tracks, canon = cannon, lame = blade, garde = crossguard, coffre = chest, tonneau = barrel, socle = pedestal, char d'assaut = tank).
- For a long request (a detailed brief of several sentences or a list), literal_en is ONE faithful English description of the object itself, at most 100 words of short comma-separated phrases: keep every visible feature it lists (overall shape, parts, proportions, materials, colors, finish) and drop the instructions about the work itself (create, 3D model, render, production-ready, high quality, attention to detail, accurate geometry...).
- details_en only describes the surface of what literal_en already names (e.g. "dark oak planks, black iron bands, brass lock"). It never adds parts or objects (no legs, arms, wheels, wings, weapons, heads, characters, background) and never contradicts literal_en.
- After a long request, details_en has only 2 to 4 items that fill what the brief leaves open (for example the main color), without repeating it or contradicting it (a body with reflections or a high gloss stays glossy, never matte).
- Surfaces are clean and new: details_en never adds wear, dirt, dust, rust, scratches, dents, stains, water drops or weathering, unless the request itself asks for an old, worn, dirty or damaged look.
- No art style, background, camera, lighting or rendering words: they are added later.
- If the user explicitly asks for a place, a scene or an environment (a tavern room, a forest clearing, a market stall, a small island...), use category "scene".
humanoid is true only for a creature or character that stands on two legs with two arms (human, elf, orc, humanoid robot, skeleton...).
size_m is the realistic real-world size in meters along the LONGEST dimension (sword 1.0, chest 0.8, human 1.75, house 10, car 4.5, tank 7, tree 8, coin 0.03, dragon 12, tavern room 8).
"""


# A wear detail the user did not ask for ("subtle weathering", "dust"...) turns into specks and blotches in the
# reference image, then into a grainy texture and a bumpy surface on the 3D model.
_WEAR_DETAIL = re.compile(
    r"weather|\bworn\b|\bwear\b|\bwear(?:ing|s)\b|dirt|dust|grim[ey]|\brust(?:y|ed|ing)?\b(?![- ](?:red|orange|brown|colou?red))|scratch|scuff|chipped|"
    r"\bdent(?:s|ed)?\b|\bstain(?:s|ed)?\b|\bmud(?:dy)?\b|patina|\baged\b|damage|droplet|water (?:drop|spot)|"
    r"raindrop|\bwet\b|faded|peeling|\bcrack(?:s|ed)?\b|grung|distress|tarnish|corro|soot|smudge|\bused\b|"
    r"\bold[- ]", re.I)
_WEAR_REQUEST = re.compile(
    r"\bus(?:é|ée|és|ées|ee|ees)\b|rouill|vieux|vieil|ancien|antique|ab[iî]m|\bsale\b|poussi|patin|caboss|"
    r"\bboue|d[ée]labr|endommag|\bcass[ée]e?s?\b|fissur|f[êe]l[ée]|[ée]rod|v[ée]tuste|apocalyp|abandonn|"
    r"\bworn\b|\brust|\bold\b|\baged\b|dirt|weather|damage|grim[ey]|ancient|scratch|broken|crack|dust|\bmud|"
    r"abandon|derelict|\bruin|decay|wreck|scrap", re.I)


def _drop_unrequested_wear(details: str, user_prompt: str) -> str:
    if not user_prompt or _WEAR_REQUEST.search(user_prompt):
        return details
    kept = [d for d in details.split(",") if d.strip() and not _WEAR_DETAIL.search(d)]
    return ", ".join(d.strip() for d in kept)


_GLOSS = re.compile(r"gloss|shiny|shine|reflect|lacquer|mirror[- ](?:finish|polish|shine)|polished|brillant|reflet|r[ée]fl[ée]chi|vernis|laqu", re.I)
_MATTE = re.compile(r"\b(?:matte?|mats?|mates?|satin|satin[ée]e?s?)\b|\bflat\b(?=\s+(?:paint|finish|colou?r|coat|black|white|gr[ae]y))", re.I)
_FINISH_ONLY = re.compile(r"^(?:finish|surface|paint|paintwork|look|texture|coating)?$", re.I)


def _resolve_finish(details: str, literal: str, user_prompt: str) -> str:
    """The small local LLM sometimes adds "matte paint" next to a glossy brief: the brief wins.
    Only the finish word goes ("matte black paint" -> "black paint"), the color stays."""
    items = [d.strip() for d in details.split(",") if d.strip()]
    if not (_GLOSS.search(literal) or _GLOSS.search(user_prompt)):
        return ", ".join(items)
    if _MATTE.search(literal) or _MATTE.search(user_prompt):
        return ", ".join(items)
    out = []
    for d in items:
        if _MATTE.search(d):
            d = re.sub(r"\s+", " ", _MATTE.sub("", d)).strip(" -")
            if _FINISH_ONLY.match(d):
                continue
        out.append(d)
    return ", ".join(out)


def build_llm_request(user_prompt: str, style: str) -> str:
    style_label = config.STYLE_PRESETS.get(style, {}).get("label", "")
    extra = f"\nWanted art style: {style_label}." if style and style != "auto" else ""
    return f"Asset request: {user_prompt.strip()}{extra}"


def parse_llm_json(text: str, user_prompt: str = "") -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            data = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    literal = str(data.get("literal_en", "")).strip().rstrip(".")
    if literal:
        # the subject is built here, not by the model: the user's request (translated) always comes first and
        # unchanged, the model only adds surface details after it
        details = str(data.get("details_en", "")).strip().strip(",.")
        details = ", ".join(d.strip() for d in details.split(",") if d.strip())
        details = _drop_unrequested_wear(details, user_prompt)
        details = _resolve_finish(details, literal, user_prompt)
        if len(literal.split()) > 60:  # long brief: the details only complete it
            details = ", ".join(details.split(", ")[:4]) if details else ""
        data["details_en"] = details
        data["subject_en"] = literal + (", " + details if details else "")
    if not str(data.get("subject_en", "")).strip():
        return None
    cat = str(data.get("category", "other")).lower().strip()
    data["category"] = cat if cat in CATEGORIES else "other"
    data["humanoid"] = bool(data.get("humanoid", False))
    try:
        h = float(data.get("size_m", data.get("height_m", 1.0)))
        data["size_m"] = h if 0.005 <= h <= 500 else 1.0
    except (TypeError, ValueError):
        data["size_m"] = 1.0
    data["name_fr"] = str(data.get("name_fr", "")).strip()[:60]
    data["subject_en"] = " ".join(str(data["subject_en"]).split()[:130])
    if data["category"] == "scene" and "diorama" not in data["subject_en"].lower():
        data["subject_en"] = "compact diorama of " + data["subject_en"] + ", all elements grouped together"
    return data


def fallback_analysis(user_prompt: str) -> dict:
    words = user_prompt.strip().split()
    return {
        "name_fr": " ".join(words[:4])[:60] or "Modèle",
        "subject_en": user_prompt.strip(),
        "category": "other",
        "humanoid": False,
        "size_m": 1.0,
    }


def build_image_prompt(analysis: dict, style: str, pose: str = "auto") -> str:
    """pose: 'auto' (A-pose for humanoids), 'apose', 'tpose' or 'free'."""
    subject = analysis["subject_en"].rstrip(". ")
    style_words = config.STYLE_PRESETS.get(style, config.STYLE_PRESETS["auto"])["image"]
    is_char = analysis.get("humanoid") or analysis.get("category") in ("character",)
    if pose == "free":
        suffix = config.IMAGE_SUFFIX_OBJECT
    elif is_char or pose in ("apose", "tpose"):
        suffix = config.IMAGE_SUFFIX_CHARACTER
        if pose == "tpose":
            suffix = suffix.replace("neutral A-pose with arms slightly away from the body",
                                    "T-pose with arms stretched horizontally")
    elif analysis.get("category") == "scene":
        suffix = config.IMAGE_SUFFIX_SCENE
    elif analysis.get("category") in ("creature", "animal"):
        suffix = config.IMAGE_SUFFIX_OBJECT.replace("single isolated object", "single creature, full body")
    else:
        suffix = config.IMAGE_SUFFIX_OBJECT
    parts = [subject]
    if style_words:
        parts.append(style_words)
    parts.append(suffix)
    return ", ".join(parts)


RETEXTURE_EDIT = (
    "Keep exactly the same object, same shape, same pose, same framing and the same plain white background. "
    "Only change its surface materials and colors: {change}."
)

CLEANUP_EDIT = (
    "Turn this into a clean 3D render of exactly the same {what}: same design, same colors, same proportions, "
    "the entire {what} fully visible and centered, three-quarter front view, plain pure white background, "
    "soft even studio lighting, no shadow, no text."
)

TRANSLATE_SYSTEM = """Translate the user's text to English for an image editing model. Keep every detail.
Answer with the English text only, nothing else."""


# ---------------------------------------------------------------- scene kits
KIT_SYSTEM = """You plan a kit of separate 3D assets that together make a video game scene.
The user describes a place or a scene, usually in French. Answer with ONE JSON object and nothing else:
{
  "name_fr": "short natural French name of the scene, 1 to 4 words",
  "art_direction_en": "shared look of every asset: era, materials, palette, level of wear (max 25 words)",
  "items": [
    {"name_fr": "short French name of ONE object",
     "object_en": "exact English translation of name_fr (enclume = anvil, foyer de forge = forge hearth, tonneau = barrel, caisse = crate, établi = workbench, comptoir = bar counter)",
     "details_en": "3 to 5 short comma-separated details about the shape and surface of that same object",
     "category": "prop, furniture, building, nature, vehicle, weapon, food, creature, character or other",
     "size_m": number, "count": integer, "placement": "center, back, around or scatter"}
  ]
}
Rules:
- Exactly the number of items asked, each a different, characteristic object of that scene. The first item is the main piece.
- Every element the user named becomes an item, with its exact translation in object_en; then add the most typical missing ones.
- details_en only describes the object of object_en, never another object.
- Never floors, walls of a room, ground, terrain, sky or lighting: only objects that stand on their own.
- size_m: realistic real-world size along the LONGEST dimension, in meters (anvil 0.8, barrel 0.9, crate 0.6, workbench 2, forge hearth 2).
- count: how many copies the layout shows (1 for unique pieces, 2 to 4 for barrels, crates, stools, rocks...).
- placement: center = the main piece; back = big pieces placed behind (shelves, furnace, cart); around = medium pieces around the center; scatter = small props.
"""


def build_kit_request(user_prompt: str, style: str, n: int) -> str:
    style_label = config.STYLE_PRESETS.get(style, {}).get("label", "")
    extra = f"\nWanted art style: {style_label}." if style and style != "auto" else ""
    return f"Scene request: {user_prompt.strip()}\nNumber of items: {n}{extra}"


def parse_kit_json(text: str, n: int) -> dict | None:
    text = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    raw = m.group(0)
    data = None
    for candidate in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    items = []
    for it in data["items"]:
        if not isinstance(it, dict):
            continue
        obj = str(it.get("object_en", "")).strip().rstrip(".")
        if obj:  # built here so the object always stays the one the plan names
            details = ", ".join(d.strip() for d in str(it.get("details_en", "")).strip(" ,.").split(",") if d.strip())
            it["subject_en"] = obj + (", " + details if details else "")
        if not str(it.get("subject_en", "")).strip():
            continue
        cat = str(it.get("category", "prop")).lower().strip()
        try:
            size = float(it.get("size_m", 1.0))
        except (TypeError, ValueError):
            size = 1.0
        try:
            count = int(it.get("count", 1))
        except (TypeError, ValueError):
            count = 1
        place = str(it.get("placement", "around")).lower().strip()
        items.append({
            "name_fr": str(it.get("name_fr", "")).strip()[:60] or f"Élément {len(items) + 1}",
            "subject_en": str(it["subject_en"]).strip(),
            "category": cat if cat in CATEGORIES else "prop",
            "size_m": size if 0.01 <= size <= 200 else 1.0,
            "count": max(1, min(6, count)),
            "placement": place if place in ("center", "back", "around", "scatter") else "around",
            "humanoid": False,
        })
    if not items:
        return None
    items = items[:n]
    items[0]["placement"] = "center"
    return {"name_fr": str(data.get("name_fr", "")).strip()[:60],
            "art_direction_en": str(data.get("art_direction_en", "")).strip()[:300],
            "items": items}
