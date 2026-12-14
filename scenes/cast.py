"""Character catalogue (pure data, no bpy): what a storyboard may ask for when it describes a person.
Bodies: Quaternius Universal Base Characters (CC0, same skeleton as the animation library, so every clip drives them).
Clothes are NOT modelled by hand: wardrobe.py generates garments from the body mesh itself (skin weights are copied, so they deform
with every animation). Outfits below only name which garments to generate; colours come from palettes or the storyboard.
Used by story/compile.py (validation + random crowd looks), story/prompt.py (tells the language model what exists) and the director."""

# ---- bodies --------------------------------------------------------------------------------------------------------
BODIES = {                       # gender -> base files inside assets/ubc/<Universal Base Characters[Standard]>/
    "male":   dict(gltf="Superhero_Male_FullBody.gltf", brows="Eyebrows_Regular",
                   skins={"dark": "Base Characters/Godot - UE/T_Superhero_Male_Dark.png", "light": "Base Characters/Textures/T_Superhero_Male_Ligh.png"}),
    "female": dict(gltf="Superhero_Female_FullBody.gltf", brows="Eyebrows_Female",
                   skins={"dark": "Base Characters/Godot - UE/T_Superhero_Female_Dark_BaseColor.png",
                          "light": "Base Characters/Textures/T_Superhero_Female_Light_BaseColor.png"}),
}

# ---- skin: base texture (light|dark) times a tint -------------------------------------------------------------------
SKINS = {
    "pale":  ("light", (1.00, 0.93, 0.90)), "fair": ("light", (1.00, 1.00, 1.00)), "olive": ("light", (0.88, 0.78, 0.62)),
    "tan":   ("dark",  (1.10, 1.04, 0.98)), "brown": ("dark", (0.78, 0.60, 0.48)), "deep": ("dark", (0.50, 0.36, 0.28)),
}

# ---- hair ------------------------------------------------------------------------------------------------------------
HAIR = {"parted": "Hair_SimpleParted", "buzzed": "Hair_Buzzed", "buzzed_f": "Hair_BuzzedFemale", "long": "Hair_Long", "buns": "Hair_Buns", "bald": None}
HAIR_FOR = {"male": ["parted", "buzzed", "long", "bald"], "female": ["long", "buns", "buzzed_f", "parted"]}
BEARD = "Hair_Beard"
HAIR_COLORS = {
    "black": (0.035, 0.03, 0.03), "brown": (0.16, 0.085, 0.045), "auburn": (0.30, 0.10, 0.04), "blond": (0.62, 0.45, 0.20),
    "ginger": (0.45, 0.14, 0.04), "grey": (0.55, 0.55, 0.56), "white": (0.95, 0.95, 0.95), "blue": (0.10, 0.30, 0.85), "silver": (0.80, 0.82, 0.88),
}

# ---- fabrics (rgb) -------------------------------------------------------------------------------------------------------
TONES = {
    "wool": (0.33, 0.22, 0.12), "linen": (0.70, 0.62, 0.46), "moss": (0.18, 0.26, 0.10), "clay": (0.50, 0.22, 0.12), "slate": (0.20, 0.23, 0.28),
    "indigo": (0.07, 0.10, 0.30), "wine": (0.30, 0.06, 0.09), "mustard": (0.60, 0.46, 0.10), "ash": (0.35, 0.34, 0.32), "bone": (0.80, 0.76, 0.66),
    "teal": (0.06, 0.30, 0.30), "leather": (0.20, 0.11, 0.06), "black": (0.03, 0.03, 0.035), "white": (0.85, 0.85, 0.83), "navy": (0.04, 0.07, 0.20),
    "gold": (0.70, 0.52, 0.10), "crimson": (0.45, 0.05, 0.06), "forest": (0.06, 0.20, 0.09),
}
# colour sets villagers are drawn from: (main, second, trim); "second" is the trousers / underlayer, "trim" belt and cuffs
PALETTES = {
    "village": [("linen", "wool", "leather"), ("moss", "wool", "leather"), ("clay", "ash", "leather"), ("mustard", "wool", "leather"),
                ("bone", "moss", "leather"), ("ash", "wool", "leather"), ("wine", "slate", "leather"), ("teal", "wool", "leather")],
    "dark":    [("slate", "black", "leather"), ("black", "slate", "gold"), ("indigo", "black", "gold"), ("ash", "black", "leather")],
    "noble":   [("wine", "black", "gold"), ("indigo", "slate", "gold"), ("forest", "black", "gold"), ("crimson", "black", "gold")],
}

# ---- outfits: list of garments (see wardrobe.PARTS) with colour slots ---------------------------------------------------------
OUTFITS = {
    "villager": dict(about="plain tunic, trousers, belt and boots in earth tones (default for ordinary people)",
                     parts=[("trousers", "second"), ("boots", "leather"), ("tunic", "main"), ("belt", "trim")], palette="village"),
    "farmer":   dict(about="work shirt with long sleeves, trousers, belt, boots, gloves",
                     parts=[("trousers", "second"), ("boots", "leather"), ("shirt", "main"), ("belt", "trim"), ("gloves", "leather")], palette="village"),
    "elder":    dict(about="long plain robe with a belt (old people, priests, healers)",
                     parts=[("boots", "leather"), ("robe", "main"), ("belt", "trim")], palette="village"),
    "noble":    dict(about="long coat with belt over trousers and boots (rulers, rich people)",
                     parts=[("trousers", "second"), ("boots", "leather"), ("coat", "main"), ("belt", "trim")], palette="noble"),
    "guard":    dict(about="dark coat, trousers, boots, gloves (guards, soldiers, police)",
                     parts=[("trousers", "second"), ("boots", "leather"), ("coat", "main"), ("belt", "trim"), ("gloves", "leather")], palette="dark"),
    "doctor":   dict(about="long white coat over trousers (doctors, scientists)",
                     parts=[("trousers", "second"), ("boots", "leather"), ("coat", "white")], palette="dark"),
    "explorer": dict(about="jacket, trousers, boots, gloves, belt (travellers, climbers, explorers)",
                     parts=[("trousers", "second"), ("boots", "leather"), ("jacket", "main"), ("belt", "trim"), ("gloves", "leather")], palette="village"),
    "casual":   dict(about="modern shirt and trousers with shoes (modern-day people)",
                     parts=[("trousers", "second"), ("shoes", "leather"), ("shirt", "main")], palette="village"),
    "monk":     dict(about="long robe with sleeves and a belt, bare feet (monks, hermits)",
                     parts=[("robe", "main"), ("belt", "trim")], palette="village"),
    "dress":    dict(about="long dress with boots (women)",
                     parts=[("boots", "leather"), ("dress", "main"), ("belt", "trim")], palette="village"),
    "arcane":   dict(about="MAGICAL LEAD: long dark robe covered in glowing runes, glowing eyes, an energy aura and orbiting sparks",
                     parts=[("trousers", "second"), ("boots", "leather"), ("robe", "main"), ("belt", "trim")], palette="dark", aura=True),
    "swimwear": dict(about="the bare base body in shorts / swimsuit (beach, pool, medical scenes)", parts=[], palette="village"),
}
AURA_COLORS = {"cyan": (0.1, 0.7, 1.0), "violet": (0.55, 0.2, 1.0), "gold": (1.0, 0.7, 0.15), "emerald": (0.1, 1.0, 0.45), "crimson": (1.0, 0.12, 0.2), "white": (0.9, 0.95, 1.0)}


def resolve_look(c, rng, default_outfit="villager"):
    """Complete a character's look from the optional storyboard fields (outfit, hair, hair_color, skin, beard, palette, aura).
    Anything not given is drawn from `rng` (a random.Random), so crowds differ person to person but stay the same on every run."""
    g = c.get("gender", "male")
    outfit = c.get("outfit") or default_outfit
    if outfit not in OUTFITS:
        raise ValueError(f"outfit {outfit!r} unknown (have {sorted(OUTFITS)})")
    o = OUTFITS[outfit]
    hair = c.get("hair") or rng.choice(HAIR_FOR[g])
    if hair not in HAIR or (hair in ("buns", "buzzed_f") and g == "male") or (hair == "buzzed" and g == "female"):
        raise ValueError(f"hair {hair!r} not available for {g} (have {HAIR_FOR[g]})")
    hc = c.get("hair_color") or rng.choice(["black", "black", "brown", "brown", "auburn", "blond", "grey", "ginger"])
    if hc not in HAIR_COLORS:
        raise ValueError(f"hair_color {hc!r} unknown (have {sorted(HAIR_COLORS)})")
    skin = c.get("skin") or rng.choice(["pale", "fair", "olive", "tan", "brown", "deep"])
    if skin not in SKINS:
        raise ValueError(f"skin {skin!r} unknown (have {sorted(SKINS)})")
    pal = c.get("palette_name") or o["palette"]
    main, second, trim = rng.choice(PALETTES[pal])
    tones = {"main": main, "second": second, "trim": trim, "white": "white", "black": "black", "leather": "leather"}
    aura = c.get("aura", o.get("aura", False))
    if isinstance(aura, str):
        if aura not in AURA_COLORS:
            raise ValueError(f"aura {aura!r} unknown (have {sorted(AURA_COLORS)})")
    elif aura:
        aura = "cyan"
    else:
        aura = None
    beard = bool(c.get("beard", g == "male" and hair != "bald" and rng.random() < 0.3))
    if beard and g != "male":
        raise ValueError("beard is only for male characters")
    return dict(outfit=outfit, hair=hair, hair_color=hc, skin=skin, beard=beard, tones=tones, aura=aura)
