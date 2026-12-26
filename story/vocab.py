"""Vocabulary the story compiler understands: verbs -> library clips, concepts -> CC0 catalog assets (+ real-world size),
colours, shot templates. Everything here is DATA about the tools (not hand-made scene content): a new word is one new line.
Unknown words never fall back silently: the compiler fuzzy-matches, and hard-fails with the closest names if nothing fits."""

# ---- clips available on every character (Quaternius UAL1 + UAL2, all CC0). Director validates against the real library. ----
CLIPS = """Crouch_Fwd_Loop Crouch_Idle_Loop Dance_Loop Death01 Driving_Loop Fixing_Kneeling Hit_Chest Hit_Head Idle_Loop
Idle_Talking_Loop Idle_Torch_Loop Interact Jog_Fwd_Loop Jump_Land Jump_Loop Jump_Start PickUp_Table Pistol_Aim_Down Pistol_Aim_Neutral
Pistol_Aim_Up Pistol_Idle_Loop Pistol_Reload Pistol_Shoot Punch_Cross Punch_Enter Punch_Jab Push_Loop Roll Sitting_Enter Sitting_Exit
Sitting_Idle_Loop Sitting_Talking_Loop Spell_Simple_Enter Spell_Simple_Exit Spell_Simple_Idle_Loop Spell_Simple_Shoot Sprint_Loop
Swim_Fwd_Loop Swim_Idle_Loop Sword_Attack Sword_Idle Walk_Formal_Loop Walk_Loop Chest_Open ClimbUp_1m_RM Consume Farm_Harvest
Farm_PlantSeed Farm_Watering Hit_Knockback Idle_FoldArms_Loop Idle_Lantern_Loop Idle_No_Loop Idle_Rail_Call Idle_Rail_Loop
Idle_Shield_Break Idle_Shield_Loop Idle_TalkingPhone_Loop LayToIdle Melee_Hook Melee_Hook_Rec NinjaJump_Idle_Loop NinjaJump_Land
NinjaJump_Start OverhandThrow Shield_OneShot Slide_Exit Slide_Loop Slide_Start Sword_Block Sword_Regular_A Sword_Regular_A_Rec
Sword_Regular_B Sword_Regular_B_Rec Sword_Regular_C Sword_Regular_Combo TreeChopping_Loop Walk_Carry_Loop Yes Zombie_Idle_Loop
Zombie_Scratch Zombie_Walk_Fwd_Loop""".split()

# verb -> clip (first matching word of the phrase wins; exact clip names always win). tuple = (clip, speed factor)
VERBS = {
    "idle": "Idle_Loop", "stand": "Idle_Loop", "wait": "Idle_Loop", "pause": "Idle_Loop", "watch": "Idle_Loop", "look": "Idle_Loop",
    "listen": "Idle_Loop", "breathe": "Idle_Loop", "rest": "Idle_Loop", "stare": "Idle_Loop",
    "talk": "Idle_Talking_Loop", "speak": "Idle_Talking_Loop", "say": "Idle_Talking_Loop", "explain": "Idle_Talking_Loop",
    "argue": "Idle_Talking_Loop", "tell": "Idle_Talking_Loop", "plead": "Idle_Talking_Loop", "boast": "Idle_Talking_Loop",
    "gesture": "Idle_Talking_Loop", "announce": "Idle_Rail_Call", "shout": "Idle_Rail_Call", "call": "Idle_Rail_Call",
    "no": "Idle_No_Loop", "refuse": "Idle_No_Loop", "deny": "Idle_No_Loop", "reject": "Idle_No_Loop", "disagree": "Idle_No_Loop",
    "yes": "Yes", "nod": "Yes", "agree": "Yes", "accept": "Yes",
    "doubt": "Idle_FoldArms_Loop", "fold": "Idle_FoldArms_Loop", "skeptical": "Idle_FoldArms_Loop", "judge": "Idle_FoldArms_Loop",
    "think": "Idle_FoldArms_Loop", "ponder": "Idle_FoldArms_Loop", "wonder": "Idle_FoldArms_Loop",
    "walk": "Walk_Loop", "stroll": "Walk_Formal_Loop", "amble": "Walk_Formal_Loop", "wander": "Walk_Formal_Loop",
    "march": "Walk_Formal_Loop", "pace": "Walk_Formal_Loop", "approach": "Walk_Loop", "go": "Walk_Loop", "leave": "Walk_Loop",
    "follow": "Walk_Loop", "enter": "Walk_Loop", "hike": "Walk_Loop", "trek": "Walk_Loop", "advance": "Walk_Loop",
    "run": "Jog_Fwd_Loop", "jog": "Jog_Fwd_Loop", "hurry": "Jog_Fwd_Loop", "rush": "Jog_Fwd_Loop",
    "sprint": "Sprint_Loop", "flee": "Sprint_Loop", "escape": "Sprint_Loop", "dash": "Sprint_Loop", "chase": "Sprint_Loop",
    "sneak": "Crouch_Fwd_Loop", "creep": "Crouch_Fwd_Loop", "tiptoe": "Crouch_Fwd_Loop", "crawl": "Crouch_Fwd_Loop",
    "climb": "Crouch_Fwd_Loop", "scramble": "Crouch_Fwd_Loop", "ascend": "Crouch_Fwd_Loop", "crouch": "Crouch_Idle_Loop",
    "hide": "Crouch_Idle_Loop", "duck": "Crouch_Idle_Loop",
    "stumble": "Zombie_Walk_Fwd_Loop", "grope": "Zombie_Walk_Fwd_Loop", "shuffle": "Zombie_Walk_Fwd_Loop", "stagger": "Zombie_Walk_Fwd_Loop",
    "feel": "Zombie_Walk_Fwd_Loop", "fumble": "Zombie_Walk_Fwd_Loop", "limp": "Zombie_Walk_Fwd_Loop",
    "carry": "Walk_Carry_Loop", "swim": "Swim_Fwd_Loop", "float": "Swim_Idle_Loop", "drive": "Driving_Loop", "ride": "Driving_Loop",
    "sit": "Sitting_Idle_Loop", "sitting": "Sitting_Idle_Loop", "sit_talk": "Sitting_Talking_Loop", "sit_down": "Sitting_Enter",
    "stand_up": "Sitting_Exit", "rise": "Sitting_Exit",
    "fall": "Jump_Loop", "tumble": "Jump_Loop", "plunge": "Jump_Loop", "drop": "Jump_Loop", "jump": "Jump_Loop", "leap": "Jump_Loop",
    "land": "Jump_Land", "slip": "Slide_Start", "trip": "Hit_Knockback", "knockback": "Hit_Knockback", "blown": "Hit_Knockback",
    "flinch": "Hit_Chest", "gasp": "Hit_Chest", "startle": "Hit_Chest", "recoil": "Hit_Chest", "shock": "Hit_Chest",
    "dizzy": "Hit_Head", "pain": "Hit_Head", "ache": "Hit_Head",
    "lie": "Death01", "collapse": "Death01", "die": "Death01", "faint": "Death01", "unconscious": "Death01", "dead": "Death01",
    "wake": "LayToIdle", "get_up": "LayToIdle", "recover": "LayToIdle",
    "touch": "Interact", "grab": "Interact", "inspect": "Interact", "examine": "Interact", "open": "Interact", "reach": "Interact",
    "use": "Interact", "press": "Interact", "knock": "Interact", "pick": "PickUp_Table", "lift": "PickUp_Table",
    "push": "Push_Loop", "pull": "Push_Loop", "shove": "Push_Loop",
    "dance": "Dance_Loop", "celebrate": "Dance_Loop", "punch": "Punch_Jab", "fight": "Punch_Cross", "hit": "Punch_Cross",
    "strike": "Sword_Attack", "slash": "Sword_Regular_A", "duel": "Sword_Regular_Combo", "block": "Sword_Block",
    "guard": "Idle_Shield_Loop", "shield": "Idle_Shield_Loop", "sword": "Sword_Idle", "cast": "Spell_Simple_Shoot",
    "spell": "Spell_Simple_Idle_Loop", "heal": "Spell_Simple_Idle_Loop", "operate": "Spell_Simple_Idle_Loop", "treat": "Spell_Simple_Idle_Loop",
    "throw": "OverhandThrow", "chop": "TreeChopping_Loop", "harvest": "Farm_Harvest", "plant": "Farm_PlantSeed", "water": "Farm_Watering",
    "eat": "Consume", "drink": "Consume", "scratch": "Zombie_Scratch", "slide": "Slide_Loop", "roll": "Roll",
    "kneel": "Fixing_Kneeling", "fix": "Fixing_Kneeling", "repair": "Fixing_Kneeling", "search": "Fixing_Kneeling", "pray": "Fixing_Kneeling",
    "lantern": "Idle_Lantern_Loop", "torch": "Idle_Torch_Loop", "phone": "Idle_TalkingPhone_Loop", "chest": "Chest_Open",
    "aim": "Pistol_Aim_Neutral", "shoot": "Pistol_Shoot", "lean": "Idle_Rail_Loop",
}

# clips that travel: natural ground speed (m/s) at clip speed 1.0 — measured from the rig (stance-foot slide), sprint extrapolated
LOCO = {"Walk_Loop": 1.05, "Walk_Formal_Loop": 1.05, "Jog_Fwd_Loop": 4.9, "Sprint_Loop": 6.5, "Crouch_Fwd_Loop": 0.69,
        "Zombie_Walk_Fwd_Loop": 0.95, "Walk_Carry_Loop": 0.65, "Swim_Fwd_Loop": 1.0, "Push_Loop": 0.5}
SPEED_RANGE = (0.6, 1.7)         # clip speed factor limits before the shot is simply made longer
# journeys: a long walk is not fast-forwarded - the gait changes (walk -> jog) and what still does not fit the story's time budget is cut to the arrival
PACE_UP = ("Walk_Loop", "Walk_Formal_Loop")                     # gaits that may be replaced by a faster natural one
PACE_TIERS = (("Walk_Loop", 0.8, 1.3), ("Jog_Fwd_Loop", 0.85, 1.2))      # (clip, slowest, fastest speed factor that still looks natural)
PACE_BUDGET_X, PACE_BUDGET_MIN, PACE_BUDGET_NONE, PACE_FREE = 2.0, 3.0, 14.0, 12.0   # a journey may take 2x the beat's time (at least 3 s; 14 s if the story gave none)
# dead air: the voice must never wait long for the picture. In a narrated scene a beat is no longer than its own sentence plus DEAD_TAIL seconds; beats without a sentence last
# SILENT_BEAT s; a beat is never squeezed below MIN_BEAT. One sentence under several beats gets spoken-time + SPAN_EXTRA, shared out between them.
DEAD_TAIL, SILENT_BEAT, MIN_BEAT, SPAN_EXTRA, DEAD_WARN = 2.25, 2.0, 1.6, 2.9, 4.5
MAX_SHOT = 60.0          # a single beat longer than this is a compiler bug (a journey that was not budgeted), never a story: hard fail
TIGHT_KEEP = r"^(fall|tumble|plunge|slip|trip|collapse|climb|jump|leap)"    # actions whose own length is physics, never squeezed

# ---- colours (mannequin base colour). Named or hex. ----
COLORS = {
    "orange": (0.80, 0.42, 0.12), "red": (0.65, 0.12, 0.10), "blue": (0.15, 0.30, 0.70), "green": (0.18, 0.45, 0.20),
    "yellow": (0.85, 0.70, 0.15), "purple": (0.40, 0.18, 0.55), "white": (0.80, 0.80, 0.78), "grey": (0.38, 0.38, 0.40),
    "black": (0.06, 0.06, 0.07), "brown": (0.32, 0.20, 0.10), "tan": (0.62, 0.48, 0.32), "pink": (0.80, 0.40, 0.52),
    "teal": (0.10, 0.50, 0.50), "cream": (0.78, 0.72, 0.58), "olive": (0.35, 0.38, 0.14), "maroon": (0.35, 0.08, 0.12),
    "navy": (0.08, 0.12, 0.35), "sand": (0.70, 0.58, 0.38), "rust": (0.55, 0.25, 0.10),
}
CROWD_PALETTE = ["cream", "tan", "sand", "olive", "brown", "grey", "rust", "teal", "maroon", "white"]

# ---- concepts: words -> catalog assets with real-world size. kit/pat select catalog items (regex over file stem), h = metres tall,
# r = footprint radius (m, for spacing), slope = max terrain slope (rise/run) it may stand on, lit = practical light spec.
def C(words, picks, h, r, slope=0.5, **kw):
    d = dict(words=words.split(), picks=picks, h=h, r=r, slope=slope); d.update(kw); return d

CONCEPTS = {
    "pine": C("pine fir conifer spruce evergreen forest tree trees woods", [("nature-kit", r"^tree_pine(Tall|Default|Round)[A-D]?$|^tree_cone$|^tree_cone_dark$")], 9.0, 1.4, 0.7),
    "tree": C("tree oak broadleaf deciduous", [("nature-kit", r"^tree_(default|detailed|oak|simple|tall|thin|fat)(_dark)?$")], 7.0, 1.6, 0.7),
    "dead tree": C("dead bare withered stump", [("nature-kit", r"^stump_(old|oldTall|round)$|^tree_thin_dark$")], 3.0, 0.8, 0.8),
    "palm": C("palm", [("nature-kit", r"^tree_palm(Tall|Short|Bend)?$")], 7.0, 1.2, 0.6),
    "bush": C("bush shrub hedge undergrowth thicket", [("nature-kit", r"^plant_bush(Large|Small|Detailed)?$")], 1.0, 0.7, 0.9),
    "grass": C("grass tuft meadow weeds", [("nature-kit", r"^grass(_large|_leafs)?$")], 0.5, 0.3, 1.0),
    "flowers": C("flower flowers blossom", [("nature-kit", r"^flower_(red|yellow|purple)[A-C]$")], 0.4, 0.25, 0.9),
    "mushroom": C("mushroom toadstool", [("nature-kit", r"^mushroom_(red|tan)(Group|Tall)?$")], 0.4, 0.3, 0.9),
    "boulder": C("boulder rock rocks stone stones rubble", [("nature-kit", r"^(rock|stone)_large[A-F]$")], 2.0, 1.4, 1.2),
    "pebble": C("pebble pebbles gravel small", [("nature-kit", r"^(rock|stone)_small[A-F]$")], 0.45, 0.35, 1.2),
    "log": C("log logs timber fallen", [("nature-kit", r"^log(_large)?$")], 0.6, 1.0, 0.6),
    "firewood": C("firewood woodpile stack", [("nature-kit", r"^log_stack(Large)?$")], 0.9, 0.8, 0.4),
    "campfire": C("campfire fire fireplace bonfire", [("nature-kit", r"^campfire_(logs|stones|bricks)$")], 0.5, 0.7, 0.3,
                  lit=dict(color=(1.0, 0.55, 0.22), energy=900, dz=0.5, times=["night", "dusk", "sunrise"])),
    "tent": C("tent camp shelter bivouac", [("nature-kit", r"^tent_(detailed|small)(Closed|Open)$")], 2.0, 1.8, 0.3),
    "house": C("house home cottage dwelling villager residence building", [("city-kit-suburban", r"^building-type-[a-u]$"),
              ("modular-buildings", r"^building-sample-house-[abc]$")], 5.5, 4.0, 0.25,
              lit=dict(color=(1.0, 0.62, 0.30), energy=320, dz=1.5, times=["night", "dusk"])),
    "hut": C("hut cabin shack hovel lodge", [("city-kit-suburban", r"^building-type-[a-u]$")], 3.6, 3.2, 0.25,
             lit=dict(color=(1.0, 0.62, 0.30), energy=260, dz=1.3, times=["night", "dusk"])),
    "tower": C("tower watchtower lookout keep", [("modular-buildings", r"^building-sample-tower-[abc]$")], 12.0, 4.5, 0.2),
    "windmill": C("windmill mill", [("fantasy-town-kit", r"^windmill$")], 9.0, 4.0, 0.15),
    "watermill": C("watermill", [("fantasy-town-kit", r"^watermill$")], 7.0, 4.0, 0.15),
    "stall": C("stall market booth stand", [("fantasy-town-kit", r"^stall(-green|-red)?$")], 2.6, 1.6, 0.2),
    "cart": C("cart wagon handcart", [("fantasy-town-kit", r"^cart(-high)?$")], 1.5, 1.4, 0.2),
    "fence": C("fence paddock railing", [("nature-kit", r"^fence_(simple|planks)$")], 1.1, 1.0, 0.3),
    "well": C("well", [("fantasy-town-kit", r"^fountain-round(-detail)?$")], 1.5, 1.4, 0.15),
    "lantern": C("lantern lamp", [("fantasy-town-kit", r"^lantern$")], 0.5, 0.25, 0.2,
                 lit=dict(color=(1.0, 0.70, 0.35), energy=120, dz=0.4, times=["night", "dusk"])),
    "torch": C("torch", [("fantasy-props-megakit", r"^Torch_Metal$")], 1.2, 0.2, 0.3,
               lit=dict(color=(1.0, 0.55, 0.2), energy=260, dz=1.1, times=["night", "dusk"])),
    "barrel": C("barrel cask", [("fantasy-props-megakit", r"^Barrel$")], 0.95, 0.4, 0.2),
    "crate": C("crate box", [("fantasy-props-megakit", r"^Crate_Wooden$")], 0.8, 0.5, 0.2),
    "chest": C("chest treasure", [("fantasy-props-megakit", r"^Chest_Wood$")], 0.6, 0.45, 0.2),
    "bench": C("bench seat", [("graveyard-kit", r"^bench$")], 0.5, 0.9, 0.2),
    "statue": C("statue monument obelisk", [("nature-kit", r"^statue_(column|obelisk|block)$")], 2.5, 0.8, 0.3),
    "grave": C("grave gravestone tomb cross", [("graveyard-kit", r"^gravestone-(round|bevel|cross|wide)$")], 1.0, 0.5, 0.3),
    "bridge": C("bridge", [("nature-kit", r"^bridge_wood$")], 1.0, 2.0, 0.2),
    "canoe": C("canoe boat", [("nature-kit", r"^canoe$")], 0.5, 1.6, 0.1),
    "signpost": C("signpost sign", [("survival-kit", r"^signpost(-single)?$")], 1.6, 0.4, 0.3),
    "cactus": C("cactus", [("nature-kit", r"^cactus_(short|tall)$")], 2.0, 0.5, 0.5),
    "haybale": C("hay haybale", [("graveyard-kit", r"^hay-bale$")], 0.9, 0.7, 0.2),
    "crop": C("crop crops field vegetable farm", [("nature-kit", r"^crop_(carrot|melon|pumpkin|turnip)$")], 0.5, 0.4, 0.2),
}
FILL_ORDER = ["pine", "tree", "boulder", "bush", "grass", "flowers"]

# ---- camera shots: distance/height are multiples of the subject size s (character height or area radius) ----
# (dist, height, lens) at s=1; "move" = default camera motion over the shot.
SHOTS = {                      # "frame": what must fit in the picture for a person (bust = head to chest, waist = head to hips); "aim" lifts the aim point (m)
    "close":        dict(d=1.5, h=0.92, lens=52, move="push", frame="bust", aim=0.33),
    "medium":       dict(d=2.0, h=0.85, lens=44, move="push", frame="waist", aim=0.15),
    "wide":         dict(d=4.0, h=0.9, lens=32, move="orbit"),
    "full":         dict(d=2.8, h=0.8, lens=38, move="orbit"),
    "low":          dict(d=2.4, h=0.15, lens=28, move="rise"),
    "high":         dict(d=4.0, h=2.2, lens=34, move="orbit"),
    "aerial":       dict(d=9.0, h=6.0, lens=30, move="orbit"),
    "establishing": dict(d=7.0, h=1.6, lens=26, move="pull"),
    "follow":       dict(d=2.6, h=0.9, lens=38, move="static"),
    "profile":      dict(d=1.8, h=0.85, lens=45, move="push", frame="waist", aim=0.15),
    "over":         dict(d=1.5, h=0.95, lens=40, move="push", frame="waist", aim=0.15),
}
CAM_MOVES = ("push", "pull", "orbit", "rise", "static", "descend", "arc", "zoom")
# When the story names no move, every cut gets another one from its shot type's pool (never the same move twice in a row on the same kind of shot).
# arc = circle round the subject while closing in; zoom = the lens punches in without the camera moving.
MOVE_POOL = {"close": ("push", "arc", "zoom", "orbit"), "medium": ("orbit", "push", "arc", "pull"), "profile": ("arc", "push", "orbit"), "over": ("push", "arc", "orbit"),
             "wide": ("pull", "orbit", "rise", "arc"), "full": ("orbit", "arc", "pull", "descend"), "low": ("rise", "arc", "push", "orbit"),
             "high": ("descend", "orbit", "pull"), "aerial": ("orbit", "descend", "pull"), "establishing": ("pull", "rise", "orbit"), "follow": ("static", "arc")}
HUMAN_H = 1.8            # mannequin height (m) at scale 1.0
GRAVITY = 9.81

# natural clip lengths in seconds (measured from the packs); loops end in _Loop or are listed here as looping holds
CLIP_LEN = {"Chest_Open": 1.37, "ClimbUp_1m_RM": 0.67, "Consume": 1.33, "Crouch_Fwd_Loop": 2.0, "Crouch_Idle_Loop": 2.93, "Dance_Loop": 1.0,
    "Death01": 2.4, "Driving_Loop": 1.67, "Farm_Harvest": 2.5, "Farm_PlantSeed": 2.77, "Farm_Watering": 3.8, "Fixing_Kneeling": 5.2,
    "Hit_Chest": 0.33, "Hit_Head": 0.43, "Hit_Knockback": 0.83, "Idle_FoldArms_Loop": 2.5, "Idle_Lantern_Loop": 2.5, "Idle_Loop": 2.5,
    "Idle_No_Loop": 2.5, "Idle_Rail_Call": 2.5, "Idle_Rail_Loop": 2.5, "Idle_Shield_Break": 1.07, "Idle_Shield_Loop": 2.5,
    "Idle_TalkingPhone_Loop": 2.93, "Idle_Talking_Loop": 2.93, "Idle_Torch_Loop": 1.27, "Interact": 2.0, "Jog_Fwd_Loop": 0.93,
    "Jump_Land": 1.27, "Jump_Loop": 2.5, "Jump_Start": 1.33, "LayToIdle": 1.53, "Melee_Hook": 0.47, "NinjaJump_Idle_Loop": 2.0,
    "NinjaJump_Land": 1.27, "NinjaJump_Start": 0.97, "OverhandThrow": 1.33, "PickUp_Table": 0.83, "Pistol_Aim_Neutral": 0.17,
    "Pistol_Idle_Loop": 1.67, "Pistol_Reload": 1.67, "Pistol_Shoot": 0.63, "Punch_Cross": 1.0, "Punch_Enter": 0.87, "Punch_Jab": 0.87,
    "Push_Loop": 2.67, "Roll": 1.47, "Shield_OneShot": 0.83, "Sitting_Enter": 1.3, "Sitting_Exit": 1.03, "Sitting_Idle_Loop": 1.67,
    "Sitting_Talking_Loop": 2.93, "Slide_Exit": 0.5, "Slide_Loop": 2.0, "Slide_Start": 0.83, "Spell_Simple_Enter": 0.53,
    "Spell_Simple_Exit": 0.43, "Spell_Simple_Idle_Loop": 2.1, "Spell_Simple_Shoot": 0.5, "Sprint_Loop": 0.67, "Swim_Fwd_Loop": 1.33,
    "Swim_Idle_Loop": 3.33, "Sword_Attack": 1.53, "Sword_Block": 1.23, "Sword_Idle": 1.67, "Sword_Regular_A": 0.43, "Sword_Regular_B": 0.53,
    "Sword_Regular_C": 2.0, "Sword_Regular_Combo": 3.0, "TreeChopping_Loop": 0.97, "Walk_Carry_Loop": 2.0, "Walk_Formal_Loop": 1.33,
    "Walk_Loop": 1.33, "Yes": 2.5, "Zombie_Idle_Loop": 1.33, "Zombie_Scratch": 1.8, "Zombie_Walk_Fwd_Loop": 1.33}
# Group actions. A crowd that all crouch/flinch/gesture at the same moment looks like one body, so for these clips only the person(s) the lead is
# facing play the action; everybody else stays in their own calm idle (below). `"sync": true` or `"react": "all"` on the action overrides it.
# Anything else (walking, working, dancing, sitting ...) is done by the whole group, but every member gets their own start time, speed and phase.
SOLO = {"Crouch_Idle_Loop", "Fixing_Kneeling", "Hit_Chest", "Hit_Head", "Hit_Knockback", "Slide_Start", "Zombie_Scratch", "Interact", "Chest_Open"}
TALK = {"Idle_Talking_Loop", "Idle_Rail_Call", "Idle_No_Loop", "Yes", "Idle_TalkingPhone_Loop"}     # a few speak/gesture, the rest listen
AMBIENT = (("Idle_Loop", 5), ("Idle_FoldArms_Loop", 2), ("Idle_Talking_Loop", 1))                    # background behaviour, weighted
AMBIENT_LISTEN = (("Idle_Loop", 5), ("Idle_FoldArms_Loop", 2), ("Yes", 1))
# Who a character is: everybody who is not the lead gets an own resting pose (the idle he stands in whenever he has nothing to do), an own walk, an own tempo.
PERSONA_IDLE = (("Idle_Loop", 4), ("Idle_FoldArms_Loop", 3), ("Idle_Talking_Loop", 1))
PERSONA_WALK = (("Walk_Loop", 3), ("Walk_Formal_Loop", 2))
# one-shots that should HOLD their last pose (lying down, sitting) rather than snap back to idle
HOLDS = {"Death01", "Sitting_Enter", "Jump_Land", "Hit_Knockback", "Slide_Start"}
# Body state: a body is UP (on its feet; crouching counts), LIE (on the floor), SLIDE (on its back, skidding) or SIT. A clip needs one state to start from
# and leaves another; the compiler never lets an action start from the wrong one (no standing up through the floor, no second fall from the ground).
BODY = {"Death01": ("UP", "LIE"), "Hit_Knockback": ("UP", "LIE"), "LayToIdle": ("LIE", "UP"), "Slide_Start": ("UP", "SLIDE"),
        "Slide_Loop": ("SLIDE", "SLIDE"), "Slide_Exit": ("SLIDE", "UP"), "Sitting_Enter": ("UP", "SIT"), "Sitting_Idle_Loop": ("SIT", "SIT"),
        "Sitting_Talking_Loop": ("SIT", "SIT"), "Sitting_Exit": ("SIT", "UP")}
GETUP = {"LIE": ("LayToIdle", 1.4), "SLIDE": ("Slide_Exit", 1.0), "SIT": ("Sitting_Exit", 1.0)}      # state -> (clip that stands the body up, speed)
SITDOWN = ("Sitting_Enter", 1.0)
KEEP = {"LIE": "Death01", "SLIDE": "Slide_Loop", "SIT": "Sitting_Idle_Loop"}                       # state -> clip that holds it through beats where the character does nothing else
LYING = {"Death01", "Hit_Knockback"}                       # clips that put a standing body on the floor
LAND_HARD = 4.0          # a fall of at least this many metres ends lying on the ground (Hit_Knockback); a shorter one lands in a crouch (Jump_Land)
SLIP_LEAD = 0.35         # a slip that ends in a fall shows only the legs going from under him; the tumble takes over
