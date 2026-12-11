"""Automatic rig + animations for humanoid characters.

The skeleton (Unreal/UE4 mannequin bone names) and the skin weights are made by
blender_scripts/rig.py; animations come from the Quaternius Universal Animation Library 1 & 2 (CC0),
stored in models/animations/ual1.glb and ual2.glb, retargeted onto each character.
"""
from __future__ import annotations

from datetime import datetime

from . import config

# id (= clip name in the exported files), library, action in the library, French label, in the default set
ANIMATIONS = [
    ("Idle_Loop", "ual1", "Idle_Loop", "Repos (idle)", True),
    ("Walk_Loop", "ual1", "Walk_Loop", "Marche", True),
    ("Jog_Fwd_Loop", "ual1", "Jog_Fwd_Loop", "Course", True),
    ("Sprint_Loop", "ual1", "Sprint_Loop", "Sprint", True),
    ("Jump_Start", "ual1", "Jump_Start", "Saut : impulsion", True),
    ("Jump_Loop", "ual1", "Jump_Loop", "Saut : en l'air", True),
    ("Jump_Land", "ual1", "Jump_Land", "Saut : réception", True),
    ("Punch_Jab", "ual1", "Punch_Jab", "Coup de poing", True),
    ("Sword_Attack", "ual1", "Sword_Attack", "Attaque à l'épée", True),
    ("Hit_Chest", "ual1", "Hit_Chest", "Touché", True),
    ("Death01", "ual1", "Death01", "Mort", True),
    ("Idle_Talking_Loop", "ual1", "Idle_Talking_Loop", "Parler", False),
    ("Walk_Formal_Loop", "ual1", "Walk_Formal_Loop", "Marche posée", False),
    ("Crouch_Idle_Loop", "ual1", "Crouch_Idle_Loop", "Accroupi", False),
    ("Crouch_Fwd_Loop", "ual1", "Crouch_Fwd_Loop", "Marche accroupie", False),
    ("Roll", "ual1", "Roll", "Roulade", False),
    ("Punch_Cross", "ual1", "Punch_Cross", "Direct du droit", False),
    ("Sword_Idle", "ual1", "Sword_Idle", "Garde à l'épée", False),
    ("Sword_Regular_Combo", "ual2", "Sword_Regular_Combo", "Combo à l'épée", False),
    ("Sword_Block", "ual2", "Sword_Block", "Parade à l'épée", False),
    ("Idle_Shield_Loop", "ual2", "Idle_Shield_Loop", "Garde au bouclier", False),
    ("Shield_OneShot", "ual2", "Shield_OneShot", "Coup de bouclier", False),
    ("OverhandThrow", "ual2", "OverhandThrow", "Lancer", False),
    ("Spell_Simple_Shoot", "ual1", "Spell_Simple_Shoot", "Lancer un sort", False),
    ("Spell_Simple_Idle_Loop", "ual1", "Spell_Simple_Idle_Loop", "Sort : préparation", False),
    ("Pistol_Idle_Loop", "ual1", "Pistol_Idle_Loop", "Pistolet : garde", False),
    ("Pistol_Shoot", "ual1", "Pistol_Shoot", "Pistolet : tir", False),
    ("Pistol_Reload", "ual1", "Pistol_Reload", "Pistolet : recharger", False),
    ("Hit_Head", "ual1", "Hit_Head", "Touché à la tête", False),
    ("Hit_Knockback", "ual2", "Hit_Knockback", "Projeté en arrière", False),
    ("Interact", "ual1", "Interact", "Interagir", False),
    ("PickUp_Table", "ual1", "PickUp_Table", "Ramasser", False),
    ("Push_Loop", "ual1", "Push_Loop", "Pousser", False),
    ("Chest_Open", "ual2", "Chest_Open", "Ouvrir un coffre", False),
    ("Consume", "ual2", "Consume", "Boire / manger", False),
    ("Walk_Carry_Loop", "ual2", "Walk_Carry_Loop", "Porter un objet", False),
    ("TreeChopping_Loop", "ual2", "TreeChopping_Loop", "Couper du bois", False),
    ("Farm_Harvest", "ual2", "Farm_Harvest", "Récolter", False),
    ("Sitting_Idle_Loop", "ual1", "Sitting_Idle_Loop", "Assis", False),
    ("Sitting_Enter", "ual1", "Sitting_Enter", "S'asseoir", False),
    ("Sitting_Exit", "ual1", "Sitting_Exit", "Se lever", False),
    ("Swim_Fwd_Loop", "ual1", "Swim_Fwd_Loop", "Nage", False),
    ("Swim_Idle_Loop", "ual1", "Swim_Idle_Loop", "Nage sur place", False),
    ("Idle_FoldArms_Loop", "ual2", "Idle_FoldArms_Loop", "Bras croisés", False),
    ("Yes", "ual2", "Yes", "Oui (hochement)", False),
    ("Idle_No_Loop", "ual2", "Idle_No_Loop", "Non (de la tête)", False),
    ("Dance_Loop", "ual1", "Dance_Loop", "Danse", False),
    ("Zombie_Idle_Loop", "ual2", "Zombie_Idle_Loop", "Zombie : repos", False),
    ("Zombie_Walk_Fwd_Loop", "ual2", "Zombie_Walk_Fwd_Loop", "Zombie : marche", False),
    ("Zombie_Scratch", "ual2", "Zombie_Scratch", "Zombie : attaque", False),
    ("ClimbUp_1m_RM", "ual2", "ClimbUp_1m_RM", "Escalader (1 m)", False),
    ("Slide_Loop", "ual2", "Slide_Loop", "Glissade", False),
    ("Driving_Loop", "ual1", "Driving_Loop", "Conduire", False),
    ("Fixing_Kneeling", "ual1", "Fixing_Kneeling", "Réparer (à genoux)", False),
    ("Idle_Torch_Loop", "ual1", "Idle_Torch_Loop", "Tenir une torche", False),
    ("LayToIdle", "ual2", "LayToIdle", "Se relever du sol", False),
]
_BY_ID = {a[0]: a for a in ANIMATIONS}


def libraries() -> dict:
    return {"ual1": config.ANIM_LIBRARY / "ual1.glb", "ual2": config.ANIM_LIBRARY / "ual2.glb"}


def list_animations() -> list[dict]:
    libs = {k: p.exists() for k, p in libraries().items()}
    return [{"id": a[0], "label": a[3], "default": a[4]} for a in ANIMATIONS if libs.get(a[1])]


def default_animations() -> list[str]:
    return [a["id"] for a in list_animations() if a["default"]]


def rig(studio, job, aid: str, animations: list[str] | None, lo: float = 0.0, hi: float = 1.0) -> dict:
    asset = studio.lib.load(aid)
    model = asset.get("model")
    if not model:
        raise RuntimeError("Génère d'abord le modèle 3D avant de le riguer.")
    if asset.get("kind") == "kit":
        raise RuntimeError("Un kit de décor ne se rigue pas : rigue le personnage du kit séparément.")
    d = studio.lib.dir(aid)
    static = model.get("static_file") or model["file"]
    if not (d / static).exists():
        raise RuntimeError(f"Fichier du modèle introuvable : {static}")
    if animations is None:
        animations = default_animations()
    unknown = [a for a in animations if a not in _BY_ID]
    if unknown:
        raise RuntimeError(f"Animation(s) inconnue(s) : {', '.join(unknown)}")
    libs = libraries()
    anims = []
    for a in animations:
        _, lib, action, _, _ = _BY_ID[a]
        if not libs[lib].exists():
            raise RuntimeError("Bibliothèque d'animations absente (models/animations).")
        anims.append({"library": lib, "action": action, "name": a})
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = f"model_rigged_{stamp}.glb"
    res = studio._blender(job, "rig.py", {
        "input_glb": str(d / static),
        "output_glb": str(d / out),
        "libraries": {k: str(v) for k, v in libs.items()},
        "animations": anims,
        "debug_png": str(d / "rig_debug.png"),
        "name": (asset.get("name") or "Character")[:40],
    }, lo, hi, f"Squelette, poids de peau et {len(anims)} animation(s)")
    for w in res.get("warnings", []):
        job.log("Attention : " + w)
    asset = studio.lib.load(aid)
    old_rig = asset.get("rig")
    if old_rig and old_rig.get("file") and old_rig["file"] != out and (d / old_rig["file"]).exists():
        hist = d / "history"
        hist.mkdir(exist_ok=True)
        (d / old_rig["file"]).replace(hist / old_rig["file"])
    model = asset["model"]
    model["static_file"] = static
    model["file"] = out
    asset["rig"] = {
        "file": out,
        "static_file": static,
        "skeleton": "UE4 Mannequin (root, pelvis, spine_01-03, neck_01, head, clavicle/upperarm/lowerarm/hand, "
                    "thigh/calf/foot/ball _l/_r)",
        "bones": res.get("bones"),
        "animations": res.get("clips", []),
        "animation_ids": animations,
        "pose": res.get("pose"),
        "warnings": res.get("warnings", []),
        "seconds": res.get("seconds"),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    studio.lib.save(asset)
    job.log(f"Rig prêt : {res.get('bones')} os, {len(res.get('clips', []))} animation(s), pose {res.get('pose')}")
    return asset["rig"]


def rig_asset(studio, job) -> dict:
    p = job.params
    aid = p["asset_id"]
    job.asset_id = aid
    info = rig(studio, job, aid, p.get("animations"), 0.0, 0.97 if p.get("export_targets") else 1.0)
    studio._auto_exports(job, p, 0.97, 1.0)
    return {"asset": studio.public(aid), "rig": info}
