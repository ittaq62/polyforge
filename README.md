# Polyforge : texte ou image vers modèle 3D, en local et gratuit

Tu écris ce que tu veux (en français), Polyforge génère des images de référence, tu choisis la meilleure,
et il en fait un vrai modèle 3D texturé (matériaux PBR), à la bonne échelle, prêt pour ton moteur de jeu,
ton imprimante 3D ou un rendu. Les personnages humanoïdes peuvent être rigués et animés automatiquement.

Tout tourne sur ta carte graphique : pas d'abonnement, pas de crédits, pas d'envoi en ligne.

## Prérequis

- Windows 10 ou 11 (64 bits).
- Une carte graphique NVIDIA avec au moins 10 Go de mémoire vidéo et un pilote à jour
  (testé sur une RTX 3080 10 Go).
- 32 Go de RAM recommandés.
- Environ 50 Go d'espace disque libre (l'installation complète occupe environ 47 Go).
- Une connexion Internet pour l'installation seulement : ensuite, tout fonctionne hors ligne.

## Installation

1. Télécharge le dépôt (bouton « Code » puis « Download ZIP », ou `git clone`) dans un dossier dont le chemin
   est court, par exemple `C:\Polyforge`.
2. Lance `Installer.bat`. Il télécharge les moteurs portables (TRELLIS.2 et Blender), vérifie leurs empreintes
   SHA-256, installe leurs dépendances Python, puis télécharge les modèles d'IA. Compte une à deux heures selon
   ta connexion. Il peut être relancé sans risque : ce qui est déjà installé est ignoré.
3. Lance `Polyforge.bat`.

| Fichier | Rôle |
|---|---|
| `Installer.bat` | Installe les moteurs, les modèles d'IA et les compléments (une seule fois). |
| `Polyforge.bat` | Lance Polyforge et ouvre l'interface dans le navigateur : http://127.0.0.1:7878 |
| `polyforge-cli.bat` | Polyforge en ligne de commande. |

## Ce que fait Polyforge

- **Texte → 3D** : ton prompt est traduit et enrichi par une IA locale (le prompt final reste visible et
  modifiable), puis plusieurs images candidates sont générées. Tu choisis celle qui te plaît (ou tu en demandes
  d'autres), puis le modèle 3D est généré à partir d'elle. Le bouton « Tout générer d'un coup » choisit
  automatiquement la meilleure image. Un long cahier des charges (plusieurs phrases, une liste) est condensé
  en une description fidèle qui garde chaque élément visible. L'IA n'ajoute jamais d'usure, de poussière ou de
  rouille que tu n'as pas demandées : elles finissent en taches et en grain sur le modèle 3D.
- **Image → 3D** : glisse une photo ou un dessin. L'option « nettoyer l'image » la redessine proprement
  (fond blanc, objet entier) avant la 3D.
- **Scène → kit d'objets** : « la forge d'un forgeron médiéval » devient un kit de plusieurs objets séparés
  (enclume, foyer, tonneaux...) dans le même style, à la bonne échelle, avec une disposition d'exemple
  exportable en un seul fichier. Compte environ 6 min pour 4 objets en Brouillon : toutes les images sont
  faites d'abord, puis toute la 3D, pour ne charger chaque modèle d'IA qu'une fois.
- **Qualité au choix** : Brouillon (~1 min), Standard (~3 min), Qualité max (~8-15 min).
- **Styles** : réaliste, stylisé, cartoon, anime, low-poly, voxel, figurine, argile, sci-fi, fantasy.
- **Retexturer** : « rouillé et abîmé », « en or », « version hiver »... la forme est conservée, seules
  les textures changent.
- **Surfaces lisses** : chaque modèle est lissé à la fin de la génération. Les petites ondulations qui donnent
  un aspect granuleux sous la lumière disparaissent ; les arêtes vives, les entrées d'air et les textures
  restent (les plis très fins s'adoucissent un peu en « Moyen » et « Fort »). En « Auto », le lissage est
  moyen pour les véhicules, bâtiments, meubles, armes et objets, et léger pour les personnages, créatures et
  éléments naturels, dont le relief est souvent un vrai détail. Le niveau se règle dans « Réglages avancés ».
  Pour un modèle déjà créé, « Lisser la surface » le reconstruit avec un autre niveau, sans le régénérer
  (de 1 à 5 min selon la qualité ; pas pour un kit ni un modèle retexturé). L'ancienne version est gardée
  dans `history/`, et les versions optimisées sont à refaire.
- **Versions optimisées (LOD)** : même objet avec moins de triangles et des textures plus petites,
  pour le jeu.
- **Rig + animations** : squelette humanoïde automatique (noms du mannequin Unreal : `pelvis`, `spine_01`,
  `upperarm_l`...), poids de peau, et plus de 50 animations au choix (repos, marche, course, sauts, attaques à
  l'épée, coups, mort, nage, danse...). Les animations viennent de la Universal Animation Library de Quaternius
  (CC0, libres pour tout usage). Meilleur résultat : personnage en pose A, bras écartés du corps (le studio
  le demande par défaut). Une cape, une robe longue ou un manteau ne sont pas des tissus simulés : ils suivent
  le bassin et le dos, et se déforment un peu quand les bras ou les jambes bougent beaucoup.
- **Bibliothèque** : toutes tes créations sont dans le dossier `library/`, avec leurs images, leurs versions
  précédentes et leurs exports. La corbeille est `library/_corbeille/`.

## Mémoire et vitesse

Le studio mesure la mémoire vidéo libre à chaque chargement et place sur la carte graphique tout ce qui y
tient (le reste passe par la RAM, plus lentement). Pour aller plus vite :

- Ferme les applications qui utilisent la carte graphique (jeux, Unity/Unreal ouverts, beaucoup d'onglets).
- Désactive l'overlay NVIDIA et l'Instant Replay (Alt+Z dans l'application NVIDIA) : ils réservent
  environ 2,5 Go de mémoire vidéo.
- Le bouton « Libérer la VRAM » de l'interface décharge les modèles d'IA quand tu veux jouer ou utiliser
  un autre logiciel 3D.
- La RAM compte aussi : une génération Standard garde environ 12 Go de réseaux en mémoire pour que la
  suivante démarre vite. Dès que le studio passe à un autre modèle d'IA (images, retexture), cette mémoire
  est rendue à Windows. Si la RAM libre manque, le studio relâche les réseaux les plus anciens et les relit
  sur le disque quand il en a besoin (plus lent, mais sans saturer le PC).

## Limites connues

- **Verre, flammes, fumée** : les modèles sont opaques. Un verre transparent devient une surface claire
  et ce qui se trouve derrière (la flamme d'une lanterne, le liquide d'une bouteille) n'est pas reproduit.
  Pour une flamme visible, ajoute-la dans ton moteur de jeu (particules, lumière).
- **Reflets de l'image de référence** : un reflet très marqué sur la photo (carrosserie noire brillante, chrome)
  peut rester peint en clair sur le modèle 3D. Parmi les images proposées, choisis celle aux reflets les plus doux.
- **Capes, robes longues** : voir « Rig + animations » plus haut.
- **Personnages** : le rig automatique vise les humanoïdes (deux bras, deux jambes). Les créatures à
  quatre pattes, ailes ou queues sont bien générées en 3D, mais leur rig automatique n'est pas fiable.

## Exports

Dans l'interface, choisis le format dans la carte « Exporter » puis clique sur « Exporter » : le studio retient
ton dernier choix. Les fichiers apparaissent juste en dessous, les exports précédents restent dans une liste repliée.

| Cible | Fichiers | Dans le moteur |
|---|---|---|
| Unity | `.glb` + `.fbx` + textures séparées | Le plus fidèle : paquet glTFast et le `.glb`. Le `.fbx` marche aussi. |
| Unreal | `.glb` + `.fbx` + textures (ORM) | Import glTF natif (UE5), ou le `.fbx`. Le squelette suit les noms du mannequin UE4. |
| Godot | `.glb` | Glisser le fichier dans le projet. |
| Three.js / web | `.glb` compressé (Draco, textures WebP) | `GLTFLoader` + `DRACOLoader`. |
| Impression 3D | `.stl`, `.3mf`, `.obj` | Maillage plein et fermé, à la taille choisie en mm. |
| Autres | `.glb`, `.fbx`, `.obj`, `.usdz` | Blender, Maya, 3ds Max, iPhone/AR... |

L'avant des modèles regarde vers +Z en glTF (convention Godot, Three.js et Unity), l'origine est au sol, au
centre, et l'échelle est réelle (en mètres).

## Avec un assistant de code IA (MCP)

Polyforge inclut un serveur MCP (transport stdio) : un assistant de code ou un éditeur compatible MCP peut
créer de vrais modèles 3D pendant qu'il construit ton jeu. Déclare-le dans la configuration MCP de ton outil,
en remplaçant `C:\chemin\vers\polyforge` par le dossier où se trouve Polyforge :

```json
{
  "mcpServers": {
    "polyforge": {
      "type": "stdio",
      "command": "C:\\chemin\\vers\\polyforge\\engines\\trellis2\\code\\venv\\Scripts\\python.exe",
      "args": ["C:\\chemin\\vers\\polyforge\\studio\\mcp_server.py"]
    }
  }
}
```

L'assistant peut alors appeler `generate_3d_model`, `generate_scene_kit`, `image_to_3d_model`,
`export_3d_model`, `optimize_3d_model`, `retexture_3d_model`, `rig_and_animate`, `list_3d_models`... et déposer
les fichiers directement dans ton projet de jeu. Polyforge démarre tout seul s'il n'est pas déjà lancé.

## Ligne de commande

```powershell
.\polyforge-cli.bat generate "un coffre au trésor en bois cerclé de fer" --style stylized --export unity --out C:\MonJeu\Assets\Models
.\polyforge-cli.bat kit "la forge d'un forgeron médiéval" --count 5 --export godot --out .\models
.\polyforge-cli.bat image photo.png --cleanup --name "Robot" --export godot --out .\models
.\polyforge-cli.bat rig <id> --anim Idle_Loop --anim Walk_Loop
.\polyforge-cli.bat export <id> print --size-mm 120 --out .\impression
.\polyforge-cli.bat list
```

## Sous le capot

| Brique | Rôle | Licence |
|---|---|---|
| [TRELLIS.2-4B](https://github.com/microsoft/TRELLIS.2) (Microsoft) | image → maillage 3D + matériaux PBR, retexturage | MIT |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Black Forest Labs) | images de référence, retouches, et son encodeur Qwen3 comme IA de traduction | Apache 2.0 |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | détourage | MIT |
| [Blender 5.2 LTS](https://www.blender.org/) | échelle, origine, miniatures, rig, exports | GPL (outil) |
| [Universal Animation Library 1 & 2](https://quaternius.com/) (Quaternius) | animations | CC0 |
| [three.js](https://threejs.org/) | visualiseur 3D | MIT |

Toutes ces licences autorisent l'usage commercial des modèles générés (le détourage interne de TRELLIS.2,
RMBG-2.0, non commercial, est remplacé par BiRefNet).

## Dossiers

- `studio/` : le code de Polyforge (serveur, interface web, CLI, MCP, scripts Blender).
- `engines/` : TRELLIS.2 (avec son Python) et Blender, portables (installés par `Installer.bat`).
- `models/` : FLUX.2 klein et BiRefNet (installés par `Installer.bat`), et la bibliothèque d'animations
  (incluse dans le dépôt).
- `library/` : tes créations (créé au premier lancement, jamais publié).
- `logs/` : journaux du serveur.

## Licence

Le code de Polyforge est sous licence MIT (voir `LICENSE`). Les composants tiers gardent leur propre licence :
voir `THIRD_PARTY_NOTICES.md` et le tableau « Sous le capot ».
