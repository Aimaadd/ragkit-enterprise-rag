# Connecteur `filesystem`

Indexe un répertoire local. `source_system = "filesystem"`, `emits_deletes = False`.

```yaml
connectors:
  - name: samples
    type: filesystem
    default_acl: [public]
    options:
      path: ./samples
      include: ["**/*"]          # globs (défaut)
      exclude: ["**/.*", "**/.*/**"]   # défaut : fichiers/dossiers cachés
      follow_symlinks: false
      max_file_mb: 50
```

| Option | Défaut | Rôle |
|---|---|---|
| `path` | (requis) | Répertoire racine |
| `include` | `["**/*"]` | Globs relatifs à la racine (`**` traverse les dossiers, `*` non). Un motif sans `/` s'applique au nom de fichier à toute profondeur (`*.pdf`). |
| `exclude` | fichiers cachés | **Remplace** le défaut. Les sidecars (`_acl.yaml`, `*.meta.yaml`) ne sont jamais indexés comme documents. |
| `follow_symlinks` | `false` | Liens symboliques ignorés par défaut (boucles gérées si `true`) |
| `max_file_mb` | `50` | Fichiers plus gros ignorés (warning) |

## Champs produits

- `source_id` = chemin relatif POSIX ; `url` = URI `file://` ; `filename` = nom du fichier.
- `version` = préfixe SHA-256 (16 hex) du contenu (sauf `version` du sidecar).
- `mime_type` : `mimetypes` + surcharges (`.md`, `.docx`, `.pptx`, `.xlsx`, `.eml`...).
- `title` : sidecar > premier titre markdown `# ...` (`.md`) > nom de fichier « humanisé » (`politique_conges.txt` -> « Politique conges »).
- `source_updated_at` = mtime du fichier. `metadata` = `config.metadata` + `{"path": ...}` + `metadata` du sidecar.
- `acl` : sidecar `acl` > `_acl.yaml` le plus proche > vide (donc `config.default_acl`).

## Sidecars (format contractuel)

### `_acl.yaml` — permissions d'un répertoire

```yaml
principals: [group:rh, user:alice@example.com]
```

S'applique **récursivement** au répertoire et à ses sous-répertoires ; le fichier le plus proche du document gagne (pas de fusion). Un `_acl.yaml` invalide rend tous les fichiers concernés **ignorés** (échec « fermé », jamais d'ouverture accidentelle).

### `<nom_du_fichier>.meta.yaml` — métadonnées d'un fichier

Placé à côté du fichier (`politique.pdf` -> `politique.pdf.meta.yaml`). Toutes les clés sont optionnelles et **remplacent** les valeurs déduites :

```yaml
title: Politique de voyage
version: "v3"                 # sinon hash du contenu
status: active                # active | obsolete | draft
valid_from: 2024-01-01        # YYYY-MM-DD
valid_to: 2024-12-31
owner: rh@example.com
language: fr
acl: [group:managers]         # remplace _acl.yaml
metadata: { categorie: rh, tags: [voyage] }
```

Un sidecar invalide (YAML cassé, `status` inconnu, date invalide) fait ignorer ce seul fichier (erreur loguée). Clés inconnues : ignorées avec warning.

## Synchronisation

- `cursor` = timestamp ISO du début de la dernière synchro. Un fichier est **SEEN** si `max(mtime fichier, mtime sidecar, mtime du _acl.yaml applicable) <= cursor`, sinon **UPSERT** : modifier un sidecar ou un `_acl.yaml` re-déclenche donc les fichiers concernés.
- Un fichier illisible est loggué, émis en SEEN (pas de suppression erronée) et le curseur est maintenu avant son mtime pour qu'il soit réessayé.
- Limite : **supprimer** un sidecar ou un `_acl.yaml` ne change aucun mtime de fichier ; lancer une synchro complète (`cursor=None`) pour l'appliquer.
