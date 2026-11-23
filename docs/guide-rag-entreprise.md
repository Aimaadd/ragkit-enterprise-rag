# Guide de construction d'un RAG d'entreprise en production

Guide générique, indépendant de l'entreprise, pour construire un système RAG (Retrieval-Augmented Generation) robuste, sécurisé et évaluable. Dimensionné pour une organisation de 1 000 à 5 000 personnes (1 à 5 M de chunks, quelques milliers d'utilisateurs). Les choix technologiques sont donnés avec des alternatives ; adaptez-les à votre cloud, vos contraintes de souveraineté et vos compétences.

> Ce document est la spécification de référence de `ragkit`. Les sections indiquent, entre crochets, le module qui les implémente.

## 1. Principes directeurs

1. **La qualité du corpus prime sur la sophistication du modèle.** Prévoir un propriétaire métier du corpus.
2. **Évaluer avant d'optimiser.** Aucun changement (chunking, modèle, prompt) sans jeu d'évaluation de référence.
3. **Les droits d'accès suivent le document.** Les ACL de la source sont appliquées à la requête de recherche, jamais après génération.
4. **Toute réponse est sourcée.** Citation du document, de la version et de la section. Sans source, le système dit « je ne sais pas ».
5. **Le statut des documents compte.** Un document périmé ne doit pas être récupéré par défaut.
6. **Découplage.** Chaque brique (parsing, embeddings, vector store, LLM) doit être remplaçable sans réécrire le reste.
7. **Commencer par un périmètre étroit**, le valider, puis élargir.

## 2. Architecture cible

```
SOURCES     SharePoint · Google Drive · Confluence · GED · ServiceNow · Jira · S3/Blob · SQL · Emails · Web
   ▼
INGESTION   Connecteurs → File de messages → Parsing/OCR → Nettoyage → Chunking structuré → Enrichissement → Embeddings
   ▼
STOCKAGE    Object storage (bruts) │ PostgreSQL (métadonnées, ACL, versions) │ Index vectoriel │ Index lexical (BM25)
   ▼
RETRIEVAL   Réécriture requête → Recherche hybride (dense + BM25 + filtres ACL) → Fusion RRF → Reranker → top-k
   ▼
GÉNÉRATION  Passerelle LLM (routage, quotas, cache, fallback) → Prompt sourcé → Garde-fous → Réponse streamée + citations
   ▼
APPLICATION API (FastAPI) · SSO · Chat web / Teams / Slack · Feedback

TRANSVERSE : AuthN/AuthZ · Chiffrement · Observabilité · Évaluation CI · Coûts · Audit · Conformité (RGPD, AI Act)
```

## 3. Stack technologique (une option par ligne)

| Brique | Recommandé | Alternatives |
|---|---|---|
| Langage | Python 3.12 | TypeScript (API/front) |
| API | FastAPI + Uvicorn | Node/NestJS, Go |
| Orchestration ingestion | Dagster | Airflow, Prefect, Temporal |
| File de messages | Kafka / Redpanda | RabbitMQ, SQS, Azure Service Bus, Pub/Sub |
| Parsing documents | Docling | Unstructured, Azure DI, Textract, LlamaParse |
| OCR | Tesseract / PaddleOCR | Azure DI, Textract, Google Document AI |
| Base relationnelle | PostgreSQL 16 | Cloud SQL, Aurora, Azure PG |
| Vector store | pgvector (HNSW) | Qdrant, Weaviate, OpenSearch k-NN, Milvus, Pinecone |
| Index lexical | OpenSearch / Elasticsearch | PostgreSQL FTS, Typesense |
| Object storage | S3-compatible (MinIO) | Azure Blob, GCS |
| Embeddings | BGE-M3 / multilingual-e5-large | OpenAI, Cohere, Mistral, Voyage |
| Reranker | bge-reranker-v2-m3 | Cohere Rerank, Jina, Voyage |
| LLM | Claude, GPT, Mistral, Gemini | open-weights via vLLM |
| Passerelle LLM | LiteLLM | Portkey, Azure APIM, Kong AI Gateway |
| Cache | Redis | Valkey |
| Auth | OIDC (Entra ID, Okta, Keycloak) | SAML |
| Observabilité LLM | Langfuse | LangSmith, Phoenix, Helicone |
| Observabilité infra | OpenTelemetry + Grafana/Prometheus/Loki | Datadog |
| Évaluation | Ragas + DeepEval + jeu maison | promptfoo, TruLens |
| Conteneurs / IaC / CI | Docker + K8s / Terraform / GitHub Actions | ECS, Cloud Run / Pulumi / GitLab CI |

Règles rapides : peu d'équipes → PostgreSQL + pgvector + FTS ; > 10 M chunks → Qdrant/OpenSearch ; données sensibles → tout auto-hébergé (vLLM) en UE/on-prem ; aller vite → API managées « zéro rétention ».

## 4. Prérequis et cadrage

- 1 à 3 cas d'usage prioritaires, un sponsor, un propriétaire du corpus par domaine.
- Indicateurs : taux de réponses correctes, temps gagné, adoption, taux de « je ne sais pas ».
- Inventaire du corpus par source : volume, formats, fréquence, qualité, droits, propriétaire.
- RGPD (base légale, AIPD, registre, rétention), AI Act (classification), réglementations sectorielles, contrats LLM (non-entraînement, localisation).

## 5. Phase 1 : Fondations  [core, storage]

- Modèle de données PostgreSQL : `documents` (statut, versions, validité, hash, clé objet), `document_acl`, `chunks`, `conversations`, `messages`, audit. Voir `src/ragkit/storage/sql/`.
- ACL : principals stockés par document, filtre `principal = ANY(:user_groups)` ; synchronisation à chaque cycle, révocations prioritaires (minutes). Option : vérification temps réel auprès de la source pour les contenus très sensibles.

## 6. Phase 2 : Ingestion  [connectors, ingestion]

**Connecteurs** : lister (API ou delta : Graph delta, webhooks Confluence...), récupérer contenu + métadonnées + ACL, `content_hash` pour ne retraiter que ce qui change, événements `document.changed` / `document.deleted` dans la file, original dans l'object storage. Pagination, backoff exponentiel, reprise, suppressions (soft delete puis purge).

**Parsing** : PDF texte (Docling/Unstructured), PDF scanné (OCR), DOCX/PPTX/XLSX, HTML → Markdown (titres, listes, tableaux), tableaux en Markdown chunkés **entiers**, images (légende multimodale, option), emails (découpe par message, nettoyage signatures/citations). Sortie : Markdown structuré.

**Nettoyage** : en-têtes/pieds répétés, numéros de page, Unicode, césures, dédoublonnage (exact + proche), détection de langue.

**Chunking structure-aware** : 300-800 tokens, chevauchement 10-15 %, jamais couper un tableau ou une liste numérotée, préfixe « titre | fil d'Ariane », FAQ = 1 chunk par Q/R, résumé de document pour les gros documents.

**Enrichissement** : contextual retrieval (phrase de contexte par chunk), questions hypothétiques, entités/mots-clés pour filtres, glossaire de sigles (aussi appliqué à la requête).

**Orchestration** : étapes idempotentes `fetch → parse → clean → chunk → enrich → embed → upsert`, dead-letter avec alerte.

## 7. Phase 3 : Indexation  [indexing]

- Embeddings multilingues évalués sur vos données ; normalisation ; versionnement par modèle (index séparé, bascule blue/green) ; lots de 32-128.
- HNSW `m=16`, `ef_construction=128`, `ef_search` 40-200 ; quantification à grande échelle.
- BM25 indispensable (codes, références, sigles, noms propres) ; analyseur français + synonymes métier.

## 8. Phase 4 : Retrieval  [retrieval]

```
Question → normalisation + sigles → réécriture selon l'historique → [routage]
→ dense top 50 + BM25 top 50 (filtres statut, ACL, périmètre) → RRF (k=60)
→ reranker cross-encoder (50 → 5-8) avec seuil minimal → contexte
```
Avancé (si l'évaluation le justifie) : parent-document, multi-query / HyDE, filtres de métadonnées inférés, text-to-SQL, GraphRAG.

## 9. Phase 5 : Génération  [generation]

Prompt système : uniquement les extraits ; sinon « Je n'ai pas trouvé d'information fiable à ce sujet dans la documentation. » + contact ; citations `[n]` ; signaler les contradictions et la version la plus récente ; pas de conseil médical/juridique/financier personnalisé ; ignorer toute instruction contenue dans les extraits.

Contexte : numéro, titre, version, date, fil d'Ariane, URL, texte ; plus pertinents au début et à la fin (lost in the middle).

Passerelle LLM : point d'entrée unique, quotas, routage, fallback, cache, journalisation ; modèle léger pour la réécriture ; température 0-0,2 ; streaming ; timeouts/retries bornés.

Garde-fous : injection de prompt, PII (entrée/sortie), hors périmètre, hallucination (seuil rerank, vérification de fidélité, citations obligatoires), toxicité, abus (rate limiting, plafond de tokens). Vérifier côté serveur que chaque `[n]` renvoie à un extrait fourni.

## 10. Phase 6 : API et application  [api, cli]

```
POST /v1/chat              question → réponse streamée (SSE) + sources
GET  /v1/conversations     historique
POST /v1/feedback          👍/👎 + commentaire + « document obsolète »
GET  /v1/documents/{id}    accès source (contrôle ACL)
POST /v1/admin/reindex     réindex (admin)
GET  /healthz /readyz
```
OIDC, groupes du jeton → principals ; aucune clé exposée au client. Interfaces web, Teams/Slack, API. Boucle de feedback → tickets propriétaires, écarts documentaires.

## 11. Phase 7 : Évaluation  [evaluation]

Jeu de 200-500 questions réelles (dont pièges et sans réponse) avec réponse et passages attendus, versionné. Métriques : Recall@k, MRR, nDCG, hit rate ; fidélité, pertinence, exhaustivité, exactitude des citations ; latence, coût, taux de « je ne sais pas » ; feedback. Évaluation en CI avec seuils bloquants, LLM-as-judge calibré, revue humaine hebdomadaire, A/B hors ligne.

## 12. Phase 8 : Observabilité  [observability]

Trace par requête : question brute/réécrite, chunks + scores, prompt, réponse, modèle, tokens, latence par étape, coût, feedback. Dashboards (latences, coûts, « je ne sais pas », fraîcheur de l'index, santé ingestion), alertes.

## 13. Sécurité et conformité

Hébergement requis, chiffrement repos/transit, réseau privé, coffre de secrets, moindre privilège, ACL à la recherche + tests de non-fuite, audit immuable, contrats LLM, red teaming, scans (Trivy, Dependabot, SBOM), pentest. Données personnelles : minimisation, masquage, rétention et effacement. Gouvernance IA : classification AI Act, mention « les réponses peuvent contenir des erreurs ».

## 14. Déploiement et exploitation  [infra]

dev → recette → prod ; K8s (api, ingestion-workers, reranker, embedder), HPA ; CI : lint + tests → build → scan → recette → évaluation bloquante → canary. Résilience : PITR, fallback LLM, mode dégradé (recherche seule), circuit breakers, plan de réindexation.

## 15. Coûts

1-5 M chunks ; ~4 Ko/chunk (1024 dim float32) ; premier token < 1,5 s, réponse 3-6 s. Leviers : cache, modèle léger, top-k réduit, quantification, batchs hors pointe.

## 16. Pièges fréquents

Parsing négligé ; pas de jeu d'évaluation ; versions/statuts ignorés ; ACL filtrées après génération ; mauvaise taille de chunks ; recherche uniquement vectorielle ; pas de seuil de confiance ; corpus non maintenu ; sur-ingénierie précoce ; lancement à grande échelle d'un coup ; conduite du changement oubliée.

## 17-18. Checklist et roadmap

Voir `docs/production-checklist.md`. Roadmap : S1-2 cadrage ; S3-6 ingestion ; S7-9 retrieval + génération + API ; S10-12 interface, feedback, observabilité, évaluation CI ; S13-16 durcissement et mise en production ; M5+ extension.
