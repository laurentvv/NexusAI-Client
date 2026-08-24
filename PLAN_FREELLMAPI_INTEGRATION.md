# Plan d'Intégration des Fournisseurs FreeLLMAPI

Ce document décrit le plan d'action pour intégrer les fournisseurs gratuits listés dans le projet [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi) à `NexusAI-Client`.

## 1. Mise à jour des modèles et constantes (Configuration)
   - Modifier `src/nexusai_client/models.py` pour ajouter les nouveaux fournisseurs dans l'enum `ProviderType` (ex: `GITHUB`, `HUGGINGFACE`, `SILICONFLOW`, `XKIRO`, `REQUESTY`, `NAVYAI`, etc.).
   - Modifier `src/nexusai_client/config.py` dans `ProviderDefaults` pour définir les constantes `BASE_URL` (ex: `https://models.github.ai/inference`), les modèles gratuits par défaut, et les variables d'environnement des clés API (ex: `GITHUB_API_KEY`).
   - Enregistrer chaque nouveau fournisseur dans le `_PROVIDER_META_REGISTRY`.

## 2. Création des classes Provider compatibles OpenAI
   - Étant donné que ces API respectent le standard OpenAI, elles peuvent hériter de `OpenAICompatibleProvider`.
   - Créer une classe générique ou instancier `OpenAICompatibleProvider` pour chaque nouveau fournisseur avec leurs paramètres spécifiques :
     - `timeoutMs` étendu (ex: 120s pour les fournisseurs lents ou locaux comme Agnes AI).
     - Headers spécifiques : `User-Agent` requis par `NavyAI`.
     - Support `keyless=True` : Certains fournisseurs comme `OVH`, `LLM7` et `Kilo` autorisent des requêtes anonymes ou utilisent des clés par défaut.

## 3. Intégration dans le Gateway et Cascade (Fallback)
   - Dans `src/nexusai_client/gateway.py`, ajouter tous les nouveaux fournisseurs au dictionnaire `_PROVIDER_REGISTRY`.
   - Mettre à jour la méthode `FallbackGateway.auto_fallback_free()` pour inclure ces nouveaux fournisseurs dans la liste des `free_candidates`. Ainsi, le client basculera automatiquement sur Github, SiliconFlow ou xKiro si Gemini ou Groq échouent (et si leurs variables d'environnement sont présentes).

## 4. Documentation et Procédure d'Inscription (API Keys)
   - Mettre à jour le fichier `README.md` et `INTEGRATION_GUIDE.md` avec ces liens d'inscription pour faciliter la tâche des utilisateurs :
     - **GitHub Models** : Générer un Personal Access Token sur GitHub. L'API (models.github.ai/inference) est gratuite pour les développeurs.
     - **HuggingFace Router** : Créer un compte sur HuggingFace (router.huggingface.co). Un crédit gratuit de 0.10$/mois est offert sans carte de crédit.
     - **Agences "No Card" (Aucune carte bancaire requise)** :
       - *SiliconFlow* (siliconflow.com), *Requesty* (requesty.ai), *Routeway* (routeway.ai), *UnoRouter* (unorouter.com), *Aion Labs* (aionlabs.ai), *xKiro* (xkiro.com - offre 5M tokens/jour). Créer un compte avec une adresse email suffit.
     - **NavyAI** : Inscription via leur dashboard connecté à Discord. Le plan gratuit inclut 150K tokens/jour et 20 requêtes/minute.
     - **SEA-LION** : Connexion via Google (sea-lion.ai), sans carte ni restriction régionale, 10 requêtes/minute gratuites.
     - **NaraRouter** : Nécessite un compte Telegram pour vérifier la clé API sans carte.
     - **Fournisseurs Chinois (Baidu Qianfan, Volcengine, iFlytek)** : Attention, la plupart exigent une vérification d'identité chinoise (sauf *LongCat* qui permet une inscription par e-mail hors de Chine continentale).
