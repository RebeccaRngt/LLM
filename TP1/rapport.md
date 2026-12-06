# RAPPORT TP1 : Introduction to language modelling
&nbsp;

## Exercice 1

* Rebecca Ringuet
* Installation / Environnement :
```bash
python -m venv .venv && source .venv/bin/activate # ou Scripts\activate sous Windows
pip install -r TP1/requirements.txt
```
* Reproductibilité & Versions
    * seed fixe: 1 
    * OS: macOS 15.1.1
    * Python: 3.12.8
    * Bibliothèques: transformers [4.48.3], torch [2.15.0], plotly [7.2.0], scikit-learn [1.9.1]

&nbsp;

## Exercice 2 : Découverte du tokenizer GPT-2

2.a) Sortie du programme: ['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']

Certains tokens commencent par un symbole spécial "Ġ" qui représente un espace juste avant le mot

[capture d’écran de l’exécution](img/capture_2a.png)

&nbsp;

2.b)

| token | décodage | ID | remarque éventuelle |
| ----- | ----- | :---: | ----- |
| 'Art' | 'Art' | 8001 | début du mot rare/long Artificial |
| 'ificial' | 'ificial' | 9542 | fin du mot rare/long Artificial |
| 'Ġintelligence' | ' intelligence' | 4430 | mot en entier avec un espace devant (Ġ) |
| 'Ġis' | ' is' | 318 | mot court et courant en entier avec un espace devant (Ġ) |
| 'Ġmet' | ' met' | 1138 | début du mot rare/long metamorphosing avec un espace devant (Ġ) |
| 'amorph' | 'amorph' | 37670 | sous-mot (milieu) du mot rare/long |
| 'osing' | 'osing' | 2752 | fin du mot rare/long |
| 'Ġthe' | ' the' | 262 | mot court et courant en entier avec un espace devant (Ġ) |
| 'Ġworld' | ' world' | 995 | mot gardé en entier avec un espace devant (Ġ) |
| '!' | '!' | 995 | ponctuation seul avec son propre token d'ID 0 |

* Différence entre tokens et token IDS:
    * Tokens: Les tokens sont des unités textuelles (mots entiers, sous-mots, signes de ponctuation) qui viennent du découpage de la phrase par la tokenizer et ils sont lisible par l'homme
    * Token IDs: C'est les identifiants numériques entiers qui sont associés à chaque token dans le vocabulaire fixe du modèle

&nbsp;

2.c)

* 3 Observations sur le découpage de GPT-2
1. Les mots courts (is ou the) ou courants (intelligence ou world) ne constitue qu'un seul token alors que des mots longs ou rares (Artificial ou metamorphosing) sont découpés en sous-mots (Art + ificial ou met + amorph + osing)
2. GPT-2 utilise le caractère spécial "Ġ" pour représenter un espace devant un mot
3. Le point d'exclamation est séparé du mot "world", c'est un token à lui seul avec l'ID 0

Lien avec l'algorithme BPE : Celà montre bien le principe de découpage en sous-mots par BPE, un vocabulaire construit en fusionnant les paires de caractères, les + fréquents dans le corpus d'entrainement et les mots entiers très fréquents ou courts on leur propre entrée et pour ceux rares ou longs ils sont décomposées en fragments réutilisables (préfixes, suffixe etc.) pour que le modèle puisse représenter n'importe quel mot

&nbsp;

2.d)

La liste des tokens: ['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE', 'Ġtoken', 'ization', 'Ġto', 'Ġprocess', 'Ġunusual', 'Ġwords', 'Ġlike', 'Ġant', 'idis', 'establishment', 'arian', 'ism', '.']

le mot antidisestablishmentarianism a été découpé en 5 tokens ['Ġant', 'idis', 'establishment', 'arian', 'ism']. Ce mot est rare alors l'algorithme BPE l'a segmanté en fragments fréquents et réutilisables comme la racine complète establishment et les suffixes 'arian' et 'ism' pour permettre au modèle de traiter n'importe quel mot inconnu sans erreur tout en limitant la longueur de la séquence

&nbsp;

## Exercice 3 : Analyse des encodages positionnels dans GPT-2

3.a) La shape de la matrice d'encodage postionnel est [1024, 768]. 1024 est le nombre de vecteurs de positions du modèle, c'est la taille maximal du contexte de GPT-2 ce qui signifie qu'il ne peut pas traiter plus de 1024 tokens à la fois. 768 c'est la dimension cachée du modèle, chaque position comme chaque token est représentée par un vecteur de 768 nombres réels

&nbsp;

3.b)

[Nuage de points pour les 50 premières positions](img/nuagedepoints_3b.png)

On observe une structure géométrique très ordonée. A partir de la posotion 1 les points s'alignent le long d'une trajectoire en courbe continue et plutôt lisse. Les positions qui se suivent sont très proches les unes des autres et se suivent dans l'ordre mais se resserent de plus en plus qe l'index augmente ( des positions 30 à 49). Inversement, la position 0 (vers PCA 1 = -5,7 et PCA 2 = 6,5) est complètement isolée du reste de la courbe surement par le rôle spécifique du tout preemier token qui marque le début absolu d'une séquence tandis que les positions suivantes encodent une proximité relative. Même ci GPT-2 apprend ses vecteurs de positions pendant l'entrainement, l'optimisation fait emerger une représentation continue de l'ordre des mots

Dans le modèle GPT-2, chaque position est représentée par un vecteur dans un espace à 768 dimensions et un homme ne peut pas visualiser ça. L'analyse en composantes principales (PCA) permet de projecter ces vecteurs dans un plan en 2D (PCA 1 et PCA 2) tout en conservant les axes qui captent le maximum de d'information des données d'origine et donc réduire le nombre de dimensions rend maintenant visible la continuité et l'organisation spatiale apprises par le modèle

&nbsp;

3.b)

[Nuage de points pour les positions de 0 à 200](img/nuagedepoints_3b.png)

Avec 200 positions, les axes changent d'amplitude, la trajectoire forme presque un tour complet car la PCA recalrcule les axes sur m'ensembel des vecteurs. La trajectoire cyclique devient plus lisible grâce au dégradé de couleurs eet les positions 0 eet 1 sont moins sisolées mais les étiquettes se chevauchent plus

Cette trajectoire suggère que GPT-2 apprend une représentation positionnelle continue, lisse et quasi périodique , procje des foctions sinus et cosinus des encodages positionnels classique. Les positions voisines ont des vecteurs similaires et ça facilitent la prise en compte de leur proximité par l'attentionet les positions éloignées peuvent présenter des représentations géométriquement opposées ce qui permet de distinguer différents contextes temporels. Cette organisation favorise donc la modélisation de l'ordre séquentiel

&nbsp;

## Exercice 4 : Probabilités et génération de texte avec GPT-2

4.a)

Sortie de l'exécution de TP1/ex3_probs.py:
1 'ificial' 1.920e-05
2 ' intelligence' 1.504e-01
3 ' is' 1.955e-01
4 ' fascinating' 6.504e-04
5 '.' 1.773e-01

On lit la proba du token t dans les logits à la position t-1 car GPT-2 est un modèle causal, la sortie à la position t-1 contient la prédiction du mot suivant, c'est-à-dire la probabilité conditionnelle P(token_t |  token_0, ... , token_t-1)

&nbsp;

4.b)
* Les valeurs numériques:
    * la log-proba totale (total_logp): -23.454951286315918
    * la perplexité (perplexity): 108.96102584819057

La perplexité mesure le niveau d'incetitude du modèle quand il prédit chaque mot. Une valeur de 109 veut dire que le modèle est aussi incertain que s'il devait choisir parmi 109 mot ayant la même probabilité sur le nombre de mots de son vocabulaire donc la perplexité est faible et plus le texte est prévisible et naturel aux yeux du modèle

&nbsp;

4.c)
* La phrase désordonnée présente une perplexité plus grande que celle de la phrase correcte. GPT-2 prédit beaucoup plus difficilement la seconde phrase :
    * la perplexité de la phrase "Artificial intelligence is fascinating.": 108.96102584819057
    * la perplexité de la phrase "Artificial fascinating intelligence is.": 4595.802712613689

Pendant le pré-entrainement, GPT-2 apprend les structures syntaxiques et les associations fréquentes de l'anglais. La première phrase respecte ces régularités (Sujet + verbe + attribut) et donc est plus prévisible. La seconde perturbel'ordre des mots, entrainant des probabilités plus faibles et une perplexité plus élevée

&nbsp;

4.d) la perplexité de la phrase "L'intelligence artificielle est fascinante.": 383.03914413184333. La phrase française a une perplexité plus grande que celle de la phrase anglaise cirrecte mais largement inférieurà celle de la phrase désordonnée. Cet écart s'explique par la fait que GPT-2 a principaleme,t été entrainé sur des textes anglais donc les mots français et leurs associations sont potentiellement moins fréquents dans ses données d'entrainement. La tokenisation et la répartition des langues influencent également les probabilités attribuées aux mots ainsi, le modèle prédit plus facilement la phrase anglaise que son équivalent français, sans que celà signifie que la ohrase française est moins grammaticale

&nbsp;

4.e)
Les 10 propositions (token + proba):
' a' 1.205e-01
' the' 5.254e-02
' not' 4.324e-02
' an' 3.092e-02
' now' 2.062e-02
' one' 1.890e-02
' also' 1.880e-02
' already' 1.716e-02
' becoming' 1.606e-02
' just' 1.422e-02

Les prédictions sont globalement plausibles, après "Artificial intelligence is", GPT-2 propose des mots ouvant compléter grammaticalement la phrase comme ' a', ' the' ou ' an'. On observe également que toutes les propositions de tokens précédés d'un espace, ce qui montre que les espaces sont intégrés directement dans la tokenisation. Aucun token de ponctuation n'apparaît dans les dix premières prédictions

&nbsp;

## Exercice 5 : Exploration des méthodes de génération avec GPT-2

5.a) Le fixe est fixé à SEED = 1. Centrairement à la tokenisation et au calcul de perlexité, la génération par échantillonnage comporte une part aléatoire dans le choix des tokens. Fixer le seed permet donc de reproduire les mêmes séquences à chaque exécution et de comparer objectivement l'effet des hyperparamètres

&nbsp;

5.b) texte généré : 

The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not

Les 3 exécutions produisent le même texte, celà confirme. la reproductibilité de la génération. En Effet, le seed fixe la graine aléatoire, garantissant les mêmes tirages pseudo-aléatoires dans les mêmes conditions

[Capture d'écran d'une exécution](img/capture_5b.png)

&nbsp;

5.c)
* SEED 1
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.

    The

* SEED 5
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
The future of artificial intelligence is uncertain. Although it has the potential to revolutionize the way we think, it may not be for good.

    Advertisement

    So what happens when artificial intelligence goes too far, and we get a good deal of

Contrairement au greedy qui selectionne systématiquemet le token le plus probable, le sampling poduit des textes plus variés selon la seed. Les générations présentent une certaines cohérence, mais aussi des répétitions et parfois des enchaînements moins naturels
* La température contrôle la diversité : une température élevée augmente l'aléatoire tandis qu'une température faible favorise les tokens les plus probables
* top_k limit les aux K tokens les plus probables
* top_p conserve les tokens dont le probabilité cumulée atteint un seuil donné. 
Ces paramètres permettent donc de contrôler le compromis entre diversité, cohérence et prévisilbilité

&nbsp;

5.d)

* SEED 3 sans pénalité :
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
The future of artificial intelligence is bright and bright. The future of the Internet of Things, and the future of the future of the Internet of Things industry.

    The future of the Internet of Things, and the future of the Internet of Things industry

* SEED 3 avec pénalité :
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
The future of artificial intelligence is bright and exciting. We need a way to capture that information, but it has been very challenging for us," said James Pritchard from the University's Centre on Artificial Intelligence (CAI), who was not involved in

La pénalité de répétition réduit nettement les répétitions: sans pénalité, GPT-2 répète plusieurs fois "bright" et "the future of the Internet of Things". Avec pénalité, le texte est plus varié et plus fluide. Cependant, cette pénalité peut aussi pousser le modèle à choisir des mots moins prévisibles, entraînant parfois des fomulations moins naturelles ou des chargements de sujet

&nbsp;

5.e) 

* SEED 4 - TEMPERATURE 0.1:
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
The future of artificial intelligence is uncertain, but it's clear that the technology will be used to help us better understand our lives.

* SEED 4 - TEMPERATURE 2.0:
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
The future of artificial intelligence is very, really important." His remarks follow what Dr Smith and other scientists said just yesterday about DARPA's ability to help commercialize technology — including helping firms learn new tricks over decades at a fraction compared with the human lifetime

Une température faible (0.1) favorise les mots les plus probables, ce qui produit un texte plus prévisible et cohérent, mais moins varié. Au contraire, une température élevée (2.0) permet davantage de choix inattendus et rend le texte plus diversifié, mais peut nuire à sa cohérence. On observe cet effet dans le secon exemple , dont certaines formulations sont moins naturelles

&nbsp;

5.f)
* Sortie beam search:
Setting `pad_token_id` to `eos_token_id`:50256 for open-end generation.
    The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

    The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

    The future of artificial intelligence is in the hands of

Avec le beam search (num_beams=5), le modèle explore plusieurs continuations et privilégie celle qui obtient la meilleure probabilité globale. Le résultat est généralement plus fluide et cohérent, mais aussi plus générique et prévisible. On remarque ici que la phrase générée est assez classique et répète, cette méthode donne donc moins de diversité que l'échantillonnage qui permet des formulations plus variées et inattendues

&nbsp;

5.g)
Paramètres identiques pour les 3 essais:
* max_length = 50
* early_stopping = True

| nombre de beams | temps de génération |
| ----- | ----- |
| 5 | 1.298 s |
| 10 | 1.766 s |
| 20 | 2.304 s |

On constate que le temps de génération augmente avec le nombre de beams passant de 1,298 s pour 5 à 2,304 pour 20 beams. Cela s'explique par le fait que le modèle explore plusieurs continuations possibles à chaque étape, au lieu de suivre un seul chemin pour comparer les différentes possibilités. Cette exploration en plus ralentit donc la génération, sans garantir une amélioration visible du résultat: ici le texte obtenu rste quasiement identique pour les 3 valeurs