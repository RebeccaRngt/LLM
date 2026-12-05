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
    * Bibliothèques: transformers [5.26.0], torch [2.15.0], plotly [7.2.0], scikit-learn [1.9.1]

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