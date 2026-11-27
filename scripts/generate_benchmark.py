# scripts/generate_benchmark.py
"""
Génère benchmark_ecg.csv : 30 questions cliniques ECG avec réponse de référence
(ground truth) et la source documentaire attendue (pour calculer Precision@K et MRR
sur la récupération RAG).

Colonnes :
- id                     : identifiant unique
- question               : question posée à l'agent
- reponse_attendue       : réponse de référence (ground truth), utilisée pour
                           BLEU/ROUGE/BERTScore/METEOR
- source_pertinente      : mot-clé attendu dans le nom de fichier PDF source
                           (utilisé pour juger la pertinence d'un chunk récupéré)
- groupe_experience      : 1 à 6, pour lancer les tests par lots de 5 questions
                           avant l'évaluation finale sur les 30
"""

import csv

# Mapping des mots-clés attendus dans le nom de fichier PDF.
# Mis à jour d'après les noms réels indexés (cf. list_indexed_sources.py) :
#   - "ESC 2023 — Syndromes coronariens aigus.pdf"
#   - "ESC 2020 — Fibrillation atriale.pdf"
#   - "ESC 2022 — Arythmies ventriculaires et mort subite.pdf"
#   - "ECG_Basics" n'est PAS un fichier unique : la base ECG est répartie sur
#     6 PDFs thématiques distincts. On liste donc plusieurs mots-clés
#     alternatifs séparés par "|" (voir is_relevant() dans
#     evaluation/retrieval_metrics.py, qui matche si UN des mots-clés
#     apparaît dans le nom du fichier récupéré).
ESC_ACS = "ESC 2023"
ESC_AF = "ESC 2020"
ESC_VA_SCD = "ESC 2022"
ECG_BASICS = (
    "Ondes P-QRS-T|Troubles de conduction|Segment ST|"
    "Hypertrophies|Ischémie|technologie"
)

ROWS = [
    ("Quelle est la durée normale d'un complexe QRS chez l'adulte ?",
     "Chez l'adulte, la durée normale du QRS est inférieure à 120 ms (0,12 s). "
     "Entre 110 et 120 ms, on parle de trouble de conduction intraventriculaire "
     "non spécifique ; au-delà de 120 ms, on évoque un bloc de branche complet.",
     ECG_BASICS),

    ("Quels sont les critères stricts de l'ESC pour diagnostiquer un bloc de branche gauche (BBG) complet ?",
     "QRS ≥ 120 ms, aspect QS ou rS en V1, onde R exclusivement positive et crochetée "
     "ou empâtée en D1, aVL, V5-V6, absence d'onde Q septale en D1/V5/V6, et ondes "
     "T discordantes (opposées à la direction du QRS) dans les dérivations à grande "
     "amplitude.",
     ECG_BASICS),

    ("Quelle est la définition exacte du sus-décalage du segment ST dans les dérivations V2-V3 pour un homme de 45 ans (critères STEMI) ?",
     "Pour un homme de 40 ans ou plus, un sus-décalage du point J ≥ 2 mm (0,2 mV) "
     "en V2-V3 est requis pour retenir le diagnostic de STEMI (≥ 2,5 mm chez "
     "l'homme de moins de 40 ans, ≥ 1,5 mm chez la femme quel que soit l'âge). "
     "Dans les autres dérivations, le seuil est ≥ 1 mm dans au moins deux "
     "dérivations contiguës.",
     ESC_ACS),

    ("Comment différencier une tachycardie ventriculaire (TV) d'une tachycardie supraventriculaire (TSV) avec aberration de conduction ?",
     "En faveur de la TV : dissociation AV, complexes de fusion ou de capture, "
     "QRS très large (> 160 ms), concordance précordiale positive ou négative, "
     "axe extrême (nord-ouest), et critères de Brugada/Vereckei positifs. Une "
     "TSV aberrante conserve typiquement une morphologie de bloc de branche "
     "typique et répond à des manœuvres vagales ou à l'adénosine.",
     ECG_BASICS),

    ("Quels sont les signes ECG typiques d'une hypokaliémie sévère ?",
     "Aplatissement puis inversion de l'onde T, apparition d'une onde U proéminente, "
     "sous-décalage du segment ST, allongement apparent du QT (en réalité QU), "
     "et dans les formes sévères, élargissement du QRS et troubles du rythme "
     "ventriculaire.",
     ECG_BASICS),

    ("Quels sont les critères de Sokolow-Lyon pour l'hypertrophie ventriculaire gauche (HVG) ?",
     "L'indice de Sokolow-Lyon est positif si S en V1 + R en V5 ou V6 (la plus "
     "grande des deux) est supérieur à 35 mm (3,5 mV), ou si R en aVL dépasse "
     "11 mm.",
     ECG_BASICS),

    ("Comment se manifeste le syndrome de Brugada de type 1 sur un ECG ?",
     "Sus-décalage du point J ≥ 2 mm en V1-V2 (dérivations précordiales droites, "
     "en position standard ou haute), suivi d'un segment ST convexe vers le haut "
     "(aspect 'en dôme') se terminant par une onde T négative, de façon spontanée "
     "ou après test de provocation pharmacologique.",
     ESC_VA_SCD),

    ("Quel est le seuil de prolongation de l'intervalle QTc justifiant l'arrêt d'un traitement médicamenteux selon l'ESC ?",
     "Un QTc supérieur à 500 ms, ou une augmentation du QTc de plus de 60 ms par "
     "rapport à la valeur de base, justifie l'arrêt ou la réévaluation du "
     "traitement en cause en raison du risque de torsades de pointes.",
     ESC_VA_SCD),

    ("Que représente l'onde T négative dans les dérivations précordiales droites chez un adulte ?",
     "Elle peut être physiologique en V1-V3 chez l'enfant et parfois persister "
     "chez le jeune adulte ('T juvénile'), mais chez l'adulte elle doit faire "
     "évoquer une surcharge ventriculaire droite, une embolie pulmonaire, une "
     "cardiomyopathie arythmogène du ventricule droit ou une ischémie.",
     ECG_BASICS),

    ("Quels sont les critères ECG d'une péricardite aiguë (stade 1) ?",
     "Sus-décalage diffus du segment ST à concavité vers le haut dans la plupart "
     "des dérivations (sauf aVR et V1 où il peut y avoir un sous-décalage), "
     "sous-décalage du segment PR, sans image en miroir, et sans évolution vers "
     "des ondes Q.",
     ECG_BASICS),

    ("Comment diagnostiquer un flutter auriculaire typique à l'ECG ?",
     "Ondes F en 'dents de scie', régulières, à une fréquence auriculaire "
     "d'environ 300/min, mieux visibles en D2, D3, aVF (négatives) et V1 "
     "(positives), avec le plus souvent une conduction auriculo-ventriculaire "
     "2:1 donnant une fréquence ventriculaire proche de 150/min.",
     ESC_AF),

    ("Quelle est la différence entre un bloc auriculo-ventriculaire (BAV) de type Mobitz 1 et Mobitz 2 ?",
     "Le Mobitz 1 (Luciani-Wenckebach) se caractérise par un allongement "
     "progressif du PR jusqu'à une onde P bloquée, avec un espace RR qui se "
     "raccourcit avant la pause. Le Mobitz 2 présente un PR constant avec une "
     "onde P bloquée de façon soudaine et imprévisible, et comporte un risque "
     "plus élevé d'évolution vers un BAV complet.",
     ECG_BASICS),

    ("Quels signes ECG suggèrent une embolie pulmonaire massive (syndrome S1Q3T3) ?",
     "Onde S en D1, onde Q et onde T négative en D3, associées souvent à une "
     "tachycardie sinusale, un bloc de branche droit incomplet, une déviation "
     "axiale droite et des ondes T négatives de V1 à V4 traduisant la surcharge "
     "ventriculaire droite aiguë.",
     ECG_BASICS),

    ("Quelles sont les caractéristiques d'une extrasystole ventriculaire (ESV) bénigne ?",
     "QRS large et prématuré non précédé d'une onde P, morphologie monomorphe, "
     "repos compensateur complet, absence de cardiopathie structurelle sous-jacente, "
     "et disparition ou diminution à l'effort chez un patient asymptomatique ou "
     "peu symptomatique.",
     ECG_BASICS),

    ("Comment calculer la fréquence cardiaque à partir d'un ECG standard (papier défilant à 25 mm/s) ?",
     "On divise 300 par le nombre de grands carreaux (5 mm) séparant deux "
     "complexes QRS consécutifs, ou 1500 par le nombre de petits carreaux "
     "(1 mm). Pour un rythme irrégulier, on compte le nombre de QRS sur un "
     "tracé de 6 secondes (30 grands carreaux) et on multiplie par 10.",
     ECG_BASICS),

    ("Quels sont les critères diagnostiques de la fibrillation atriale sur un tracé ECG selon l'ESC 2020 ?",
     "Le diagnostic requiert un enregistrement ECG (12 dérivations ou une "
     "dérivation unique d'au moins 30 secondes) montrant une activité "
     "auriculaire complètement irrégulière et l'absence d'ondes P distinctes "
     "et répétitives.",
     ESC_AF),

    ("Quelle est la classification de la fibrillation atriale (paroxystique, persistante, permanente) selon l'ESC ?",
     "Paroxystique : réduction spontanée en moins de 7 jours. Persistante : "
     "durée supérieure à 7 jours ou nécessitant une cardioversion. Persistante "
     "de longue durée : plus d'un an avec stratégie de contrôle du rythme "
     "envisagée. Permanente : FA acceptée, sans tentative supplémentaire de "
     "restauration du rythme sinusal.",
     ESC_AF),

    ("Quel est le score CHA2DS2-VASc et à quoi sert-il dans la FA ?",
     "C'est un score clinique estimant le risque thromboembolique chez les "
     "patients en fibrillation atriale (insuffisance cardiaque, hypertension, "
     "âge, diabète, antécédent d'AVC, maladie vasculaire, sexe). Il guide la "
     "décision d'anticoagulation : un score ≥ 2 chez l'homme ou ≥ 3 chez la "
     "femme justifie une anticoagulation orale.",
     ESC_AF),

    ("Quels sont les critères ECG du bloc de branche droit (BBD) complet ?",
     "QRS ≥ 120 ms, aspect rSR' ('oreilles de lapin') en V1-V2, onde S large et "
     "empâtée en D1, aVL et V5-V6, et ondes T négatives asymétriques en V1-V3 "
     "(discordantes).",
     ECG_BASICS),

    ("Quelle est la définition du STEMI en dérivations inférieures (II, III, aVF) ?",
     "Sus-décalage du point J ≥ 1 mm dans au moins deux dérivations inférieures "
     "contiguës (D2, D3, aVF), généralement associé à un miroir en sous-décalage "
     "en D1-aVL, évocateur d'une occlusion de la coronaire droite ou de "
     "l'artère circonflexe.",
     ESC_ACS),

    ("Quels sont les signes ECG évocateurs d'une hyperkaliémie sévère ?",
     "Ondes T amples, pointues et symétriques ('en tente'), élargissement "
     "progressif du QRS, disparition de l'onde P, puis aspect sinusoïdal "
     "pouvant évoluer vers une fibrillation ventriculaire ou une asystolie en "
     "l'absence de traitement.",
     ECG_BASICS),

    ("Comment reconnaître un rythme idioventriculaire accéléré (RIVA) ?",
     "Rythme régulier à QRS large, fréquence entre 40 et 120/min (plus rapide "
     "que le rythme d'échappement ventriculaire mais plus lent qu'une TV "
     "classique), souvent observé lors de la reperfusion après une "
     "thrombolyse ou une angioplastie primaire, généralement bien toléré et "
     "transitoire.",
     ECG_BASICS),

    ("Quelles sont les indications de resynchronisation cardiaque (CRT) selon les recommandations ESC ?",
     "La CRT est recommandée chez les patients en insuffisance cardiaque "
     "symptomatique, en rythme sinusal, avec une FEVG ≤ 35 % sous traitement "
     "médical optimal et un bloc de branche gauche avec QRS ≥ 150 ms (Classe I), "
     "avec un bénéfice moindre mais possible pour un QRS entre 130 et 149 ms.",
     ESC_VA_SCD),

    ("Quelle est la prise en charge initiale recommandée pour un NSTEMI à haut risque selon l'ESC 2023 ?",
     "Une stratégie invasive précoce (coronarographie dans les 24 heures) est "
     "recommandée chez les patients à haut risque (troponine élevée, "
     "modifications dynamiques du ST-T, score GRACE élevé), associée à un "
     "traitement antithrombotique (aspirine + inhibiteur P2Y12) et "
     "anticoagulant.",
     ESC_ACS),

    ("Quels sont les critères diagnostiques du syndrome du QT long congénital ?",
     "Un QTc ≥ 480 ms sur des ECG répétés en l'absence de cause secondaire, ou "
     "un score de Schwartz ≥ 3,5 points, ou la présence d'une mutation "
     "pathogène confirmée sur un gène du QT long, permettent de poser le "
     "diagnostic.",
     ESC_VA_SCD),

    ("Comment différencier un BAV du 3e degré (complet) d'une dissociation isorythmique ?",
     "Dans le BAV complet, les ondes P et les QRS sont totalement dissociés, "
     "avec une fréquence auriculaire supérieure à la fréquence ventriculaire "
     "d'échappement et aucune relation constante entre eux. Dans la "
     "dissociation isorythmique, les fréquences atriale et ventriculaire sont "
     "quasiment identiques, sans qu'il y ait de véritable bloc de conduction.",
     ECG_BASICS),

    ("Quelles sont les indications de la thrombolyse dans le STEMI selon l'ESC 2023 ?",
     "La thrombolyse est indiquée lorsque l'angioplastie primaire ne peut être "
     "réalisée dans les 120 minutes suivant le diagnostic de STEMI, "
     "idéalement dans les 12 heures suivant le début des symptômes, en "
     "l'absence de contre-indication, suivie d'un transfert vers un centre "
     "avec plateau technique interventionnel.",
     ESC_ACS),

    ("Quels sont les critères ECG de l'infarctus du myocarde postérieur (dérivations postérieures) ?",
     "Sous-décalage du segment ST ≥ 0,5 mm en V1-V3 avec onde R ample et onde "
     "T positive (miroir d'un sus-décalage postérieur), confirmé par un "
     "sus-décalage ≥ 0,5 mm en dérivations postérieures V7-V9.",
     ESC_ACS),

    ("Qu'est-ce que le score de Wells et comment s'utilise-t-il dans le contexte d'une suspicion d'embolie pulmonaire ?",
     "Le score de Wells est un score clinique de probabilité pré-test "
     "d'embolie pulmonaire, basé sur des critères comme les signes de "
     "thrombose veineuse, la fréquence cardiaque, l'immobilisation récente ou "
     "un antécédent thromboembolique ; il oriente la stratégie diagnostique "
     "(dosage des D-dimères ou imagerie d'emblée).",
     ECG_BASICS),

    ("Quelles sont les recommandations de l'ESC concernant l'anticoagulation dans la fibrillation atriale à haut risque embolique ?",
     "Une anticoagulation orale au long cours est recommandée en priorité par "
     "un anticoagulant oral direct (AOD) plutôt qu'un antivitamine K, sauf "
     "contre-indication (valve mécanique, sténose mitrale modérée à sévère), "
     "chez tout patient avec un score CHA2DS2-VASc ≥ 2 (homme) ou ≥ 3 (femme).",
     ESC_AF),
]


def main():
    out_path = "benchmark_ecg.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=",", quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "question", "reponse_attendue", "source_pertinente", "groupe_experience"])
        for i, (question, reponse, source) in enumerate(ROWS, start=1):
            groupe = ((i - 1) // 5) + 1
            writer.writerow([i, question, reponse, source, groupe])

    print(f"✅ {len(ROWS)} questions écrites dans {out_path}")


if __name__ == "__main__":
    main()