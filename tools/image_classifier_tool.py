# tools/image_classifier_tool.py
#
# Classification ECG DIRECTEMENT sur l'image (sans digitisation).
#
# Modèle : InceptionV3 (torchvision) finetuné en multi-label sur des images
# ECG, issu du repo PhysioNet Challenge 2024 (équipe dsail) :
# https://github.com/vickruto/physionet-challenge-2024-dsail-full-dataset
#
# Contrairement au pipeline précédent (extractor_tool -> digitization_tool
# ECG-Digitiser/nnU-Net -> classifier_tool sur signal reconstruit), ce
# module classifie l'image ECG telle quelle, en pixels. Ça supprime
# entièrement la dépendance à nnU-Net / au fork ECG-Digitiser pour le mode
# "image uploadée".
#
# Classes (multi-label, sortie sigmoid, PAS softmax) :
#   ['NORM', 'Acute MI', 'Old MI', 'STTC', 'CD', 'HYP',
#    'PAC', 'PVC', 'AFIB/AFL', 'TACHY', 'BRADY']

from pathlib import Path

import joblib
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Doivent rester identiques aux valeurs utilisées lors de l'entraînement
# (team_code.py du repo original) : changer ces valeurs sans réentraîner le
# modèle dégraderait silencieusement la qualité des prédictions.
RESIZE_TEST_IMAGES = (425, 550)
CLASSIFICATION_THRESHOLD = 0.3
CLASSIFICATION_DISTANCE_TO_MAX_THRESHOLD = 0.1


class InceptionV3(nn.Module):
    """Reproduction fidèle de la classe du repo original (inception.py).
    weights_path=None ici car on charge directement le state_dict complet
    du modèle finetuné (pas les poids ImageNet de base)."""

    def __init__(self, list_of_classes, weights_path=None):
        super().__init__()
        self.list_of_classes = list_of_classes
        self.num_classes = len(list_of_classes)
        self.base_model = models.inception_v3(weights=None)
        if weights_path:
            self.base_model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        self.base_model.fc = nn.Linear(self.base_model.fc.in_features, self.num_classes)

    def forward(self, x):
        x = self.base_model(x)
        if isinstance(x, models.inception.InceptionOutputs):
            x = x.logits
        return torch.sigmoid(x)


def load_model(model_path: Path, classes_path: Path):
    """Charge le modèle finetuné + la liste des classes.
    A appeler UNE SEULE FOIS (ex. dans __init__ de SignalAgent), pas à
    chaque image, pour éviter de recharger ~100 Mo de poids à chaque appel."""

    classes = joblib.load(str(classes_path))

    model = InceptionV3(classes, weights_path=None).to(DEVICE)
    state_dict = torch.load(str(model_path), map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    return model, classes


def _preprocess_image(image_path: Path) -> torch.Tensor:
    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")

    img = transforms.Resize(RESIZE_TEST_IMAGES)(img)
    img = transforms.ToTensor()(img)
    img = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])(img)
    img = img.unsqueeze(0)  # batch dimension

    return img.float().to(DEVICE)


def classify_ecg_image(image_path, model, classes) -> dict:
    """Classifie une image ECG directement (photo, scan, capture d'écran...).

    Retourne :
        {
            "predicted_classes": [...],       # classes retenues après seuillage
            "probabilities": {class: proba},  # proba de CHAQUE classe
            "threshold_used": 0.3,
            "fallback_used": bool,            # True si aucune classe > seuil
        }
    """

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    img_tensor = _preprocess_image(image_path)

    with torch.no_grad():
        probabilities = torch.squeeze(model(img_tensor), 0).tolist()

    proba_by_class = {cls: round(float(p), 4) for cls, p in zip(classes, probabilities)}

    predictions = [cls for cls, p in proba_by_class.items() if p >= CLASSIFICATION_THRESHOLD]

    fallback_used = False
    if not predictions:
        # Fallback du repo original : si rien ne dépasse le seuil, on prend
        # les classes proches de la probabilité maximale plutôt que de ne
        # rien retourner du tout.
        fallback_used = True
        highest = max(proba_by_class.values())
        predictions = [
            cls for cls, p in proba_by_class.items()
            if abs(highest - p) <= CLASSIFICATION_DISTANCE_TO_MAX_THRESHOLD
        ]

    return {
        "predicted_classes": predictions,
        "probabilities": proba_by_class,
        "threshold_used": CLASSIFICATION_THRESHOLD,
        "fallback_used": fallback_used,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python image_classifier_tool.py <chemin_image_ecg>")
        sys.exit(1)

    # Adapte ces chemins à ton config.py (voir IMAGE_CLASSIFIER_MODEL_PATH /
    # IMAGE_CLASSIFIER_CLASSES_PATH)
    from config import IMAGE_CLASSIFIER_MODEL_PATH, IMAGE_CLASSIFIER_CLASSES_PATH

    model, classes = load_model(IMAGE_CLASSIFIER_MODEL_PATH, IMAGE_CLASSIFIER_CLASSES_PATH)
    result = classify_ecg_image(sys.argv[1], model, classes)

    print("Classes prédites :", result["predicted_classes"])
    print("Probabilités     :", result["probabilities"])
    print("Fallback utilisé :", result["fallback_used"])
