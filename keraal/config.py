"""Constantes compartilhadas por todo o projeto."""

# Códigos dos 3 exercícios do KERAAL (dor lombar). Os nomes foram inferidos dos
# nomes usados no código de exemplo do próprio KERAAL (cacheTete, etirementLateraux, ...).
EXERCISES = ["CTK", "ELK", "RTK"]
EXERCISE_LABELS_PT = {
    "CTK": "Esconder o rosto (cache-tete)",
    "ELK": "Alongamento lateral (etirement lateral)",
    "RTK": "Rotacao do tronco (rotation du tronc)",
}

# Partes do corpo onde o KERAAL anota erros. "BothArms" vira LeftArm + RightArm.
BODY_PARTS = ["LeftArm", "RightArm", "Spine"]
BODY_PARTS_PT = {
    "LeftArm": "braco esquerdo",
    "RightArm": "braco direito",
    "Spine": "coluna/tronco",
}

# Os keypoints do dataset são normalizados (0-1) pela largura e altura da imagem.
# Para medir ângulos corretamente é preciso multiplicar x por largura/altura.
ASPECT_BY_GROUP = {
    "1A": 480 / 360,
    "1B": 480 / 360,
    "2A": 480 / 360,
    "2B": 480 / 360,
    "3": 960 / 544,
}
DEFAULT_ASPECT = 4 / 3

FPS = 30
WINDOW = 64          # frames por janela (~2,1 s)
TRAIN_STRIDE = 8
EVAL_STRIDE = 8
