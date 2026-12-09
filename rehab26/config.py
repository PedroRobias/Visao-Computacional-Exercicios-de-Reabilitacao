"""Constantes do REHAB26-ViewAngles.

Formato (conforme Segmentation.txt do Zenodo, registro 23018128):
  - Segmentation.csv, separado por ';', uma linha por repetição, quadros 0-based a 30 FPS.
  - esqueletos: mediapipe/<exercicio>/<video_id>_cam<1|2|3>_<2d|3d>.npy
  - correctness_score: 1 = correta, 5 = incorreta
  - error_description: código do erro pretendido; additional_errors: outros códigos, separados por vírgula
  - person_orientation: 0,10,...,90 e 45. Ângulo de visão: cam1 = -o, cam2 = 45-o, cam3 = 90-o
"""

# exercise_id do CSV -> sigla curta
EXERCISE_IDS = {1: "ABD", 6: "SQT", 7: "EXT"}
EXERCISE_NAMES_PT = {
    "ABD": "Abdução do braço",
    "SQT": "Agachamento",
    "EXT": "Extensão do ombro",
}
EXERCISES = ["ABD", "SQT", "EXT"]          # ordem do one-hot na entrada do modelo
CAMERAS = (1, 2, 3)
CAM_OFFSET = {1: 0, 2: 45, 3: 90}          # ângulo de visão = CAM_OFFSET[cam] - person_orientation

CORRECT_SCORE = 1
INCORRECT_SCORE = 5

FPS = 30
SEQ_LEN = 64            # nº de quadros em que cada repetição é reamostrada (modo seq)
MIN_REP_FRAMES = 8

# Pontos do MediaPipe (33) usados: nariz, orelhas, ombros, cotovelos, punhos, quadris, joelhos,
# tornozelos, calcanhares e pontas dos pés (calcanhar/ponta são necessários para "calcanhar levantado"
# e "joelho além dos pés").
MP_SELECT = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
N_JOINTS = len(MP_SELECT)

# Limites de |ângulo de visão| (graus) usados no relatório por vista.
VIEW_BINS = [(0, 15), (15, 30), (30, 60), (60, 181)]
