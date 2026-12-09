"""rehab26: pipeline separado para o dataset REHAB26-ViewAngles (esqueletos MediaPipe, 3 câmeras).

Convive com o pacote `keraal` (que não é alterado) e reaproveita dele: leitura/interpolação de
keypoints, recorte+reamostragem de janelas, redes CNN 1D/LSTM, limiar por validação e métricas.
"""

__version__ = "0.1.0"
