# REHAB26 + YOLO (pasta separada)

Compara, no mesmo protocolo (uma pessoa de fora por vez, calibração no **mesmo ângulo**, limiar 0,5), o esqueleto
MediaPipe com duas formas de usar o YOLO (Ultralytics). Não altera `keraal/` nem `rehab26/`.

## O que há aqui
| Arquivo | Função |
|---|---|
| `rehab26_yolo/coco.py` | 17 pontos COCO e características geométricas; mapeia MediaPipe -> COCO (controle) |
| `rehab26_yolo/videos.py` | acha os vídeos e lê só os quadros pedidos |
| `rehab26_yolo/table.py` | tabela de características por (repetição, câmera) |
| `scripts/rehab26_yolo_crops.py` | recorta o quadro de pico (escolhido pelo esqueleto) de cada repetição e câmera |
| `scripts/rehab26_yolo_embed.py` | embeddings dos recortes com um YOLO de classificação (sem ajuste fino) |
| `scripts/rehab26_yolo_pose.py` | YOLO-pose nos vídeos -> esqueleto COCO-17 por vídeo |
| `scripts/rehab26_yolo_tables.py` | monta as tabelas (`coco-mediapipe`, `peak-mediapipe`, `coco-yolo`, `yolo-embed`) |
| `scripts/rehab26_yolo_eval.py` | avaliação com calibração (AUC, detectados, boas intactas, F1, nome certo) |

## Passo a passo (depois de baixar `videos.zip` do Zenodo 23018128 e extrair em `REHAB26_DATA/videos`)
```
pip install ultralytics opencv-python scikit-learn
python scripts/rehab26_yolo_crops.py --root REHAB26_DATA --videos REHAB26_DATA/videos --aspect 0.5625 --out REHAB26_DATA/crops
python scripts/rehab26_yolo_embed.py --crops REHAB26_DATA/crops --model yolo11n-cls.pt --out runs/yolo/emb.npz
python scripts/rehab26_yolo_tables.py --kind yolo-embed --root REHAB26_DATA --emb runs/yolo/emb.npz --out runs/yolo/t_embed.npz
python scripts/rehab26_yolo_pose.py --root REHAB26_DATA --videos REHAB26_DATA/videos --out REHAB26_DATA/yolo_pose --stride 2
python scripts/rehab26_yolo_tables.py --kind coco-yolo --root REHAB26_DATA --yolo-dir REHAB26_DATA/yolo_pose --aspect 0.5625 --out runs/yolo/t_coco_yolo.npz
python scripts/rehab26_yolo_eval.py --table runs/yolo/t_embed.npz --K 1 3
```
Controles (já funcionam só com os esqueletos): `--kind coco-mediapipe` (mesmos 17 pontos, vindos do MediaPipe) e
`--kind peak-mediapipe` (59 características do quadro de pico). Para comparar no mesmo conjunto de amostras, use
`--only-keys-of outra_tabela.npz`.

## Limites
- O nome dos arquivos de vídeo do Zenodo não foi conferido: `videos.py` aceita qualquer caminho com `exN`, a pessoa e `camN`.
- Os embeddings são de um modelo pré-treinado, sem ajuste fino. O YOLO-pose precisa de GPU para ser prático.
- O YOLO-pose (COCO-17) não tem pés nem mãos, então perde calcanhar e ponta do pé.
- Os vídeos mostram rostos: não publique recortes nem vídeos (CC BY-NC 4.0).
