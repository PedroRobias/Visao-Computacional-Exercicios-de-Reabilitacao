# KERAAL Coach — feedback ao vivo de exercícios de reabilitação lombar

Projeto da disciplina **Aprendizado Profundo** (UFRN). O sistema compara, em tempo real, a execução de um exercício
capturada pela webcam com a base **KERAAL** (pacientes com dor lombar) e indica **se** a execução está incorreta e
**em que região do corpo** (braço esquerdo, braço direito ou coluna).

Exercícios (siglas dos arquivos do KERAAL; correspondência inferida dos nomes dos exercícios do artigo):

| Sigla | Exercício | Erros anotados (artigo) |
|---|---|---|
| CTK | Esconder o rosto (respiratório, braços a 90°) | braços pouco elevados / pouco abertos |
| ELK | Alongamento lateral do tronco | braço oposto fora do corpo, tronco pouco inclinado, braço de cima não dobrado |
| RTK | Rotação do tronco | braços pouco elevados, rotação insuficiente, tronco inclinado para o lado |

## Como funciona

1. **Visão computacional:** MediaPipe BlazePose extrai 33 keypoints por frame; o projeto usa 13 (cabeça, ombros,
   cotovelos, punhos, quadris, joelhos, tornozelos).
2. **Características por frame:** posições normalizadas pelo quadril e pelo tamanho do tronco, ângulos do tronco e dos
   braços, mais o código do exercício (40 canais). Janelas de 64 frames (~2 s).
3. **Modelo principal:** CNN 1D (~85 mil parâmetros) multitarefa, com duas saídas: "execução incorreta?" e a
   probabilidade de erro em [braço esquerdo, braço direito, coluna]. Há também uma LSTM como baseline.
4. **Referência (DTW):** compara a janela com execuções corretas do dataset, por região do corpo, sem usar rótulos de
   erro. A razão entre a distância e um limiar (percentil 95 de participantes diferentes) acima de 1 indica desvio.
5. **Ao vivo:** a cada 6 frames a CNN avalia a janela mais recente (com suavização e paciência de 2 decisões). Se
   dispara o alerta, as regiões com maior probabilidade ficam em vermelho; as razões do DTW aparecem em laranja.
   Se quase não há movimento, mostra "Sem movimento". Um modelo por exercício, carregado após a escolha.

**Treino.** Rótulos por janela vêm dos trechos de tempo anotados pelos médicos: a janela é "incorreta" se pelo menos
25% dela cobre um trecho de erro; fora dos trechos vale "correta"; região desconhecida é ignorada na perda do "onde".
Perda = entropia cruzada binária (incorreta) + 0,5 × entropia cruzada das regiões, AdamW (lr 1e-3), 6 épocas,
aumento de dados (rotação, escala, ruído, deformação de tempo, deslocamento). A divisão é sempre **por participante**.

## 1. Instalação (Windows)
Python 3.10–3.12.
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test.py        # dados sintéticos; deve terminar com "TUDO OK"
```

## 2. Dataset (não está no repositório)
Baixe em http://nguyensmai.free.fr/KeraalDataset.html. Para este projeto bastam a modalidade **BlazePose** (JSON) e as
anotações (`.anvil`) dos grupos 1A, 2A e 3. Coloque em `KERAAL_DATA/` na raiz do projeto:
```
KERAAL_DATA/group1A/blazepose/...  KERAAL_DATA/group1A/annotatorA/...
KERAAL_DATA/group2A/...            KERAAL_DATA/group3/blazepose/...
```
O dataset contém dados de pacientes de um ensaio clínico: não o publique. Licença BSD-2-Clause (cópia em
`samples/KERAAL_LICENSE.txt`, junto de 3 gravações de exemplo).

## 3. Passo a passo
```
python scripts/build_manifest.py --root KERAAL_DATA --out manifest.csv
python scripts/train.py --manifest manifest.csv --root KERAAL_DATA --run-name final_ctk --exercises CTK --exclude-groups 3
python scripts/train.py --manifest manifest.csv --root KERAAL_DATA --run-name final_rtk --exercises RTK --exclude-groups 3
python scripts/train.py --manifest manifest.csv --root KERAAL_DATA --run-name final_elk --exercises ELK --exclude-groups 3
python scripts/pick_examples.py --manifest manifest.csv --root KERAAL_DATA     # vídeos de exemplo
python scripts/download_pose_model.py                                           # modelo do MediaPipe (1x)
python scripts/live.py                                                          # webcam; pergunta o exercício
```
- `--exclude-groups 3` treina só com pacientes e saudáveis anotados (1A e 2A). O grupo 3 (profissionais simulando erros)
  não transferiu bem para pacientes nos testes.
- O `train.py` imprime as métricas no conjunto de teste (participantes não vistos). Não reavalie um modelo com
  `evaluate.py` usando participantes do treino: o resultado seria otimista.
- Opções do `live.py`: `--exercise CTK` (sem perguntar), `--no-example`, `--no-ref` (sem DTW), `--idle-thr`,
  `--video arquivo.mp4`, `--replay samples/G3-BP-CTK-P1T1-Unknown-C-0.json --replay-aspect 1.7647` (sem câmera),
  `--log saida.csv`, `--save saida.mp4`.
- Teclas: `1/2/3` troca o exercício, `v` vídeo de exemplo, `r` reinicia, `m` espelha, `q`/`ESC` sai.

## 4. Resultados
AUC em **participantes não vistos** (CNN, treino só com 1A+2A, validação cruzada de 3 grupos por participante, média de
3 sementes). Janela = trecho de 2 s; gravação = média das janelas do vídeo.

| Exercício | AUC por janela | AUC por gravação |
|---|---|---|
| CTK | ~0,65 | ~0,78 |
| RTK | ~0,68 | ~0,78 (varia de 0,68 a 0,85 entre sementes) |
| ELK | ~0,49 | ~0,47 (no acaso) |

- **Erros simulados (grupo 3):** AUC 0,93–0,98 no CTK, mas o treino com o grupo 3 não transfere para pacientes (0,45–0,57).
- **Localização do erro (só no RTK dá para medir):** braços, DTW 0,80–0,86 e CNN 0,64–0,74; coluna, ambos próximos do
  acaso. No CTK todos os erros anotados são nos braços e no ELK 95% são na coluna, então não há o que localizar.
- A acurácia simples engana: por janela só 18–27% são de erro. Compare sempre com a linha de base "classe mais comum".
- **Testado sem ganho consistente:** GRU, LSTM, Transformer, gradient clipping, ajuste fino a partir do grupo 3,
  espelhamento, erros sintéticos, características de velocidade, autoencoder só com execuções corretas, profundidade (z)
  e CNN por região. O ruído entre sementes (~0,04) é do tamanho dos efeitos.

## 5. Limitações
- **Poucos dados anotados:** cerca de 10 participantes por exercício; a concordância entre anotadores é moderada
  (κ ≈ 0,63).
- **ELK não foi aprendido** e o "onde" só é mensurável no RTK. Os rótulos de região quase nunca separam esquerdo e direito.
- **Domínio:** o KERAAL foi gravado com Kinect e câmera fixa; a webcam de notebook muda ângulo e enquadramento. Fique de
  corpo inteiro e de frente. O limiar de "Sem movimento" (0,04) é uma estimativa e pode precisar de ajuste.
- **Não é dispositivo médico.**

## Créditos e referências
- Dados: S. M. Nguyen et al., *A Medical Low-Back Pain Physical Rehabilitation Dataset for Human Body Movement
  Analysis*, IJCNN 2024 (KERAAL, BSD-2-Clause).
- Disciplina: Aprendizado Profundo, UFRN.
