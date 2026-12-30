# AIFFEL Campus Online Code Peer Review Templete

- 코더 : 김한웅
- 리뷰어 : 김윤지

# PRT(Peer Review Template)

- [x] **1. 주어진 문제를 해결하는 완성된 코드가 제출되었나요?**
  - 네이버 영화리뷰 데이터로 SentencePiece 모델을 학습하고, `sp_tokenize()`를 구현해 BiLSTM 감정 분류 모델을 학습했습니다.
  - **test accuracy 84.71%**로 기준(80%)을 넘었고, KoNLPy Okt(84.54%)와 비교하고 model_type(unigram/bpe) × vocab_size(4000/8000/16000) 6가지 조합까지 실험했습니다.
  - 📸 근거: 4-7 셀 `test loss: 0.3626 / test accuracy: 0.8471` 출력, 4-8 셀 `SentencePiece 0.8471 / Okt 0.8454` 출력

- [x] **2. 전체 코드에서 가장 핵심적이거나 가장 복잡하고 이해하기 어려운 부분에 작성된 주석 또는 doc string을 보고 해당 코드가 잘 이해되었나요?**
  - 가장 핵심적인 부분은 **`SentimentModel.forward()`**라고 생각합니다. 패딩을 제외한 실제 문장 길이를 구해 `pack_padded_sequence`로 LSTM에 넣는 부분이 이 코드에서 가장 복잡합니다.
  - `# 패딩을 뺀 실제 문장 길이`, `# 정방향 + 역방향 마지막 hidden state` 주석 덕분에 각 줄의 역할을 바로 이해할 수 있었습니다.
  - `train_model()`의 `# validation loss가 가장 낮았던 가중치로 복원`, `okt_tokenize()`의 `# 사전에 없는 단어는 <unk>(1)` 주석도 이해에 도움이 됐습니다.
  - 다만 함수에 doc string은 없어서, `sp_tokenize()`·`train_model()`에 입력/출력 설명이 있으면 더 좋을 것 같습니다.
  - 📸 근거: 4-5 셀 `forward()` 코드와 주석

- [x] **3. 에러가 난 부분을 디버깅하여 문제를 해결한 기록을 남겼거나 새로운 시도 또는 추가 실험을 수행해봤나요?**
  - 프로젝트 기준에 더해 여러 가지를 추가로 시도했습니다.
    1. **`--pad_id=0 --unk_id=1`로 패딩과 `<unk>`를 분리**했습니다. SentencePiece 기본 설정에서는 0번이 `<unk>`라서 패딩과 겹치는데, 이 문제를 처음부터 해결했습니다.
    2. 레슨의 `sp_tokenize()`에서 리스트를 `torch.tensor()`로 바꿔 `pad_sequence()` 에러를 해결하고, `max_len`과 `vocab_file`을 매개변수로 추가했습니다.
    3. **train/validation을 8:2로 나누고** val_loss가 가장 낮은 가중치로 복원했습니다(early stopping과 비슷한 효과).
    4. Okt 사전을 SentencePiece와 **같은 8,000개로 맞춰** 공정하게 비교하고, `<unk>` 비율(11.93%)도 계산했습니다.
    5. Dropout(0.3), `pack_padded_sequence`, MPS(Mac GPU) 지원을 추가했습니다.
  - 다만 에러 원인과 해결 과정이 마크다운으로 따로 기록되어 있지는 않아서, 어떤 문제를 겪었는지 글로 남겨 주시면 더 좋을 것 같습니다.
  - 📸 근거: 4-3 셀 `--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3`, 4-6 셀 train/validation 분리 코드

- [ ] **4. 회고를 잘 작성했나요?**
  - 노트북이 4-9 결과 그래프 코드 셀로 끝나고, **결과 분석과 회고(배운 점, 아쉬운 점, 느낀 점)가 작성되어 있지 않습니다.**
  - 6가지 조합의 val_acc가 0.850~0.855로 거의 비슷한데, 어떤 설정이 가장 좋았고 왜 그렇다고 생각하는지 해석이 있으면 좋겠습니다.
  - 전체 실행 흐름을 보여 주는 그래프나 도식도 없습니다.
  - 📸 근거: 노트북 마지막 셀(4-9 그래프 코드)

- [x] **5. 코드가 간결하고 효율적인가요?**
  - `sp_tokenize(s, corpus, vocab_file, max_len)`에 vocab 파일과 길이를 매개변수로 받게 해서, 6가지 조합 실험에 **같은 함수를 재사용**했습니다.
  - `evaluate()`, `train_model()`, `okt_tokenize()`로 학습·평가·토큰화를 함수화했고, 2중 for문으로 실험을 자동화했습니다.
  - 개선할 점:
    - `sp_tokenize()`가 Step 3(레슨 버전)과 4-4에 두 번 정의되어 있고, `import`도 여러 셀에서 반복됩니다.
    - `#%%`로 여러 단계가 한 셀에 합쳐져 있어, 셀을 나누면 읽기 쉬울 것 같습니다.
    - `open()`에 `encoding='utf-8'`이 없고, `JAVA_HOME`이 Mac 전용 경로로 고정되어 있어 다른 환경에서는 동작이 다를 수 있습니다.
  - 📸 근거: 4-9 셀 2중 for문에서 `sp_tokenize(sp, ..., vocab_file=prefix + '.vocab')` 재사용 부분

# 회고(참고 링크 및 코드 개선)

```
# 리뷰어의 회고
- 제 프로젝트에서는 SentencePiece의 0번(<unk>)과 패딩 0이 겹치는 문제를 해결하지 못하고
  회고에 "다음에 해 볼 것"으로만 적었는데, hanwong님은 학습 옵션 --pad_id=0 --unk_id=1로
  처음부터 분리하셨습니다. 바로 제가 찾던 해결 방법이라 많이 배웠습니다.
- 같은 SentencePiece unigram 8000인데 저는 1 epoch에 81.69%, hanwong님은 5 epoch +
  validation + pack_padded_sequence로 84.71%였습니다. 학습 설정과 패딩 처리만으로
  약 3%p 차이가 난다는 것을 확인했습니다.
- 흥미로운 점은 Okt입니다. 저는 전체 사전(104,678개)으로 OOV 2.7%, hanwong님은 8,000개로
  제한해 <unk> 11.9%였는데, 두 경우 모두 SentencePiece와 성능이 거의 같았습니다.

# 참고 링크
- SentencePiece 학습 옵션(pad_id, unk_id 등): https://github.com/google/sentencepiece/blob/master/doc/options.md
- PyTorch pack_padded_sequence: https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html

# 코드 개선 제안
# sp_tokenize()에 doc string을 추가하면 입력/출력을 바로 이해할 수 있습니다.
def sp_tokenize(s, corpus, vocab_file='./nsmc_spm.vocab', max_len=64):
    """문장 리스트를 SentencePiece id 텐서로 바꿉니다.

    Args:
        s: 학습된 SentencePieceProcessor
        corpus: 원문 문장 리스트
        vocab_file: SentencePiece .vocab 파일 경로
        max_len: 문장당 최대 토큰 수 (넘는 부분은 자름)
    Returns:
        tensor: (문장 수, max_len) 패딩된 LongTensor (패딩 = 0)
        word_index, index_word: 토큰 ↔ id 사전
    """
    ...

# 결과 차이가 0.5%p 이내라서, seed를 바꿔 여러 번 돌리고 평균을 내면 더 신뢰할 수 있습니다.
# for seed in [42, 7, 2026]: ... 결과 평균 비교
```
