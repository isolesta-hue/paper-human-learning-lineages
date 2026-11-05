# D84 동물 나침반 — 범용 학습 로직의 공통 바닥 (첫 지도, 2026-10-23)

## 왜
- 사용자 생각(10-23): "이 학습로직이라는건 생각해보면 인간만 가진게 아니니까 비교와 나침반으로서 사용하는 정보를 인간 아기나 llm뿐만 아니라 동물까지 확장하는게 좋을까?"
  → 다미의 추천 (가) "D84로 기록하고 먼저 지도만" → 사용자 결정 "응, 그렇게 진행하자."
- 거의 모든 동물이 가진 배우는 방식은 몸·언어에 매이지 않은 **공통 바닥**이다. 범용 학습 로직(Q14 ① 일반 배움 장치)이 갖춰야 할 것을 가장 잘 가려 준다.
  사람만의 것(말, 함께 주의하기, 지나친 따라 하기)은 그 위의 층이다.
- 세 나침반의 자리:
  - **동물** = 공통 바닥. 작은 뇌·적은 경험으로 배우는 것 — 세 번째 목표의 "용량" 눈금.
  - **아기**(D71) = 그 위의 사람 고유 능력과 "적은 경험" 눈금 — 주 나침반 그대로.
  - **LLM** = 반대편 끝(아주 많은 경험, 한 가지 방식).
- 동물 학습 연구는 원래 **곡선**을 잰다(기준에 닿기까지의 시도 수, 규칙이 바뀐 뒤의 회복). 우리 규칙(최종 점수가 아니라 곡선의 모양)과 같은 눈이다.

## 쓰는 규칙
- **이정표이지 과녁이 아니다.** 동물 결과에 맞춰 설정·상수를 고치지 않는다(굿하트; 10-08 "목적과 목표를 가른다").
- **사람에게 쓰는 원칙을 동물에도**(09-23): 그 능력이 그 동물에게 **왜 생겼나**(먹이·포식자·생태), **그 제약이 AI에도 있나**를 먼저 따진다. 없으면 가져오지 않거나 AI에 맞게 바꾼다.
- **모건의 공준**(Morgan 1894: 낮은 능력으로 설명되면 높은 능력을 가정하지 말라) = 우리 규칙 1(단순 기준선과 셔플). 동물 연구의 오래된 다툼(이행 추론의 가치 전이, 메타인지의 연상 설명)이 그대로 우리 시험의 대조가 된다.
- 시험은 **세상 생성기 쪽**에 만든다(몸에 넣지 않음). 하나씩 사전 등록(가정·기준선·셔플·회귀)을 거친다.
- 다미의 몸은 듣고 답하기만 한다(행동·보상 없음). 단서로 결과를 예측하는 학습(고전적 조건화의 꼴)은 지금 몸으로 시험할 수 있고, 행동해서 보상받는 학습(조작적)은 반응하는 상대 세상(D70) 뒤로 미룬다.

## 지도 (현상 13 + 가져오지 않는 예 1)
열 뜻: **다미** = 이미 있나 · **시험** = 지금 몸으로 시험이 되나 · **아기** = 아기 나침반(D71 눈금, 1단계 기준 0~9, D72)이 이미 주나 · **판정** = 동물 나침반만의 새 시험인가(지도 단계의 판단 — 추론이며, 실제 쓸모는 시험으로).

| # | 현상(동물, 출처) | 왜 생겼나 → AI에도? | 다미 | 시험 | 아기 | 판정 |
|---|---|---|---|---|---|---|
| 1 | **익숙해짐과 다시 놀람**(습관화·탈습관화): 되풀이되는 무해한 자극에 반응이 줄고, 새 자극에 되살아남 — 선충(뉴런 302개)·군소부터 사람까지(특징 10가지, Rankin 외 2009) | 무해한 것에 주의·힘을 아낌 → AI도 계산·주의 예산이 있음(그대로) | 놀람 신호 있음(발견 40 — 판단에서는 오히려 습관화가 해; 발견 156) | 예: 같은 문장 되풀이 때 몸의 예측 오차가 줄고 새 문장에 다시 커지나(기록만) | **있음**: 아기 연구의 기본 방법(보는 시간)이고, 우리 기대 위반 시험(발견 129)이 그 아이 판 | 겹침 |
| 2 | **소거와 되살아남**(재생): 결과가 끊기면 반응이 사라지지만, 소거한 맥락을 떠나면 옛 반응이 돌아옴 — 소거는 지움이 아니라 맥락에 묶인 새 배움(쥐·사람, Bouton 2004) | 세상이 되돌아갈 수 있으니 옛 지식을 보관 → AI에도 그대로(우리 원칙 "가지치기 → 보관 + 계산에서 빼기"와 같은 방향) | 규칙이 바뀐 방은 기준틀 부품이 사람이 준 대칭 8개에서 고름(발견 131); 옛 규칙을 지우나·맥락에 묶나는 잰 적 없음; 맥락 좌표(발견 58)는 잠듦 | 예: 방 A에서 짝을 배움 → 방 B에서 짝이 바뀜 → 방 A로 돌아와 물음(ABA) | 없음 | **새 시험** |
| 3 | **차단**(Kamin 1969)과 **예측 오차로 배우기**(Rescorla & Wagner 1972): 결과를 이미 예측하는 단서가 있으면, 함께 나온 새 단서는 거의 배우지 않음 — 쥐·비둘기·사람 | 이미 아는 결과에 단서를 더 붙이면 중복 → AI도 같음(기계학습의 지름길 학습) | 몸(신경망)은 오차로 배우고, 연결 기록·통째 기억은 함께 나옴을 셈 — 두 길이 섞여 있어 다미가 차단을 보일지 모름(README에 걱정으로만 적힘) | 예: 1단계 A→X, 2단계 AB→X, 시험 B→? 대 2단계만 들은 대조. **함께 나옴 기준선(규칙 1 (나))은 차단을 보이지 않음** — 기준선과 다른 예측을 내는 드문 시험 | 없음 | **새 시험** |
| 4 | **역전 학습, 거듭할수록 빨라짐**: 맞는 짝을 뒤집어 주면 처음엔 옛 답을 고집하다 바꾸고, 뒤집기를 거듭할수록 빨리 바꿈 — 쥐(Mackintosh 외 1968), 꿀벌(Komischke 외 2002) | 먹이 자리의 규칙이 바뀜 → AI도 규칙이 바뀌는 세상(교과 바뀜, 거꾸로 방)에 있음 | 한 번 바뀌는 것은 기준틀 부품이 맡음; "거듭할수록 빨라지나"는 잰 적 없음 | 예: 같은 짝을 회차마다 뒤집고, 뒤집은 뒤 다시 맞히기까지의 문장 수가 뒤집기 횟수에 따라 줄어드나(곡선) | 일부: 차원 바꿔 카드 분류(DCCS, Zelazo 2006 — 3세는 옛 규칙 고집, 4~5세 통과)는 한 번 바꾸기뿐 | **새 시험**(거듭됨) |
| 5 | **배우는 법 배우기**(학습 세트, Harlow 1949): 비슷한 문제를 수백 개 겪은 원숭이가 새 문제를 한 번 만에 풂 | 같은 꼴의 문제가 되풀이되는 환경 → AI에 그대로 — 우리 완성 기준("회차를 거듭할수록 벌어짐")의 동물 판 | 방법 층이 생애 안에서 배우는 법을 고침; 생애를 넘는 공책은 없음(README "자기 눈" 절에 이미 인용) | 예: 방마다 새 이름을 배우는 세상에서, 방 순서에 따라 한 번 들은 이름의 정답률이 오르나(저장된 열쇠로 되는지 먼저 확인) | 있음(다른 각도): 어휘 폭발(18~24개월) | 겹침 |
| 6 | **잠재 학습·인지 지도**(Tolman 1948): 보상 없이 돌아다닌 쥐가 보상이 생기자 곧바로 지름길을 씀 | 보상과 상관없이 세상을 익혀 둠 → AI에 그대로 | **있음**: 다미의 배움은 모두 보상 없음; 월드모델, 두 관계 잇기(D72 설계 안 대조 1.000) | — | 일부 | 이미 있음 |
| 7 | **이행 추론**: A>B, B>C … 를 배운 뒤 B 대 D — 비둘기(von Fersen 외 1991, 같은 논문이 단순한 "가치 전이"로 설명), 물고기(Grosenick 외 2007) | 서열 사회에서 싸우지 않고 순위 알기 → AI엔 그 제약 없음; 원리(관계 잇기)만 | 떨어져 들은 짝 잇기·사슬 있음 | 예 | 있음: 4세 무렵(Bryant & Trabasso 1971) | 겹침(모건의 공준의 교과서 예로만) |
| 8 | **같음·다름 관계를 처음 보는 자극으로 옮김**: 꿀벌(뉴런 약 100만, Giurfa 외 2001 — 상으로 훈련), **갓 깬 오리는 상 없이 각인만으로**(Martinho & Kacelnik 2016) | 꽃 찾기·어미 알아보기 — 개별 특징보다 관계가 안정적 → AI에도 이득(관계 일반화) | 틀(두 벡터의 차이 = 관계)이 있음; 처음 보는 요소로 같음·다름을 옮기는 시험은 없음 | 예: 같은 낱말 둘 / 다른 낱말 둘의 문장을 들은 뒤 처음 듣는 낱말 쌍으로 물음 — 함께 나옴 기준선은 새 낱말에 정보가 없어 우연. **오리 판이 다미의 조건(상 없음)과 같다** | 아기 연구엔 있음(7개월 ABA/ABB, Marcus 외 1999), 우리 눈금·1단계 기준엔 없음 | **새 시험** |
| 9 | **모르면 기권하기와 그 기권의 옮김**: 원숭이·돌고래(Smith 외 2003), 쥐(Foote & Crystal 2007 — 같은 저자들의 뒤 연구가 다시 의문); 원숭이는 추가 훈련 없이 다른 과제에 기권을 옮김(Washburn 외 2006); 반론: 단순 강화 학습으로 설명된다(Le Pelley 2012) | 틀리면 손해가 큰 선택에서 빠짐 → AI에도: 틀린 답의 비용, 정렬("모르면 모른다고 하기")과 직결 | 발견 175·176: 기권은 종류 문지기의 "답 없음"뿐, 확신 있는 틀림; 들은 꼴에서 잰 것이 문항 꼴로 옮겨지지 않음 | 설계 필요: "모름" 답을 한 과목에서 가르치고 **다른 과목의 첫 문항부터** 옮겨지나 — 가르치는 방식에 사람이 정하는 몫이 큼 | 없음(아이의 "몰라요"는 3~4세 뒤, 눈금에 없음) | **새 시험** (D82·D83 다시 볼 때의 1순위) |
| 10 | **일화 비슷한 기억**(무엇·어디·언제, 덤불어치 Clayton & Dickinson 1998) | 숨긴 먹이가 상하기 전에 찾기 → AI엔 그 제약 없음; 원리(묶어 기억)만 | **있음**: 일화 저장소(D80, 발견 174), "언제"(발견 152) | — | 일부 | 이미 있음 |
| 11 | **가려진 물체 추론**: 경험 없는 갓 깬 병아리도 숨을 수 있는 가림막을 고름(Chiandetti & Vallortigara 2011) | 태어나자마자 움직여야 하는 몸 → 타고난 핵심 지식의 예; AI에선 "사람이 준 몫"의 근거 | **있음**: 대상 영속성(발견 126 T6), 물리 넷(기준 6) | — | 있음(기준 6) | 이미 있음 — 단, "경험 없이"는 우리 부품이 사람 몫인 것과 같은 자리라는 근거 |
| 12 | **어림 수**(비율에 따른 구별, 웨버 법칙) — 물고기·벌·병아리·원숭이 | 먹이·무리 크기 비교 → AI엔 정확한 수가 쉬움 | 잼: 발견 135 — 다미는 정확한 선형 크기, 웨버 없음(D1b 닫힘) | — | 있음 | 이미 잼 |
| 13 | **따라 하기의 두 갈래**: 침팬지는 원인이 보이면 결과만 따라 하고(에뮬레이션), 3~4세 아이는 쓸데없는 동작까지 따라 함(과잉 모방, Horner & Whiten 2005) | 사람: 문화(관습)를 통째로 물려받기 → 이 프로젝트의 출발("따라 하기")과 직결 | 내부 모방(입력 = 정답)은 통째로 따라 함 — 과잉 모방 쪽 | 아니오: 행동이 있는 세상 필요 | 사람 쪽 반이 여기 | 나중(D70 반응하는 상대 세상 뒤) |
| (빼는 예) | **맛 혐오**(Garcia & Koelling 1966): 한 번, 몇 시간 늦은 탈에도 배움 — 그러나 맛과 탈은 잇고, 빛·소리와 탈은 못 이음(준비성) | 독 있는 먹이 피하기 — 생태에 맞춘 장치 → 가져오지 않음 | 원리만 이어짐: "어떤 짝은 쉽게 배우게 타고남" = 종류 문지기(사람이 준 종류 표지)의 동물 판 | — | — | 가져오지 않음 |

## 판정 (10-23 장부의 틀린 조건으로)
- 미리 정한 조건: 아기 나침반이 주지 않는 새 시험이 **3개 미만**이면 따로 두지 않고 아기 나침반의 덧붙임으로 줄인다.
- 지도 결과: 새 시험 **5개**(2 소거와 되살아남, 3 차단, 4 거듭된 역전, 8 같음·다름 옮김, 9 기권의 옮김) → **둘째 나침반으로 둔다.** 겹침 4(1, 5, 7, 13의 반), 이미 있음·잼 4(6, 10, 11, 12), 나중 1(13), 가져오지 않음 1.
- 이 판정은 지도 단계의 추론이다. 실제로 시험이 "부품이 필요한 곳"을 가리키는지는 시험마다 단순 기준선·셔플과 함께 잰 뒤에 말한다.

## 차례 제안 (계산은 D83 뒤, 사용자가 차례를 정함)
1. **9 기권의 옮김** — D82·D83을 함께 다시 볼 때의 첫 후보(사용자 결정 10-23 (가)). 동물 연구가 정한 판정 그대로: 새 과제의 **첫 문항부터** 옮겨지나, 그리고 단순 강화 설명(Le Pelley 2012)과 가르나.
2. **3 차단** — 싸다(작은 세상 하나, 몸 그대로, 기록만). 다미의 답이 오차로 배운 길에서 오나 함께 나옴을 센 길에서 오나를 가르는 진단.
3. **8 같음·다름 옮김(상 없이)** — 틀(관계)이 처음 보는 요소로 옮겨지나.
4. **2 소거와 되살아남 + 4 거듭된 역전** — 규칙이 바뀌는 세상 하나에 열쇠 둘.

## 이것이 가정하는 것 (확장 때 고칠 곳)
- 목록은 사람(다미 세션)이 고른 13개다 — 고정된 목록. 동물 학습 연구의 고전 현상 중 일부일 뿐이다(예: 잠재 억제, 기회 설정, 도구 쓰기, 사회 학습의 다른 꼴은 뺐음).
- 동물 실험은 대개 보상과 행동으로 잰다. 다미에게는 "단서 → 결과 예측"과 "질문에 답"의 꼴로 옮겨야 하고, 옮기는 방식에 사람이 정하는 몫이 있다(특히 9).
- 종의 예는 표본이다. "어느 동물에게나 있다"는 말은 연구된 종에 대한 말이다.
- 출처 확인: 확실하지 않던 열 건(Rankin 2009, Bouton 2004, Mackintosh 1968, Komischke 2002, von Fersen 1991, Martinho & Kacelnik 2016, Foote & Crystal 2007, Horner & Whiten 2005, Chiandetti & Vallortigara 2011, Washburn 2006)은 웹 검색으로 서지를 확인했다. 나머지는 널리 인용되는 고전이라 기억에 기댔다. 확인이 덜 된 것 — Washburn 외 2006은 제목·학술지·권·쪽만 확인(저자는 소속으로 짐작), Le Pelley 2012는 제목·연도만 확인(학술지 미확인).

## 출처
- Rankin, C. H. 외 (2009). Habituation revisited. *Neurobiology of Learning and Memory*, 92(2), 135–138.
- Bouton, M. E. (2004). Context and behavioral processes in extinction. *Learning & Memory*, 11, 485–494.
- Kamin, L. J. (1969). Predictability, surprise, attention, and conditioning. In Campbell & Church (eds.), *Punishment and Aversive Behavior*.
- Rescorla, R. A., & Wagner, A. R. (1972). A theory of Pavlovian conditioning. In Black & Prokasy (eds.), *Classical Conditioning II*.
- Mackintosh, N. J., McGonigle, B., Holgate, V., & Vanderver, V. (1968). Factors underlying improvement in serial reversal learning. *Canadian Journal of Psychology*, 22, 85–95.
- Komischke, B., Giurfa, M., Lachnit, H., & Malun, D. (2002). Successive olfactory reversal learning in honeybees. *Learning & Memory*, 9(3), 122–129.
- Zelazo, P. D. (2006). The Dimensional Change Card Sort (DCCS). *Nature Protocols*, 1, 297–301.
- Harlow, H. F. (1949). The formation of learning sets. *Psychological Review*, 56, 51–65.
- Tolman, E. C. (1948). Cognitive maps in rats and men. *Psychological Review*, 55, 189–208.
- von Fersen, L., Wynne, C. D. L., Delius, J. D., & Staddon, J. E. R. (1991). Transitive inference formation in pigeons. *JEP: Animal Behavior Processes*, 17(3), 334–341.
- Grosenick, L., Clement, T. S., & Fernald, R. D. (2007). Fish can infer social rank by observation alone. *Nature*, 445, 429–432.
- Bryant, P. E., & Trabasso, T. (1971). Transitive inferences and memory in young children. *Nature*, 232, 456–458.
- Giurfa, M. 외 (2001). The concepts of 'sameness' and 'difference' in an insect. *Nature*, 410, 930–933.
- Martinho, A., & Kacelnik, A. (2016). Ducklings imprint on the relational concept of "same or different". *Science*, 353, 286–288.
- Marcus, G. F. 외 (1999). Rule learning by seven-month-old infants. *Science*, 283, 77–80.
- Smith, J. D., Shields, W. E., & Washburn, D. A. (2003). The comparative psychology of uncertainty monitoring and metacognition. *Behavioral and Brain Sciences*, 26, 317–373.
- Foote, A. L., & Crystal, J. D. (2007). Metacognition in the rat. *Current Biology*, 17(6), 551–555.
- Washburn, D. A. 외 (2006). Rhesus monkeys (*Macaca mulatta*) immediately generalize the uncertain response. *JEP: Animal Behavior Processes*, 32(2), 185–189.
- Le Pelley, M. E. (2012). Metacognitive monkeys or associative animals? Simple reinforcement learning explains uncertainty in nonhuman animals.
- Clayton, N. S., & Dickinson, A. (1998). Episodic-like memory during cache recovery by scrub jays. *Nature*, 395, 272–274.
- Chiandetti, C., & Vallortigara, G. (2011). Intuitive physical reasoning about occluded objects by inexperienced chicks. *Proceedings of the Royal Society B*, 278, 2621–2627.
- Horner, V., & Whiten, A. (2005). Causal knowledge and imitation/emulation switching in chimpanzees and children. *Animal Cognition*, 8, 164–181.
- Garcia, J., & Koelling, R. A. (1966). Relation of cue to consequence in avoidance learning. *Psychonomic Science*, 4, 123–124.
- Morgan, C. L. (1894). *An Introduction to Comparative Psychology*.
