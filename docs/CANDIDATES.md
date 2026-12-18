# 기본 연산 검토 기록

[README](../README.md) · [첫 관문 시험대](GATE1_TESTBENCH_1218.md)

## 01 · 관측 오차에서 수정량 추정

**2026-12-18 · 수식 검토 후 미채택 · 구현 및 실험 없음**

관측에 섞인 잡음까지 그대로 배우면 다음 예측에 손해가 날 수 있다. 한 생애에서 축적한 오차 통계로 실제 수정할 성분을 더 정확히 추정할 수 있는지 검토했다.

### 연산

단위 입력 $x$, 예측 연결 $W$, 관측 결과 $y$에 대해

$$
e=y-Wx,\quad q=\tanh(e),\quad W'=W+(e-Aq)x^\top
$$

로 둔다. 현재 수정에는 이전 관측까지의 $A$를 쓰고, 새 관측을 반영해 다음 수정에 쓸 $A$를 구한다.

$$
C_t=\frac1t\sum_{i=1}^t q_iq_i^\top,\qquad
B_t=\frac{\sigma^2}{t}\sum_{i=1}^t\operatorname{diag}(1-q_i^2)
$$

$$
A_{t+1}=B_t(C_t+\lambda I)^{-1},\qquad A_1=0,\quad \lambda>0
$$

두 평균은 누적 통계만 유지해 갱신할 수 있다. 출력 폭이 $m$일 때 행렬 저장은 $O(m^2)$, 일반적인 직접 역산은 $O(m^3)$이다.

### 검토 결과

실제 필요한 수정량 $d$에 독립 가우스 잡음이 더해져 $e=d+\xi$이고 분산 $\sigma^2$를 안다고 가정했다. 고정된 $A$에 대해 Stein 항등식을 적용하면 모집단 위험은 다음과 같다. 여기서 $B,C$는 위 통계의 모집단 기댓값이다.

$$
\mathbb E\|e-Aq-d\|^2=m\sigma^2-2\operatorname{tr}(AB)+\operatorname{tr}(ACA^\top)
$$

여기에 $\lambda\|A\|_F^2$를 더해 최소화하면 위와 같은 형태를 얻는다. 한 단계의 수정 위험을 낮추는 것만으로 새 법칙을 익히는 데 필요한 경험량이 줄었다고 결론낼 수 없다.

### 미채택 근거

1. 핵심 추정 원리를 기존 Stein 불편 위험 추정과 SURE-LET 계열로 설명할 수 있다.
2. 관측 잡음 분산을 미리 요구한다. 잡음이 없으면 $B=0$이므로 정규화 델타 규칙으로 돌아간다.
3. 입력이 겹칠 때 다른 대상의 예측 변화는 여전히 입력 내적에 비례한다. 출력 오차 통계만으로 공유 입력 구조를 발견한다는 근거도 없다.

이 기록은 독자 연산 후보에서 제외한 이유를 보존한다. 실제 성능을 측정해 탈락시킨 결과는 아니다.

관련 문헌명은 기억에 근거해 기록했다. 원문 대조는 미완료다.

- Stein, *Estimation of the Mean of a Multivariate Normal Distribution*
- Blu & Luisier, *The SURE-LET Approach to Image Denoising*
