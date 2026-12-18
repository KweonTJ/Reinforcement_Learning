# Reinforcement Learning

Python과 DeZero를 활용하여 강화학습의 기초 개념부터 가치 기반 및 정책 기반 알고리즘까지 학습하고, GridWorld, CartPole, MountainCar 환경에서 정책 학습 및 성능 비교를 실습한 프로젝트입니다.

## 1. Project Overview

- **목적:** 강화학습의 주요 알고리즘 구현 및 학습 성능 분석
- **개발 언어:** Python
- **주요 기술:** NumPy, pandas, Matplotlib, DeZero, Gymnasium
- **학습 분야:** MDP, Bellman Equation, Dynamic Programming, Monte Carlo, TD Learning, Deep Reinforcement Learning
- **실행 환경:** Jupyter Notebook 및 Python
- **실습 환경:** Multi-Armed Bandit, GridWorld, CartPole-v0, MountainCar-v0

## 2. Key Features

- **Fundamentals & Tabular Methods**
  - Multi-Armed Bandit 기반 탐색 및 활용 전략 비교
  - MDP 및 Bellman Equation 기반 가치 함수 이해
  - Policy Evaluation, Policy Iteration, Value Iteration 구현
  - Monte Carlo Prediction 및 Control, SARSA, Q-Learning 실습
- **Deep Reinforcement Learning**
  - DeZero 기반 신경망 순전파·역전파 및 가치 함수 근사
  - 경험 재생 및 타깃 네트워크를 적용한 DQN 구현
  - Actor-Critic 기반 MountainCar 정책 및 가치 함수 학습
- **Performance Evaluation**
  - 학습률, 할인율, 탐색 확률 및 신경망 깊이에 따른 성능 비교
  - DQN 경험 재생 버퍼, 미니배치 크기 및 타깃 네트워크 동기화 주기 분석
  - Actor-Critic 보상 설계, 학습률 및 할인율 변화 실험
  - 학습 곡선, 성공률, 정책 히트맵, 체크포인트 및 실험 결과 CSV 관리

## 3. Source Code

### Sequential Decision Making

- [`bandit.ipynb`](2.%20Sequencial%20Decision%20Making/bandit.ipynb): ε-greedy 기반 Multi-Armed Bandit
- [`bandit_avg.ipynb`](2.%20Sequencial%20Decision%20Making/bandit_avg.ipynb): 반복 실험 및 평균 승률 비교
- [`non_stationary.ipynb`](2.%20Sequencial%20Decision%20Making/non_stationary.ipynb): 비정상 보상 환경에서 표본평균과 고정 학습률 비교
- [`실험 그래프 및 과제 자료`](2.%20Sequencial%20Decision%20Making)

### Markov Decision Process & Bellman Equation

- [`3주차 Homework.pdf`](3.%20Markov%20Decision%20Process/3%EC%A3%BC%EC%B0%A8%20Homework.pdf): MDP, 가치 함수 및 Bellman Equation 관련 개념·수식 정리

### Dynamic Programming

- [`gridworld.ipynb`](5.%20Dynamic%20Programing/gridworld.ipynb): GridWorld 환경 실습
- [`policy_eval.py`](5.%20Dynamic%20Programing/policy_eval.py) / [`policy_eval.ipynb`](5.%20Dynamic%20Programing/policy_eval.ipynb): 정책 평가
- [`policy_iter.py`](5.%20Dynamic%20Programing/policy_iter.py) / [`policy_iter.ipynb`](5.%20Dynamic%20Programing/policy_iter.ipynb): 정책 평가 및 개선
- [`value_iter.ipynb`](5.%20Dynamic%20Programing/value_iter.ipynb): 가치 반복 및 최적 정책 시각화
- [`실험 그래프 및 과제 자료`](5.%20Dynamic%20Programing)

### Monte Carlo Method

- [`mc_eval.ipynb`](6.%20Monte%20Carlo%20Method/mc_eval.ipynb): 에피소드 기반 정책 평가
- [`mc_control_alpha.ipynb`](6.%20Monte%20Carlo%20Method/mc_control_alpha.ipynb): 학습률 변화에 따른 Monte Carlo Control 실험
- [`mc_control_epsilon.ipynb`](6.%20Monte%20Carlo%20Method/mc_control_epsilon.ipynb): 탐색 확률 변화에 따른 학습 성능 분석
- [`실험 그래프 및 과제 자료`](6.%20Monte%20Carlo%20Method)

### Temporal Difference Method

- [`sarsa.ipynb`](7.%20Temporal%20Difference%20Method/sarsa.ipynb): On-policy SARSA 기반 GridWorld 학습
- [`q_learning.ipynb`](7.%20Temporal%20Difference%20Method/q_learning.ipynb): Off-policy Q-Learning 기반 GridWorld 학습
- [`sarsa_one_cell.ipynb`](7.%20Temporal%20Difference%20Method/sarsa_one_cell.ipynb) / [`q_learning_one_cell.ipynb`](7.%20Temporal%20Difference%20Method/q_learning_one_cell.ipynb): 학습률·탐색 확률 조합 실험
- [`TD 실험 결과`](7.%20Temporal%20Difference%20Method/td_results): 학습 곡선, 히트맵 및 CSV

### Neural Network

- [`dezero4.ipynb`](8.%20Neural%20Network/dezero4.ipynb): DeZero 기반 2계층 회귀 신경망 및 사인 함수 근사
- [`실험 결과 및 과제 자료`](8.%20Neural%20Network)

### Deep Q-Network

- [`9. q_learning_nn.ipynb`](9.%20Deep%20Q-Network/9.%20q_learning_nn.ipynb): 신경망 기반 GridWorld Q-Learning 및 신경망 깊이·할인율·탐색 확률 실험
- [`9. dqn2.ipynb`](9.%20Deep%20Q-Network/9.%20dqn2.ipynb): CartPole-v0 DQN 학습 및 하이퍼파라미터 비교
- [`DQN 실험 결과`](9.%20Deep%20Q-Network/Q2_DQN_results): 학습 곡선, 파라미터별 비교, CSV 및 최적 정책 체크포인트

### Policy Based Method

- [`actor_critic.ipynb`](10.%20Policy%20Based%20Method/actor_critic.ipynb): Actor-Critic 기반 MountainCar-v0 정책 학습
- [`mountain_car.ipynb`](10.%20Policy%20Based%20Method/mountain_car.ipynb): Gymnasium MountainCar 환경 구현 코드
- [`MountainCar_ActorCritic_Additional_Experiments.ipynb`](10.%20Policy%20Based%20Method/MountainCar_ActorCritic_Additional_Experiments.ipynb): 보상 설계, 할인율, Actor·Critic 학습률 및 체크포인트 추가 실험
- [`Actor-Critic 실험 결과`](10.%20Policy%20Based%20Method/Data): 보상 비교, 평가 CSV 및 체크포인트
- [`정책 히트맵`](10.%20Policy%20Based%20Method/MountainCar_Policy_Heatmap.png) / [`실행 영상`](10.%20Policy%20Based%20Method/MountainCar_ActorCritic-episode-0.mp4)

### Final Project

- [`Project Presentation`](11%20Project/11.%20Project.pptx): 기말 프로젝트 발표 자료
- [`Project Report`](11%20Project/Data/Project.pdf): 프로젝트 PDF 자료
- [`Project Data`](11%20Project/Data): PPO Actor 및 제어 구조 도식, 듀얼 암 URDF 및 로봇 모델 자료

## 4. Development Notes

- Python, Jupyter Notebook, NumPy, pandas, Matplotlib, DeZero 및 Gymnasium 라이브러리 필요
- GridWorld 실습에는 각 단원에 포함된 `common/` 모듈 필요
- CartPole-v0 및 MountainCar-v0의 실행·영상 저장에는 환경 버전에 맞는 추가 패키지가 필요할 수 있음
- `bandit_avg.ipynb`, `non_stationary.ipynb` 실행 시 별도 `bandit.py` 모듈 필요
- `mc_eval.py`, `mc_control.py`는 빈 파일이며 구현은 해당 Notebook에 포함
- 단일 시드 실험은 일반적인 성능 우위를 확정하기 어려우므로 반복 평가 필요
- 개발 당시의 실습용 소스코드로, 최신 라이브러리 환경에서는 일부 수정이 필요할 수 있음
