# 25. The Future of Generative AI

## 25.00 Foundation Model Evolution

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

기반 모델(Foundation Model)은 특정 응용 분야만을 위해 설계되는 것이 아니라, 하나의 사전 학습 모델(Pretrained Model)이 다양한 작업을 지원할 수 있다는 점에서 인공지능(Artificial Intelligence)의 중요한 패러다임 전환을 나타낸다. 기반 모델의 발전은 작업 특화 신경망(Task-specific Neural Network)에서 다양한 데이터세트로 학습된 대규모 범용 시스템(General-purpose System)으로 이동해 왔다. 이러한 전환은 언어, 시각, 오디오, 과학 연구 및 기타 분야에 적용할 수 있는 재사용 가능한 지능 계층(Intelligence Layer)을 확립하였다.

초기의 기반 모델은 주로 트랜스포머 아키텍처(Transformer Architecture)와 대규모 자기지도 학습(Self-supervised Learning)을 기반으로 개발되었다. BERT와 GPT 같은 모델은 방대한 데이터세트에서 범용 표현(General Representation)을 학습함으로써 하위 작업(Downstream Task)으로 전이할 수 있는 능력을 확보할 수 있음을 입증하였다. 개발자는 모든 응용 분야에 대해 별도의 모델을 학습시키는 대신 사전 학습 모델을 활용하고, 미세 조정(Fine-tuning), 프롬프팅(Prompting) 또는 추가적인 학습 목표(Learning Objective)를 통해 모델을 적응시킬 수 있게 되었다.

기반 모델의 발전은 규모 확장 법칙(Scaling Laws)의 영향을 크게 받아 왔다. 모델 매개변수(Model Parameter), 학습 데이터(Training Data), 연산 자원(Computational Resource)을 증가시키면 성능을 향상시킬 수 있지만, 이러한 관계는 각 자원의 균형을 어떻게 유지하는지에 따라 달라진다. 현대적인 모델 개발에서는 단순히 매개변수의 수를 최대화하기보다 데이터 품질(Data Quality), 학습 효율성(Training Efficiency), 추론 비용(Inference Cost), 모델 아키텍처(Model Architecture)를 종합적으로 고려한다. 이에 따라 개발의 중심은 모델 크기 자체에서 전체적인 능력과 효율성으로 이동하고 있다.

또 다른 중요한 발전은 텍스트 전용 모델(Text-only Model)에서 다중 모달 기반 모델(Multimodal Foundation Model)로의 전환이다. 이러한 시스템은 텍스트, 이미지, 오디오, 비디오를 포함한 여러 양식(Modality)의 정보를 처리하고 생성한다. 공유 표현(Shared Representation)을 통해 모델은 시각적 관측(Visual Observation)을 언어적 개념(Linguistic Concept) 및 다른 형태의 정보와 연결할 수 있다. 이러한 발전은 복잡한 환경을 더욱 종합적으로 이해하고 인간과 인공지능 시스템 사이에서 보다 자연스러운 상호작용(Human-AI Interaction)을 구현할 수 있는 기회를 제공한다.

아키텍처 혁신(Architectural Innovation)은 기반 모델의 구성 방식도 변화시키고 있다. 전문가 혼합(Mixture of Experts, MoE) 아키텍처는 개별 입력에 대해 선택된 전문가 신경망(Expert Network)만을 활성화함으로써 추론 과정에서 모든 매개변수를 활성화하지 않고도 전체 매개변수 용량을 증가시킬 수 있다. 이외에도 상태 공간 모델(State-space Model), 혼합형 아키텍처(Hybrid Architecture), 희소 어텐션(Sparse Attention), 대안적인 연산 구조(Computational Structure) 등이 연구되고 있다. 이러한 발전은 메모리 요구량(Memory Requirement)과 연산 오버헤드(Computational Overhead)를 줄이면서 확장성(Scalability)을 향상시키는 것을 목표로 한다.

추론 능력(Reasoning Capability)은 기반 모델 발전의 또 다른 주요 방향으로 자리 잡고 있다. 초기 시스템은 주로 유창한 언어 생성(Language Generation)과 패턴 인식(Pattern Recognition)에 중점을 두었지만, 새로운 접근 방식은 다단계 문제 해결(Multi-step Problem Solving), 수학적 추론(Mathematical Reasoning), 코드 생성(Code Generation), 구조화된 의사결정(Structured Decision-making)을 점차 통합하고 있다. 추론 시점 연산(Test-time Computation)은 모델이 가능한 해결책을 평가하는 데 추가적인 연산 자원을 사용할 수 있도록 한다. 그러나 더 긴 추론 과정이 반드시 정확성이나 신뢰할 수 있는 이해를 보장하는 것은 아니다.

학습 과정(Training Process) 역시 더욱 정교해지고 있다. 대규모 사전 학습(Large-scale Pretraining)은 범용 지식을 제공하며, 지도 미세 조정(Supervised Fine-tuning)과 선호도 최적화(Preference Optimization)는 지시 이행(Instruction Following) 능력과 상호작용 품질을 향상시킨다. 합성 데이터 생성(Synthetic Data Generation)과 교육과정 기반 학습(Curriculum-based Training)은 특화된 능력을 개선할 수 있는 추가적인 기회를 제공한다. 미래의 기반 모델은 다양한 작업에서 더욱 강력한 일반화(Generalization) 능력을 확보하기 위해 여러 학습 목표, 신중하게 선별된 데이터세트, 지속적인 평가(Continuous Evaluation)를 점차 결합하게 될 것이다.

기반 모델의 복잡성이 증가함에 따라 효율성(Efficiency)은 필수적인 요소가 되었다. 양자화(Quantization), 지식 증류(Knowledge Distillation), 매개변수 효율적 미세 조정(Parameter-efficient Fine-tuning, PEFT), 가지치기(Pruning), 최적화된 추론 엔진(Optimized Inference Engine)은 더 적은 연산 자원으로 강력한 모델을 배포할 수 있도록 한다. 소형 모델(Small Model)은 로컬 컴퓨터, 모바일 장치, 엣지 하드웨어(Edge Hardware)에서 작동할 수 있으며, 대형 모델(Large Model)은 중앙 집중형 인프라(Centralized Infrastructure)를 통해 제공될 수 있다. 이는 지연 시간(Latency), 정확도(Accuracy), 개인정보 보호(Privacy), 운영 비용(Operational Cost)에 따라 모델을 선택할 수 있는 유연한 생태계를 형성한다.

기반 모델 생태계(Foundation Model Ecosystem)는 공개 가중치 모델(Open-weight Model)과 독점 모델(Proprietary Model)의 공존을 통해서도 발전하고 있다. 독점 시스템은 일반적으로 통합 인프라(Integrated Infrastructure), 관리형 서비스(Managed Service), 고급 기능을 제공하는 반면, 공개 가중치 모델은 실험, 사용자 정의(Customization), 독립적인 배포(Independent Deployment)를 촉진한다. 조직은 기술적 요구사항(Technical Requirement), 보안 정책(Security Policy), 경제적 제약(Economic Constraint)에 따라 적합한 모델을 선택할 수 있다. 이러한 다양성은 기술 혁신을 가속화하고 고도화된 인공지능 기술에 대한 접근성을 확대할 가능성이 높다.

기반 모델이 활용 가능한 고품질 학습 데이터의 한계에 접근함에 따라 데이터 품질(Data Quality)과 지식 신뢰성(Knowledge Reliability)은 더욱 중요해질 것이다. 신뢰할 수 없거나 재귀적으로 생성된 정보를 반복적으로 학습하면 오류가 발생하고 모델의 다양성(Model Diversity)이 감소할 수 있다. 따라서 미래의 모델 개발에는 더욱 발전된 데이터 선별(Data Curation), 데이터 출처 추적(Data Provenance Tracking), 합성 데이터 검증(Synthetic Data Validation), 평가 방법론(Evaluation Methodology)이 요구된다. 사전 학습된 지식(Pretrained Knowledge)과 외부 정보원(External Information Source)을 결합하는 방식은 사실적 정확성(Factual Accuracy)을 향상시키고 시스템을 최신 상태로 유지하는 데 계속해서 중요한 역할을 할 것이다.

신뢰성(Reliability), 안전성(Safety), 정렬(Alignment)은 차세대 기반 모델의 설계에 점점 더 큰 영향을 미칠 것이다. 모델의 능력이 향상되면서 환각(Hallucination), 편향(Bias), 개인정보 보호(Privacy), 보안(Security), 의도하지 않은 행동(Unintended Behavior)과 관련된 추가적인 문제가 발생한다. 따라서 학습 방식의 개선은 체계적인 평가(Systematic Evaluation), 레드팀 테스트(Red Teaming), 모니터링(Monitoring), 안전장치(Safeguard)와 함께 이루어져야 한다. 성공적인 기반 모델은 우수한 벤치마크 성능(Benchmark Performance)을 입증하는 것뿐만 아니라 실제 운영 환경(Real-world Operating Environment)에서도 예측 가능한 방식으로 동작해야 한다.

미래의 기반 모델은 더욱 범용적이고 적응적이며 효율적인 시스템으로 발전하고, 외부 도구(External Tool) 및 정보 환경(Information Environment)과 더욱 긴밀하게 통합될 가능성이 높다. 이러한 모델은 독립적인 예측 엔진(Standalone Prediction Engine)으로만 작동하는 것이 아니라 소프트웨어, 과학 연구, 산업 및 물리적 시스템(Physical System) 전반의 응용 분야를 지원하는 공유 지능 능력(Shared Intelligence Capability)을 제공하게 될 것이다. 기반 모델의 발전은 더욱 자율적인 인공지능 시스템(Autonomous AI System)의 구현과 장기적인 범용 인공지능(Artificial General Intelligence, AGI)의 실현을 추구하기 위한 중요한 기술적 토대(Technological Foundation)를 확립할 것이다.

## 25.01 Agentic Workflows

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

에이전트형 워크플로(Agentic Workflow)는 생성형 인공지능(Generative AI)이 수동적인 콘텐츠 생성(Content Generation)에서 목표 지향적 작업 실행(Goal-oriented Task Execution)으로 발전하는 과정을 나타낸다. 기존의 생성형 인공지능 시스템은 주로 개별 사용자 요청에 응답하지만, 에이전트형 시스템(Agentic System)은 목표를 해석하고, 계획을 수립하며, 행동을 실행하고, 중간 결과를 평가할 수 있다. 이러한 전환은 인공지능이 여러 단계의 추론(Reasoning)과 외부 환경(External Environment)과의 상호작용을 요구하는 복잡한 운영 프로세스(Operational Process)에 참여할 수 있도록 한다.

에이전트형 워크플로의 기본 아키텍처(Fundamental Architecture)는 기반 모델(Foundation Model), 계획 수립 메커니즘(Planning Mechanism), 메모리 시스템(Memory System), 외부 도구(External Tool), 실행 제어기(Execution Controller)로 구성된다. 기반 모델은 지시사항을 해석하고 후보 행동(Candidate Action)을 생성하며, 계획 수립 메커니즘은 복잡한 목표를 관리 가능한 작업으로 분해한다. 메모리는 여러 실행 단계에서 관련 정보를 유지하며, 외부 도구는 에이전트가 디지털 서비스(Digital Service), 데이터베이스(Database), 연산 환경(Computational Environment)과 상호작용할 수 있도록 한다.

작업 분해(Task Decomposition)는 에이전트형 워크플로의 핵심 능력이다. 인공지능 에이전트(AI Agent)가 복잡한 목표를 전달받으면 필요한 하위 작업(Subtask)을 식별하고, 작업 간의 의존성(Dependency)을 파악하며, 적절한 실행 순서(Execution Sequence)를 수립한다. 일부 작업은 독립적으로 수행할 수 있지만, 다른 작업은 이전 단계에서 생성된 정보를 필요로 한다. 효과적인 작업 분해는 운영 복잡성(Operational Complexity)을 감소시키고, 시스템이 각 작업의 요구사항에 따라 연산 자원(Computational Resource)을 할당할 수 있도록 한다.

사전에 정의된 실행 순서를 따르는 기존의 자동화 시스템(Automation System)과 달리, 에이전트형 워크플로는 변화하는 조건에 따라 행동을 동적으로 조정할 수 있다. 새로운 정보가 제공되거나 외부 서비스(External Service)에 장애가 발생하거나 중간 결과(Intermediate Result)가 예상된 요구사항을 충족하지 못할 경우, 에이전트는 기존 계획을 수정할 수 있다. 이러한 적응성(Adaptability)은 운영 조건(Operational Condition)을 사전에 완전하게 정의할 수 없는 환경에서 에이전트형 워크플로가 특히 높은 가치를 제공하도록 한다.

추론 및 계획 수립 메커니즘(Reasoning and Planning Mechanism)은 에이전트가 적절한 행동을 선택하는 방식을 결정한다. 고도화된 시스템은 실행 가능한 해결책을 식별하기 위해 언어 기반 추론(Language-based Reasoning), 구조화된 탐색(Structured Search), 제약조건 충족(Constraint Satisfaction), 반복적 평가(Iterative Evaluation)를 결합할 수 있다. 추가적인 추론 시점 연산(Inference-time Computation)은 복잡한 작업의 의사결정 품질(Decision Quality)을 향상시킬 수 있지만, 지연 시간(Latency)과 운영 비용(Operational Cost)도 증가시킨다. 미래의 에이전트형 시스템은 추론 깊이(Reasoning Depth), 실행 효율성(Execution Efficiency), 신뢰성(Reliability) 사이의 균형을 확보해야 한다.

도구 통합(Tool Integration)은 에이전트형 워크플로의 능력을 기반 모델 내부에 포함된 지식과 기능의 범위를 넘어 확장한다. 응용 프로그래밍 인터페이스(Application Programming Interface, API)를 통해 에이전트는 문서를 검색하고, 소프트웨어를 실행하며, 데이터베이스에 질의하고, 계산을 수행하며, 기업용 응용 프로그램(Enterprise Application)과 상호작용할 수 있다. 구조화된 도구 정의(Structured Tool Definition)는 에이전트가 유효한 함수 호출(Function Call)을 생성할 수 있도록 하며, 실행 제어기는 매개변수를 검증하고, 접근 권한(Permission)을 관리하며, 후속 행동을 수행하기 전에 반환된 정보를 처리한다.

메모리 관리(Memory Management)는 에이전트형 워크플로가 장기간의 운영 과정에서 연속성(Continuity)을 유지할 수 있도록 한다. 단기 메모리(Short-term Memory)는 현재의 실행 문맥(Execution Context)을 보존하며, 장기 메모리(Long-term Memory)는 관련 지식, 이전 실행 결과, 지속적으로 유지해야 하는 작업 정보를 저장한다. 외부 메모리 시스템(External Memory System)은 벡터 데이터베이스(Vector Database), 구조화된 데이터베이스(Structured Database), 지식 그래프(Knowledge Graph)를 포함할 수 있다. 효과적인 메모리 관리를 위해서는 정보 검색(Information Retrieval), 검증(Validation), 갱신(Updating), 오래된 지식의 제거를 위한 메커니즘이 필요하다.

다중 에이전트 워크플로(Multi-agent Workflow)는 전문화된 에이전트 사이에 책임을 분산함으로써 개별 에이전트의 능력을 확장한다. 서로 다른 에이전트는 연구, 계획 수립, 소프트웨어 개발, 검증(Verification), 운영 모니터링(Operational Monitoring)을 수행할 수 있다. 오케스트레이션 계층(Orchestration Layer)은 에이전트 간 통신을 조율하고, 작업 의존성을 관리하며, 상충하는 결과를 해결한다. 전문화(Specialization)는 확장성(Scalability)과 작업 포괄 범위(Task Coverage)를 향상시킬 수 있지만, 다중 에이전트 시스템(Multi-agent System)은 추가적인 통신 비용(Communication Cost)과 조정상의 복잡성을 발생시킨다.

피드백 메커니즘(Feedback Mechanism)은 자율 실행(Autonomous Execution)의 신뢰성을 향상시키는 데 필수적이다. 에이전트는 실제 실행 결과와 예상 결과를 비교하고, 불일치(Discrepancy)를 식별하며, 시정 조치(Corrective Action)가 필요한지를 판단해야 한다. 검증 메커니즘(Verification Mechanism)은 결정론적 규칙(Deterministic Rule), 독립적인 평가 모델(Independent Evaluation Model), 자동화된 테스트(Automated Test), 인간 검토(Human Review)를 포함할 수 있다. 이러한 메커니즘은 단순한 행동 순서를 운영 장애(Operational Failure)를 감지하고 대응할 수 있는 폐루프 워크플로(Closed-loop Workflow)로 전환한다.

인간 감독(Human Oversight)은 고도화된 에이전트형 워크플로의 중요한 구성요소로 남아 있다. 적절한 자율성 수준(Level of Autonomy)은 운영 위험(Operational Risk), 작업 복잡성(Task Complexity), 규제 요구사항(Regulatory Requirement), 잘못된 행동으로 발생할 수 있는 결과에 따라 결정된다. 저위험 활동(Low-risk Activity)은 자동으로 실행될 수 있지만, 재정적으로 중요한 행동, 안전 필수 행동(Safety-critical Action), 되돌릴 수 없는 행동(Irreversible Action)은 명시적인 인간 승인(Human Authorization)을 요구할 수 있다. 명확하게 정의된 권한 경계(Authority Boundary)는 의도하지 않은 행동을 방지하고 조직의 책임성(Organizational Accountability)을 유지하는 데 기여한다.

기업 환경에서 에이전트형 워크플로를 도입하려면 기존의 비즈니스 프로세스(Business Process), 정보 시스템(Information System), 보안 인프라(Security Infrastructure)와의 통합이 필요하다. 조직은 신원 관리(Identity Management), 역할 기반 접근 제어(Role-based Access Control, RBAC), 실행 정책(Execution Policy), 감사 추적 기록(Audit Trail), 운영 모니터링 체계를 구축해야 한다. 중단된 작업을 불필요하게 반복하지 않고 복구할 수 있도록 워크플로 상태(Workflow State)도 보존해야 한다. 이러한 능력은 에이전트형 시스템이 기업 인프라(Enterprise Infrastructure)에서 관리 가능한 구성요소로 작동할 수 있도록 한다.

에이전트형 워크플로의 평가(Evaluation)는 기존의 언어 모델 벤치마크(Language Model Benchmark)를 넘어서는 범위에서 이루어져야 한다. 성능은 작업 완료율(Task Completion Rate), 실행 정확도(Execution Accuracy), 자원 소비량(Resource Consumption), 도구 신뢰성(Tool Reliability), 복구 능력(Recovery Capability), 운영 제약조건(Operational Constraint)의 준수 여부를 통해 측정되어야 한다. 설득력 있는 설명을 생성하더라도 할당된 목표를 완료하지 못하는 에이전트는 운영상 신뢰할 수 있는 시스템으로 간주할 수 없다. 따라서 평가는 실제와 유사한 실행 환경(Execution Environment)에서 측정 가능한 결과(Measurable Outcome)에 중점을 두어야 한다.

미래의 에이전트형 워크플로는 다중 모달 기반 모델(Multimodal Foundation Model), 세계 모델(World Model), 예측 능력(Predictive Capability)을 통합할 가능성이 높다. 이러한 기술은 에이전트가 복잡한 환경을 해석하고, 대안적 행동(Alternative Action)의 결과를 예측하며, 디지털 운영(Digital Operation)과 물리적 운영(Physical Operation)을 조율할 수 있도록 할 것이다. 로봇공학(Robotics)과 산업 응용 분야(Industrial Application)에서 에이전트형 워크플로는 독립적인 안전 메커니즘(Safety Mechanism)과 실시간 제어 메커니즘(Real-time Control Mechanism)의 통제를 유지하면서 검사(Inspection), 유지보수(Maintenance), 물류(Logistics), 생산 계획(Production Planning)을 지원할 수 있다.

에이전트형 워크플로의 장기적인 발전은 사용자가 세부적인 실행 절차(Execution Procedure) 대신 원하는 결과(Desired Outcome)를 지정하는 새로운 연산 패러다임(Computational Paradigm)을 확립할 수 있다. 인공지능 시스템은 적응형 오케스트레이션(Adaptive Orchestration)을 통해 전문화된 모델(Specialized Model), 외부 서비스, 연산 자원, 인간의 전문 지식(Human Expertise)을 조율할 수 있을 것이다. 그러나 신뢰할 수 있는 자율성(Reliable Autonomy)은 추론, 검증, 보안, 거버넌스(Governance)의 발전에 의존한다. 따라서 에이전트형 워크플로는 생성형 인공지능, 인공지능 운영체제(AI Operating System), 그리고 범용 기계 지능(General-purpose Machine Intelligence)의 실현을 향한 보다 광범위한 연구를 연결하는 중요한 기술적 가교(Technological Bridge)를 나타낸다.

## 25.02 World Models

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

세계 모델(World Model)은 시스템이 환경에 대한 내부 표현(Internal Representation)을 학습하고, 해당 환경이 시간에 따라 어떻게 변화할 수 있는지를 예측하도록 한다는 점에서 생성형 인공지능(Generative AI)의 중요한 발전 방향을 나타낸다. 학습된 통계적 패턴(Statistical Pattern)을 기반으로 콘텐츠를 생성하는 데 주력하는 기존 생성 모델(Generative Model)과 달리, 세계 모델은 관측(Observation), 환경 상태(Environmental State), 행동(Action), 미래 결과(Future Outcome) 사이의 관계를 강조한다. 이러한 모델은 예측 지능(Predictive Intelligence)의 기반을 제공한다.

세계 모델의 기본 개념은 외부 환경(External Environment)에 대한 연산적 표현(Computational Representation)을 구축하는 것이다. 이러한 표현은 현실 세계의 모든 물리적 또는 의미적 세부사항을 반드시 재현할 필요는 없다. 대신 예측(Prediction), 추론(Reasoning), 의사결정(Decision-making)에 필요한 정보를 포착한다. 세계 모델은 환경 동역학(Environmental Dynamics)을 학습함으로써 다양한 조건에서 현재 상태가 어떻게 변화할 수 있는지, 특정 행동이 후속 상태(Subsequent State)에 어떠한 영향을 미칠 수 있는지를 추정할 수 있다.

일반적인 학습 기반 세계 모델(Learned World Model)은 표현 학습(Representation Learning), 상태 전이 예측(State Transition Prediction), 관측 생성(Observation Generation)을 위한 메커니즘으로 구성된다. 인코더(Encoder)는 고차원 관측(High-dimensional Observation)을 압축된 잠재 표현(Latent Representation)으로 변환하며, 동역학 모델(Dynamics Model)은 이러한 표현이 시간에 따라 어떻게 변화하는지를 예측한다. 디코더(Decoder)는 관측을 재구성하거나 예측된 환경 정보를 생성할 수 있다. 추가적인 구성요소는 보상(Reward), 종료 조건(Termination Condition), 미래 예측과 관련된 불확실성(Uncertainty)을 추정할 수 있다.

잠재 공간 모델링(Latent Space Modeling)은 세계 모델 아키텍처(World Model Architecture)에서 특히 중요한 역할을 수행한다. 실제 환경(Real-world Environment)은 방대한 양의 정보를 포함하고 있으며, 이 중 상당 부분은 특정 목표와 관련이 없을 수 있다. 잠재 표현은 예측과 계획 수립(Planning)에 필요한 정보를 보존하면서 관측 데이터를 연산적으로 관리 가능한 구조로 압축한다. 효과적인 표현 학습은 과도한 연산 복잡성(Computational Complexity)을 발생시키지 않으면서 의미 있는 환경 속성(Environmental Property)을 유지해야 한다.

예측 학습(Predictive Learning)은 세계 모델을 많은 기존 생성 시스템(Generative System)과 구별하는 특징이다. 세계 모델은 기존 관측의 분포(Distribution)만을 학습하는 것이 아니라 시간적 의존성(Temporal Dependency)과 환경 동역학을 포착하고자 한다. 이전 정보와 후보 행동(Candidate Action)을 기반으로 미래 관측(Future Observation) 또는 잠재 상태(Latent State)를 예측할 수 있다. 이러한 예측은 인공지능 시스템이 실제 환경에서 모든 행동을 직접 수행하지 않고도 잠재적인 결과(Potential Outcome)를 평가할 수 있도록 한다.

행동 조건부 예측(Action-conditioned Prediction)은 자율 시스템(Autonomous System)에서 특히 중요하다. 세계 모델은 독립적으로 발생하는 환경 변화와 에이전트(Agent)의 행동으로 인해 발생하는 변화를 구별해야 한다. 예측 과정에 행동 정보(Action Information)를 통합함으로써 모델은 대안적인 미래 궤적(Alternative Future Trajectory)을 추정할 수 있다. 그러나 정확한 통계적 예측(Statistical Prediction)이 자동으로 인과적 이해(Causal Understanding)를 확립하는 것은 아니며, 특히 학습 데이터에 제한적인 상호작용이나 편향된 관측(Biased Observation)이 포함된 경우에는 더욱 그러하다.

세계 모델은 모델 기반 강화학습(Model-based Reinforcement Learning)과 밀접하게 연관되어 있다. 에이전트는 환경과의 직접적인 상호작용(Direct Environmental Interaction)에만 의존하는 대신 학습된 동역학 모델(Learned Dynamics Model)을 활용하여 가능한 경험을 시뮬레이션하고 의사결정 정책(Decision-making Policy)을 개선할 수 있다. Dreamer와 같은 아키텍처는 잠재 공간에서 생성된 상상 궤적(Imagined Trajectory)이 정책 학습(Policy Learning)을 어떻게 지원할 수 있는지를 보여준다. 이러한 접근 방식은 표본 효율성(Sample Efficiency)을 향상시키고 비용이 많이 들거나 잠재적으로 위험한 실제 환경 실험(Real-world Experimentation)에 대한 의존성을 감소시킬 수 있다.

대규모 언어 모델(Large Language Model, LLM)과 세계 모델 사이의 관계는 점점 더 중요해지고 있다. 언어 모델은 대규모 사전 학습(Large-scale Pretraining)을 통해 광범위한 의미적 지식(Semantic Knowledge)과 문맥적 지식(Contextual Knowledge)을 획득하지만, 이러한 지식이 반드시 물리적 동역학(Physical Dynamics)에 대한 정확한 표현을 제공하는 것은 아니다. 언어적 추론(Linguistic Reasoning)과 예측형 환경 모델(Predictive Environmental Model)을 결합하면 시스템이 추상적인 지시사항(Abstract Instruction)을 현실적인 결과, 공간적 관계(Spatial Relationship), 시간적 제약조건(Temporal Constraint)과 연결할 수 있게 될 것이다.

다중 모달 기반 모델(Multimodal Foundation Model)은 세계 모델의 발전을 위한 추가적인 기회를 제공한다. 이러한 시스템은 텍스트, 이미지, 비디오, 오디오, 센서 측정값(Sensor Measurement)을 통합함으로써 복잡한 환경에 대한 더욱 풍부한 표현을 학습할 수 있다. 비디오 기반 학습(Video-based Learning)은 연속적인 관측(Sequential Observation)이 움직임(Motion), 객체 간 상호작용(Object Interaction), 시간적 변화(Temporal Change)에 관한 정보를 포함하고 있다는 점에서 특히 가치가 높다. 그러나 시각적으로 설득력 있는 예측이 반드시 물리적 일관성(Physical Consistency)이나 신뢰할 수 있는 행동 조건부 추론(Action-conditioned Reasoning)을 입증하는 것은 아니다.

내부 시뮬레이션(Internal Simulation)을 통한 계획 수립은 세계 모델의 가장 유망한 응용 분야 중 하나이다. 지능형 에이전트(Intelligent Agent)는 후보 행동 시퀀스(Candidate Action Sequence)를 생성하고, 그 결과를 예측하며, 적절한 전략을 선택하기 전에 예상 결과(Expected Outcome)를 평가할 수 있다. 이러한 과정은 모델 예측 제어(Model Predictive Control, MPC) 및 기타 기존 계획 수립 방법(Planning Method)과 유사하다. 그 효과는 예측 정확도(Prediction Accuracy), 계획 시간 범위(Planning Horizon), 연산 효율성(Computational Efficiency), 새로운 관측을 활용한 오류 수정 능력(Error Correction Capability)에 따라 달라진다.

학습된 세계 모델이 모든 환경 조건을 완벽하게 표현할 수는 없기 때문에 불확실성 추정(Uncertainty Estimation)은 필수적이다. 특히 시스템이 익숙하지 않은 상황에 직면할 경우 장기 시뮬레이션(Long-horizon Simulation) 과정에서 예측 오류(Prediction Error)가 누적될 수 있다. 확률적 동역학 모델(Probabilistic Dynamics Model), 앙상블 기법(Ensemble Method), 불확실성 인식 계획 수립(Uncertainty-aware Planning)은 신뢰하기 어려운 예측을 식별하는 데 도움을 줄 수 있다. 자율 시스템은 이러한 정보를 활용하여 위험한 행동을 제한하고, 추가적인 관측을 요청하거나, 대안적인 제어 전략(Alternative Control Strategy)을 활성화해야 한다.

세계 모델은 로봇공학(Robotics), 자율주행 차량(Autonomous Vehicle), 산업 자동화(Industrial Automation), 과학적 발견(Scientific Discovery) 분야에서 상당한 잠재력을 가지고 있다. 로봇 시스템(Robotic System)은 예측 표현(Predictive Representation)을 활용하여 객체의 움직임을 예측하고, 주행 전략(Navigation Strategy)을 평가하거나, 물체 조작(Manipulation)의 결과를 추정할 수 있다. 산업 시스템(Industrial System)은 장비의 동작과 운영상의 변화를 예측할 수 있다. 그러나 학습된 예측은 독립적인 안전 메커니즘(Independent Safety Mechanism), 물리적 제약조건(Physical Constraint), 실시간 제어 요구사항(Real-time Control Requirement)의 적용을 받아야 한다.

신뢰할 수 있는 세계 모델을 개발하려면 학습 데이터(Training Data), 환경 다양성(Environmental Diversity), 연산 아키텍처(Computational Architecture), 평가 방법론(Evaluation Methodology)의 개선이 필요하다. 수동적 관측 데이터세트(Passive Observational Dataset)만으로는 익숙하지 않은 행동의 결과를 학습하기에 충분하지 않을 수 있다. 상호작용 경험(Interactive Experience), 시뮬레이션(Simulation), 물리적 실험(Physical Experiment), 신중하게 검증된 합성 데이터(Synthetic Data)는 상호 보완적인 학습 기회를 제공할 수 있다. 평가는 예측 정확도, 물리적 일관성, 일반화(Generalization), 계획 수립 효과성(Planning Effectiveness)을 측정해야 한다.

미래의 세계 모델은 생성형 인공지능, 에이전트형 워크플로(Agentic Workflow), 체화 지능(Embodied Intelligence)을 연결하는 재사용 가능한 예측 지능 구성요소(Predictive Intelligence Component)로 발전할 수 있다. 이러한 시스템은 단순히 현실에 대한 그럴듯한 설명을 생성하는 것을 넘어 가능한 미래 상태(Future State)와 대안적인 의사결정(Alternative Decision)의 결과에 대한 구조화된 추론(Structured Reasoning)을 지원할 수 있을 것이다. 세계 모델만으로 범용 인공지능(Artificial General Intelligence, AGI)의 실현을 보장할 수는 없지만, 메모리(Memory), 추론, 계획 수립, 학습(Learning)과의 통합은 더욱 적응적이고 자율적인 지능형 시스템(Autonomous Intelligent System)을 구현하기 위한 중요한 기반을 제공할 수 있다.

## 25.03 Personalized AI

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

개인화 인공지능(Personalized AI)은 생성형 인공지능(Generative AI)이 범용 시스템(General-purpose System)에서 개별 사용자, 조직 및 운영 환경에 맞춤화된 적응형 지능(Adaptive Intelligence)으로 발전하는 과정을 나타낸다. 기존의 기반 모델(Foundation Model)은 광범위하게 적용할 수 있는 능력을 제공하지만, 개인화 인공지능은 사용자 특화 지식(User-specific Knowledge), 선호도(Preference), 목표(Objective), 문맥 정보(Contextual Information)를 통합한다. 이러한 접근 방식은 인공지능 시스템이 더욱 관련성 높고 일관되며 효과적인 지원을 제공할 수 있도록 한다.

개인화 인공지능의 기본 원리는 문맥적 적응(Contextual Adaptation)이다. 개인화 시스템(Personalized System)은 사전 학습(Pretraining) 과정에서 획득한 범용 지식(General Knowledge)에만 의존하여 응답을 생성하는 대신 사용자의 배경, 현재 활동, 의사소통 선호도(Communication Preference), 장기적인 목표(Long-term Objective)에 관한 정보를 통합한다. 이러한 문맥 인식(Contextual Awareness)은 동일한 기반 모델이 개인별 요구사항과 상황에 따라 서로 다른 형태의 지원을 제공할 수 있도록 한다.

사용자 모델링(User Modeling)은 개인화 인공지능 아키텍처(Personalized AI Architecture)의 핵심 구성요소이다. 사용자 모델(User Model)은 전문 지식(Professional Expertise), 관심 분야(Interest), 행동 패턴(Behavioral Pattern), 학습 진행 상황(Learning Progress), 상호작용 이력(Interaction History)과 같은 관련 특성을 표현한다. 이러한 특성은 사용자가 명시적으로 제공하거나 승인된 상호작용(Authorized Interaction)을 통해 추론할 수 있다. 개인의 선호도, 책임 및 목표는 시간에 따라 변화할 수 있으므로 효과적인 사용자 모델링을 위해서는 지속적인 개선(Continuous Refinement)이 필요하다.

메모리 시스템(Memory System)은 지속적인 개인화(Persistent Personalization)를 위한 기술적 기반을 제공한다. 단기 메모리(Short-term Memory)는 현재 상호작용과 관련된 정보를 유지하며, 장기 메모리(Long-term Memory)는 여러 세션에 걸쳐 중요한 지식을 보존한다. 외부 메모리 아키텍처(External Memory Architecture)는 벡터 데이터베이스(Vector Database), 구조화된 데이터베이스(Structured Database), 지식 그래프(Knowledge Graph)를 결합할 수 있다. 이러한 메커니즘은 사용자가 동일한 정보를 반복적으로 제공하지 않고도 개인화 인공지능 시스템이 연속성(Continuity)을 유지할 수 있도록 한다.

검색 증강 생성(Retrieval-Augmented Generation, RAG)은 개인화된 지식(Personalized Knowledge)을 기반 모델에 통합하기 위한 효율적인 메커니즘을 제공한다. 새로운 정보가 제공될 때마다 모델 매개변수(Model Parameter)를 수정하는 대신 시스템은 추론(Inference) 과정에서 관련 개인 문서(Personal Document), 과거 상호작용(Historical Interaction), 문맥 기록(Contextual Record)을 검색한다. 이러한 접근 방식은 기반 모델의 범용 능력(General Capability)을 유지하고 연산 요구량(Computational Requirement)을 감소시키면서 동적인 지식 갱신(Dynamic Knowledge Update)을 지원한다.

미세 조정(Fine-tuning)은 지속적인 행동 적응(Persistent Behavioral Adaptation)이 필요한 경우 개인화를 구현하기 위한 또 다른 메커니즘을 제공한다. 저순위 적응(Low-Rank Adaptation, LoRA)을 포함한 매개변수 효율적 미세 조정(Parameter-efficient Fine-tuning, PEFT) 기법은 전체 기반 모델을 다시 학습하지 않고도 개발자가 모델 행동의 특정 측면을 수정할 수 있도록 한다. 특화 어댑터(Specialized Adapter)는 공유된 사전 학습 아키텍처(Shared Pretrained Architecture)를 유지하면서 전문 용어(Professional Terminology), 조직의 업무 절차(Organizational Procedure), 의사소통 방식(Communication Style), 도메인 특화 추론(Domain-specific Reasoning)을 지원할 수 있다.

개인화는 텍스트 기반 상호작용(Textual Interaction)을 넘어 다중 모달 환경(Multimodal Environment)으로 점차 확장되고 있다. 다중 모달 인공지능 시스템(Multimodal AI System)은 이미지, 오디오, 비디오, 문서 및 사용이 승인된 센서 측정값(Sensor Measurement)의 정보를 통합하여 더욱 풍부한 문맥 표현(Contextual Representation)을 구축할 수 있다. 개인화 비서(Personalized Assistant)는 음성 지시사항(Spoken Instruction)을 해석하고, 기술 문서(Technical Document)를 분석하며, 관련 환경 조건(Environmental Condition)을 인식할 수 있다. 이러한 능력은 다양한 장치와 응용 프로그램에서 상호작용 품질(Interaction Quality)을 향상시킬 수 있다.

에이전트형 능력(Agentic Capability)은 개인화 인공지능의 역할을 더욱 확장한다. 개인화 에이전트(Personalized Agent)는 단순히 질문에 응답하는 것을 넘어 장기 프로젝트(Long-term Project)를 지원하고, 워크플로(Workflow)를 조율하며, 접근이 승인된 정보원(Authorized Information Source)을 모니터링하고, 설정된 선호도에 따라 작업을 실행할 수 있다. 이러한 시스템은 지속적 메모리(Persistent Memory)를 계획 수립(Planning) 및 도구 통합(Tool Integration)과 결합함으로써 사전에 정의된 권한 경계(Authority Boundary)와 인간 승인 요구사항(Human Approval Requirement)을 준수하면서 지속적인 지원(Continuous Assistance)을 제공할 수 있다.

개인화는 잠재적으로 민감한 정보(Sensitive Information)에 대한 접근에 의존하기 때문에 개인정보 보호(Privacy Protection)는 기본적인 요구사항이다. 개인 데이터(Personal Data)는 명확하게 정의된 접근 권한(Permission)과 데이터 보존 정책(Retention Policy)에 따라 수집, 처리, 저장 및 검색되어야 한다. 암호화(Encryption), 접근 제어(Access Control), 데이터 최소화(Data Minimization), 사용자 제어형 메모리 관리(User-controlled Memory Management)는 필수적인 메커니즘이다. 개인화는 개인의 디지털 활동(Digital Activity)이나 사적 정보(Private Information)에 대한 무제한적인 접근을 요구해서는 안 된다.

로컬 및 엣지 인공지능 아키텍처(Local and Edge AI Architecture)는 개인정보 보호형 개인화(Privacy-preserving Personalization)를 위한 추가적인 기회를 제공한다. 소형 기반 모델(Small Foundation Model)은 개인용 컴퓨터, 스마트폰 또는 전용 엣지 장치(Edge Device)에서 선택된 추론 작업(Inference Task)을 직접 수행할 수 있다. 민감한 정보는 로컬 환경(Local Environment) 내부에 유지하면서 더 많은 연산 자원을 요구하는 작업은 사용이 승인된 원격 서비스(Remote Service)에 위임할 수 있다. 혼합형 배포(Hybrid Deployment)는 개인정보 보호, 지연 시간(Latency), 연산 용량(Computational Capacity), 운영 비용(Operational Cost) 사이의 균형을 확보한다.

개인화 인공지능은 과도한 행동 적응(Excessive Behavioral Adaptation)의 위험도 해결해야 한다. 기존 선호도를 지속적으로 강화하는 시스템은 정보 필터 버블(Information Filter Bubble)을 형성하고, 인지 편향(Cognitive Bias)을 증폭시키거나, 대안적인 관점(Alternative Perspective)에 대한 노출을 감소시킬 수 있다. 효과적인 개인화는 정당한 사용자 선호도(User Preference)와 사실적 정확성(Factual Correctness)을 구별해야 한다. 지능형 비서(Intelligent Assistant)는 상반되는 증거(Contradictory Evidence)를 제시하고, 오류를 식별하며, 불확실성(Uncertainty)을 전달할 수 있는 능력을 유지해야 한다.

교육 응용 분야(Educational Application)는 개인화 인공지능의 잠재적 가치를 보여준다. 적응형 학습 시스템(Adaptive Learning System)은 개인의 지식 수준(Knowledge Level)과 학습 진행 상황에 따라 설명, 연습 문제 및 교육 순서(Instructional Sequence)를 조정할 수 있다. 개인화 인공지능은 개념적 이해의 부족(Conceptual Gap)을 식별하고 적절한 피드백(Feedback)을 제공함으로써 더욱 효과적인 학습 경험(Learning Experience)을 지원할 수 있다. 그러나 교육적 적응(Educational Adaptation)은 자동화된 지원(Automated Assistance)에 대한 과도한 의존성을 형성하기보다 독립적인 추론(Independent Reasoning)을 장려해야 한다.

기업 개인화(Enterprise Personalization)는 이러한 원리를 조직 환경(Organizational Environment)으로 확장한다. 인공지능 시스템은 부서별 지식(Departmental Knowledge), 직원의 책임(Employee Responsibility), 내부 문서(Internal Documentation), 실행이 승인된 비즈니스 프로세스(Business Process)를 통합할 수 있다. 역할 기반 개인화(Role-based Personalization)는 제한된 정보를 노출하지 않으면서 서로 다른 사용자가 관련 기능에 접근할 수 있도록 한다. 이러한 시스템에는 신뢰할 수 있는 신원 관리(Identity Management), 지식 거버넌스(Knowledge Governance), 권한 집행(Permission Enforcement), 기존 기업 인프라(Enterprise Infrastructure)와의 통합이 필요하다.

개인화 인공지능의 평가(Evaluation)는 기존의 모델 정확도(Model Accuracy)와 벤치마크 성능(Benchmark Performance)을 넘어서는 범위에서 이루어져야 한다. 관련 평가 지표(Evaluation Metric)에는 문맥 관련성(Contextual Relevance), 선호도 일관성(Preference Consistency), 메모리 정확도(Memory Accuracy), 작업 완료(Task Completion), 적응 효율성(Adaptation Efficiency), 개인정보 보호 준수(Privacy Compliance)가 포함된다. 또한 사용자 목표가 변화할 때에도 개인화가 효과적으로 유지되는지를 평가해야 한다. 잘못된 가정(Incorrect Assumption)과 오래된 메모리(Outdated Memory)는 사용자가 쉽게 접근할 수 있는 제어 기능(User Control)을 통해 탐지, 수정 및 제거할 수 있어야 한다.

미래의 개인화 인공지능 시스템은 여러 응용 프로그램에 걸쳐 지식, 의사소통, 학습 및 운영 활동(Operational Activity)을 조율하는 지속적 디지털 지능 환경(Persistent Digital Intelligence Environment)으로 발전할 수 있다. 이러한 발전은 기반 모델, 메모리 아키텍처(Memory Architecture), 에이전트형 워크플로(Agentic Workflow), 개인정보 보호형 연산(Privacy-preserving Computation)의 기술적 진보에 의존할 것이다. 궁극적인 목표는 제한 없는 행동 예측(Unrestricted Behavioral Prediction)이 아니라 개인의 자율성(Individual Autonomy)을 보존하면서 인간의 능력(Human Capability)을 강화하는 신뢰할 수 있고 적응적인 지원(Reliable and Adaptive Assistance)을 제공하는 것이다.

## 25.04 AI Operating Systems

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

인공지능 운영체제(AI Operating System)는 인공지능이 연산 자원(Computational Resource), 응용 프로그램(Application), 지식(Knowledge), 자율 워크플로(Autonomous Workflow)를 조율하는 핵심 구성요소가 되는 새로운 아키텍처 패러다임(Architectural Paradigm)을 나타낸다. 주로 하드웨어 자원(Hardware Resource)과 소프트웨어 프로세스(Software Process)를 관리하는 기존 운영체제(Conventional Operating System)와 달리, 인공지능 운영체제는 목표를 해석하고, 지능형 능력(Intelligent Capability)을 조직하며, 복잡한 작업의 실행을 조율하는 데 중점을 둔다.

인공지능 운영체제의 기본 개념은 기존 컴퓨팅 인프라(Computing Infrastructure) 상위에 통합 지능 오케스트레이션 계층(Unified Intelligence Orchestration Layer)을 구축하는 것이다. 이러한 계층은 기반 모델(Foundation Model), 메모리 시스템(Memory System), 외부 도구(External Tool), 응용 서비스(Application Service), 실행 환경(Execution Environment)을 연결한다. 기존 운영체제를 대체하는 것이 아니라 의미 기반 상호작용(Semantic Interaction), 적응형 계획 수립(Adaptive Planning), 목표 지향적 실행(Goal-oriented Execution)을 위한 메커니즘을 도입하여 기존 운영체제의 기능을 확장한다.

기반 모델은 인공지능 운영체제 내부에서 중요한 지능 엔진(Intelligence Engine)으로 작동한다. 기반 모델은 자연어 지시사항(Natural Language Instruction)을 해석하고, 문맥 정보(Contextual Information)를 분석하며, 실행 계획(Execution Plan)을 생성하고, 의사결정 프로세스(Decision-making Process)를 지원한다. 그러나 단일 기반 모델(Single Foundation Model)이 모든 운영 요구사항(Operational Requirement)을 충족하지 못할 수 있다. 인공지능 운영체제는 작업 복잡성(Task Complexity), 연산 요구량(Computational Requirement), 정확도(Accuracy), 응답 지연 시간(Response Latency)에 따라 여러 특화 모델(Specialized Model)을 조율할 수 있다.

의미 기반 인터페이스(Semantic Interface)는 인공지능 운영체제를 정의하는 주요 특징이다. 기존 컴퓨팅 환경(Computing Environment)에서는 사용자가 그래픽 인터페이스(Graphical Interface), 명령줄 지시사항(Command-line Instruction), 사전에 정의된 응용 프로그램 기능(Application Function)을 통해 상호작용해야 한다. 인공지능 운영체제는 사용자가 원하는 결과(Desired Outcome)를 설명할 수 있는 자연어 인터페이스(Natural Language Interface)와 다중 모달 인터페이스(Multimodal Interface)를 도입한다. 시스템은 이러한 목표를 구조화된 작업(Structured Task)으로 변환하고 실행에 필요한 자원을 식별한다.

에이전트 오케스트레이션(Agent Orchestration)은 지능형 워크플로(Intelligent Workflow)를 위한 실행 프레임워크(Execution Framework)를 제공한다. 인공지능 운영체제는 전문화된 에이전트(Specialized Agent)에 책임을 할당하고, 작업 의존성(Task Dependency)을 설정하며, 통신을 조율하고, 실행 진행 상황(Execution Progress)을 모니터링할 수 있다. 에이전트는 연구, 소프트웨어 개발(Software Development), 문서 분석(Document Analysis), 운영 계획(Operational Planning)을 수행할 수 있다. 중앙 집중형 또는 분산형 오케스트레이션 메커니즘(Centralized or Distributed Orchestration Mechanism)은 개별 활동이 전체 목표(Overall Objective)의 달성에 기여하도록 보장한다.

인공지능 운영체제의 메모리 관리(Memory Management)는 기존 컴퓨터의 메모리 할당(Memory Allocation) 범위를 넘어 확장된다. 지능형 시스템(Intelligent System)은 대화 문맥(Conversational Context), 지속적 지식(Persistent Knowledge), 사용자 선호도(User Preference), 작업 이력(Task History), 운영 상태(Operational State)를 유지하기 위한 메커니즘을 필요로 한다. 벡터 데이터베이스(Vector Database), 구조화된 저장소(Structured Storage), 지식 그래프(Knowledge Graph)는 이러한 요구사항을 지원할 수 있다. 메모리 거버넌스(Memory Governance)는 저장된 정보가 정확성, 관련성, 접근성을 유지하고 적절하게 보호되도록 보장한다.

자원 관리(Resource Management)는 인공지능 운영체제의 또 다른 필수 구성요소이다. 서로 다른 지능형 작업(Intelligent Task)은 각기 다른 수준의 연산 능력(Computational Power), 메모리 용량(Memory Capacity), 저장 공간(Storage), 네트워크 대역폭(Network Bandwidth)을 요구할 수 있다. 동적 자원 할당(Dynamic Resource Allocation)은 시스템이 적절한 모델, 하드웨어 가속기(Hardware Accelerator), 실행 환경을 선택할 수 있도록 한다. 이러한 능력은 클라우드 인프라(Cloud Infrastructure), 온프레미스 서버(On-premises Server), 분산형 엣지 장치(Distributed Edge Device)를 조율할 때 특히 중요해진다.

응용 프로그램 통합(Application Integration)은 인공지능 운영체제가 기존 디지털 환경(Digital Environment)과 상호작용할 수 있도록 한다. 응용 프로그래밍 인터페이스(Application Programming Interface, API), 함수 호출(Function Calling), 표준화된 도구 인터페이스(Standardized Tool Interface)를 통해 지능형 에이전트(Intelligent Agent)는 데이터베이스(Database), 기업용 응용 프로그램(Enterprise Application), 개발 환경(Development Environment), 외부 서비스(External Service)에 접근할 수 있다. 실행 관리 계층(Execution Management Layer)은 요청을 검증하고, 접근 권한(Access Permission)을 집행하며, 장애를 처리하고, 상호 연결된 시스템 전반에서 일관된 운영 상태(Consistent Operational State)를 유지한다.

워크플로 스케줄링(Workflow Scheduling)은 지능형 작업이 불확실한 실행 소요 시간(Execution Duration), 변화하는 의존성(Changing Dependency), 동적으로 생성되는 하위 작업(Dynamically Generated Subtask)을 포함할 수 있다는 점에서 기존 프로세스 스케줄링(Conventional Process Scheduling)과 다르다. 인공지능 운영체제는 어떤 활동을 순차적(Sequential), 동시적(Concurrent), 조건부(Conditional)로 실행해야 하는지를 결정해야 한다. 적응형 스케줄링 메커니즘(Adaptive Scheduling Mechanism)은 중간 결과(Intermediate Result), 자원 가용성(Resource Availability), 운영 우선순위(Operational Priority), 외부 이벤트(External Event)에 따라 실행 계획을 수정할 수 있다.

개인화(Personalization)는 인공지능 운영체제가 개별 사용자와 조직 환경(Organizational Environment)에 맞추어 행동을 조정할 수 있도록 한다. 지속적 메모리(Persistent Memory), 문맥 기반 검색(Contextual Retrieval), 특화 모델 구성(Specialized Model Configuration)은 시스템이 기존 선호도, 전문적 요구사항(Professional Requirement), 장기적인 목표(Long-term Objective)를 인식할 수 있도록 한다. 그러나 개인화는 투명성(Transparency)과 제어 가능성(Controllability)을 유지해야 하며, 사용자가 시스템 행동에 영향을 미치는 정보를 검토하고, 수정하거나, 제한할 수 있도록 보장해야 한다.

보안 및 권한 관리(Security and Permission Management)는 기본적인 아키텍처 요구사항(Architectural Requirement)이다. 인공지능 운영체제는 여러 응용 프로그램과 정보원(Information Source)에 걸쳐 행동을 조율할 수 있으므로 부적절한 접근이나 실행은 중대한 결과를 초래할 수 있다. 신원 관리(Identity Management), 최소 권한 승인(Least-privilege Authorization), 격리된 실행 환경(Isolated Execution Environment), 감사 로그 기록(Audit Logging), 인간 승인 메커니즘(Human Approval Mechanism)은 자율 운영(Autonomous Operation)을 위한 통제된 경계(Controlled Boundary)를 확립하는 데 기여한다.

신뢰성(Reliability)을 확보하기 위해서는 지능형 프로세스(Intelligent Process)와 그 실행 결과에 대한 지속적인 모니터링(Continuous Monitoring)이 필요하다. 인공지능 운영체제는 실패한 도구 호출(Failed Tool Call), 일관되지 않은 결과(Inconsistent Result), 환각으로 생성된 정보(Hallucinated Information), 자원 고갈(Resource Exhaustion), 운영 제약조건(Operational Constraint)의 위반을 감지해야 한다. 체크포인트 저장(Checkpointing), 재시도 정책(Retry Policy), 독립적인 검증(Independent Verification), 복구 메커니즘(Recovery Mechanism)은 실행 복원력(Execution Resilience)을 향상시킬 수 있다. 확률적 모델 출력(Probabilistic Model Output)을 본질적으로 신뢰할 수 있는 명령으로 간주할 수 없기 때문에 이러한 능력이 필요하다.

인공지능 운영체제와 물리적 시스템(Physical System)의 통합은 추가적인 아키텍처 요구사항을 발생시킨다. 로봇공학(Robotics), 자율주행 차량(Autonomous Vehicle), 산업 장비(Industrial Equipment)는 인지(Perception), 예측(Prediction), 계획 수립(Planning), 제어(Control) 사이의 조율을 필요로 한다. 인공지능 운영체제는 상위 수준 작업 관리(High-level Task Management)와 자원 오케스트레이션(Resource Orchestration)을 지원할 수 있으며, 전용 실시간 제어기(Dedicated Real-time Controller)와 독립적인 안전 메커니즘(Independent Safety Mechanism)은 시간 필수 운영(Time-critical Operation)과 안전 필수 운영(Safety-critical Operation)에 대한 책임을 계속 담당한다.

표준화(Standardization)와 상호운용성(Interoperability)은 미래 인공지능 운영체제의 발전에 영향을 미칠 것이다. 모델 접근(Model Access), 도구 실행(Tool Execution), 에이전트 통신(Agent Communication), 메모리 교환(Memory Exchange), 기능 탐색(Capability Discovery)을 위한 공통 인터페이스(Common Interface)는 개별 기술 공급자(Technology Provider)에 대한 의존성을 감소시킬 수 있다. 모듈형 아키텍처(Modular Architecture)는 조직이 전체 응용 프로그램을 재설계하지 않고도 기반 모델이나 실행 구성요소(Execution Component)를 교체할 수 있도록 하며, 유지보수성(Maintainability)과 장기적인 기술 발전(Long-term Technological Evolution)을 지원할 수 있다.

미래의 인공지능 운영체제는 응용 프로그램 중심 컴퓨팅(Application-centered Computing)에서 목표 중심 컴퓨팅(Objective-centered Computing)으로의 전환을 포함할 수 있다. 이러한 환경에서는 사용자가 원하는 결과를 지정하고 지능형 시스템이 필요한 자원을 조율한다. 인공지능 운영체제의 성공은 추론(Reasoning), 오케스트레이션(Orchestration), 상호운용성, 보안(Security), 운영 신뢰성(Operational Reliability)의 발전에 의존할 것이다. 이러한 아키텍처 패러다임은 여전히 발전 과정에 있지만, 지속적 디지털 지능(Persistent Digital Intelligence)과 점차 자율화되는 연산 환경(Autonomous Computational Environment)을 구현하기 위한 중요한 기반을 제공할 수 있다.

## 25.05 Path to AGI

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

일반적으로 AGI라고 불리는 범용 인공지능(Artificial General Intelligence)은 광범위한 영역에서 학습(Learning), 추론(Reasoning), 적응(Adaptation), 문제 해결(Problem Solving)을 수행할 수 있는 인공 시스템(Artificial System)을 개발하는 목표를 나타낸다. 특정 작업을 수행하도록 설계된 협의 인공지능(Narrow Artificial Intelligence)과 달리, 범용 인공지능은 익숙하지 않은 상황에서도 상당한 수준의 일반화(Generalization) 능력을 보여줄 수 있어야 한다. 생성형 인공지능(Generative AI)의 발전은 이러한 목표를 추구하기 위한 여러 기술적 기반을 제공하지만, 범용 인공지능에 도달하기 위한 보편적으로 합의된 경로는 아직 확립되지 않았다.

기반 모델(Foundation Model)은 범용 지능(General-purpose Intelligence) 개발의 중요한 출발점을 나타낸다. 대규모 사전 학습(Large-scale Pretraining)은 모델이 다양한 작업에 적용할 수 있는 언어적 표현(Linguistic Representation), 의미적 표현(Semantic Representation), 시각적 표현(Visual Representation), 연산적 표현(Computational Representation)을 획득할 수 있도록 한다. 그러나 광범위한 지식과 뛰어난 생성 능력(Generation Capability)이 반드시 범용 지능을 구성하는 것은 아니다. 범용 인공지능은 더욱 신뢰할 수 있는 추론, 유연한 적응(Flexible Adaptation), 익숙한 학습 데이터 분포(Training Distribution)를 넘어서는 효과적인 수행 능력을 필요로 한다.

규모 확장(Scaling)은 역사적으로 모델 용량(Model Capacity), 학습 데이터(Training Data), 연산 자원(Computational Resource)의 증가를 통해 인공지능의 능력을 향상시키는 데 기여해 왔다. 그러나 규모 확장만으로는 인과적 이해(Causal Understanding), 지속적 학습(Persistent Learning), 논리적 일관성(Logical Consistency), 자율적 의사결정(Autonomous Decision-making)과 관련된 근본적인 한계를 해결하지 못할 수 있다. 범용 인공지능을 향한 미래의 발전은 연산 규모 확장(Computational Scaling), 아키텍처 혁신(Architectural Innovation), 개선된 학습 목표(Learning Objective), 체계적인 평가(Systematic Evaluation)의 결합을 요구할 가능성이 높다.

추론(Reasoning)은 범용 지능에 요구되는 기본적인 능력이다. 고도화된 지능형 시스템(Intelligent System)은 익숙하지 않은 문제를 분해하고, 관련 정보를 식별하며, 대안적인 해결책(Alternative Solution)을 평가하고, 새로운 증거가 제공될 때 기존 결론을 수정할 수 있어야 한다. 신경망 표현(Neural Representation)을 구조화된 탐색(Structured Search), 수학적 추론(Mathematical Reasoning), 기호적 방법(Symbolic Method), 검증 메커니즘(Verification Mechanism)과 결합하면 복잡한 문제 해결 과정(Problem-solving Process)의 신뢰성(Reliability)을 향상시킬 수 있다.

세계 모델(World Model)은 범용 인공지능을 향한 또 다른 중요한 기술적 발전 방향을 제공한다. 지능형 시스템은 환경에 대한 내부 표현(Internal Representation)을 구축하고 환경의 근본적인 동역학(Underlying Dynamics)을 학습함으로써 미래 상태(Future State)를 예측하고 잠재적 행동(Potential Action)의 결과를 평가할 수 있다. 이러한 예측 능력(Predictive Capability)은 계획 수립(Planning), 인과적 추론(Causal Reasoning), 적응형 의사결정(Adaptive Decision-making)을 지원할 수 있다. 그러나 정확한 환경 예측(Environmental Prediction)만으로는 포괄적인 이해(Comprehensive Understanding)나 범용 지능이 확립되는 것은 아니다.

지속적 메모리(Persistent Memory)는 장기간에 걸쳐 발전하는 지능을 구현하는 데 필수적이다. 현재의 생성 모델(Generative Model)은 일반적으로 추론(Inference) 과정에서 사전 학습된 매개변수(Pretrained Parameter)와 제한된 문맥 정보(Contextual Information)에 의존한다. 더욱 고도화된 시스템은 일화적 메모리(Episodic Memory), 의미적 메모리(Semantic Memory), 절차적 지식(Procedural Knowledge), 구조화된 외부 저장소(Structured External Storage)를 통합할 수 있다. 이러한 메커니즘은 경험 축적(Experience Accumulation), 지식 검색(Knowledge Retrieval), 문맥적 연속성(Contextual Continuity), 변화하는 상황에 대한 더욱 효과적인 적응을 가능하게 할 수 있다.

지속 학습(Continual Learning)은 범용 인공지능을 추구하는 과정에서 중요한 도전 과제를 나타낸다. 인간 지능(Human Intelligence)은 이전에 학습한 능력을 유지하면서 평생에 걸쳐 새로운 지식과 기술을 획득할 수 있다. 인공 시스템은 과도한 파국적 망각(Catastrophic Forgetting), 불안정성(Instability), 통제되지 않은 행동 변화(Uncontrolled Behavioral Change)를 겪지 않으면서 이와 유사한 메커니즘을 개발해야 한다. 지속 학습에는 신뢰할 수 있는 지식 통합(Knowledge Integration), 경험 선택(Experience Selection), 적응 메커니즘(Adaptation Mechanism), 새롭게 획득한 능력에 대한 검증(Validation)이 필요하다.

에이전트형 아키텍처(Agentic Architecture)는 생성형 지능(Generative Intelligence)을 자율적 문제 해결(Autonomous Problem Solving)과 목표 지향적 행동(Goal-oriented Behavior)으로 확장한다. 에이전트(Agent)는 기반 모델을 계획 수립, 메모리(Memory), 외부 도구(External Tool), 실행 제어기(Execution Controller)와 통합함으로써 여러 단계로 구성된 복잡한 작업을 수행할 수 있다. 범용 인공지능을 향한 발전은 이러한 구성요소를 효과적으로 조율하고, 장기적인 목표(Long-term Objective)를 유지하며, 장애로부터 복구하고, 명확하게 정의된 권한 경계(Authority Boundary) 내에서 작동하는 능력에 부분적으로 의존할 수 있다.

다중 모달 지능(Multimodal Intelligence)은 인공 시스템이 언어, 시각, 오디오, 비디오 및 기타 감각 양식(Sensory Modality)에 걸쳐 정보를 처리할 수 있도록 한다. 이러한 정보원을 통합하면 환경에 대한 더욱 풍부한 표현과 외부 세계(External World)와의 더욱 유연한 상호작용(Flexible Interaction)을 지원할 수 있다. 체화 지능(Embodied Intelligence)은 인지(Perception)를 물리적 행동(Physical Action)과 연결하여 환경 상호작용(Environmental Interaction)을 통해 학습할 수 있는 기회를 추가적으로 제공한다. 다만 물리적 체화(Physical Embodiment)가 범용 인공지능의 필수 전제조건이라는 견해가 보편적으로 받아들여지는 것은 아니다.

메타 학습(Meta-learning)과 자기 개선(Self-improvement)은 더욱 범용적인 지능형 시스템의 중요한 구성요소가 될 수 있다. 메타 학습은 모델이 익숙하지 않은 작업에 대한 적응을 촉진하는 전략을 획득할 수 있도록 하며, 통제된 자기 개선(Controlled Self-improvement)은 추론, 계획 수립, 실행 능력(Execution Capability)의 개선을 지원할 수 있다. 자율적 수정(Autonomous Modification)이 본질적으로 성능 향상이나 안전성(Safety)을 보장하는 것은 아니므로, 이러한 메커니즘에는 독립적인 검증(Independent Verification)과 신중하게 정의된 제약조건(Constraint)이 필요하다.

인공지능 운영체제(AI Operating System)의 등장은 다양한 지능형 능력(Intelligent Capability)을 통합하기 위한 아키텍처 기반(Architectural Foundation)을 제공할 수 있다. 단일 신경망(Single Neural Network)이 모든 인지 기능(Cognitive Function)을 수행할 것으로 기대하는 대신, 모듈형 지능 아키텍처(Modular Intelligence Architecture)는 특화 모델(Specialized Model), 추론 엔진(Reasoning Engine), 메모리 시스템(Memory System), 세계 모델, 자율 에이전트(Autonomous Agent)를 조율할 수 있다. 이러한 접근 방식은 범용 인공지능이 단일체 모델(Monolithic Model)의 개발만을 통해 실현되는 것이 아니라 시스템 수준의 통합(System-level Integration)을 통해 등장할 수도 있음을 시사한다.

범용 인공지능을 향한 발전을 평가하기 위해서는 기존 벤치마크 성능(Benchmark Performance)을 넘어서는 평가 방법론(Evaluation Methodology)이 필요하다. 범용 지능은 도메인 간 전이(Cross-domain Transfer), 익숙하지 않은 문제에 대한 적응, 장기 계획 수립(Long-horizon Planning), 학습 효율성(Learning Efficiency), 추론 일관성(Reasoning Consistency), 변화하는 조건에서의 강건성(Robustness)을 통해 평가되어야 한다. 평가는 실질적인 일반화(Genuine Generalization)를 암기(Memorization), 벤치마크 오염(Benchmark Contamination), 제한된 작업에 최적화된 문제 해결 전략(Task-solving Strategy)에 대한 의존성과 구별해야 한다.

정렬(Alignment), 안전성(Safety), 거버넌스(Governance)는 점차 범용화되는 지능형 시스템의 전체 개발 과정에서 필수적으로 고려해야 하는 요소이다. 더욱 높은 자율성(Autonomy)과 광범위한 능력은 의도하지 않은 목표(Unintended Objective), 신뢰할 수 없는 의사결정(Unreliable Decision), 승인되지 않은 행동(Unauthorized Action), 예측할 수 없는 상호작용(Unpredictable Interaction)과 관련된 위험을 초래할 수 있다. 효과적인 안전장치(Safeguard)는 기술적 정렬 방법(Technical Alignment Method), 독립적인 모니터링(Independent Monitoring), 권한 관리(Permission Management), 인간 감독(Human Oversight), 제도적 책임성(Institutional Accountability)을 결합해야 한다.

따라서 범용 인공지능을 향한 경로(Path to AGI)는 모델 크기(Model Size)의 증가로부터 예측 가능하게 도출되는 결과가 아니라 다차원적인 기술적 도전 과제(Multidimensional Technological Challenge)로 이해해야 한다. 기반 모델, 예측 지능(Predictive Intelligence), 지속적 메모리, 지속 학습, 에이전트형 워크플로(Agentic Workflow), 지능 오케스트레이션(Intelligence Orchestration)은 상호 보완적인 연구 방향(Complementary Research Direction)을 제공한다. 이러한 기술의 성공적인 통합은 더욱 범용적이고 적응적인 시스템(Adaptive System)을 구현할 수 있도록 할 것이지만, 범용 인공지능에 필요한 아키텍처, 실현 가능한 능력(Achievable Capability), 실현 시점(Timeline)은 여전히 불확실하다.
