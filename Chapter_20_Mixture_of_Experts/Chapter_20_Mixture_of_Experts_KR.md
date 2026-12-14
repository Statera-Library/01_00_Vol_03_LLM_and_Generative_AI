# 20. Mixture of Experts

## 20.00 MoE Foundations

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

전문가 혼합 모델(Mixture of Experts, MoE)은 전문가(Expert)라고 불리는 여러 특화된 하위 신경망(Subnetwork)에 연산 책임(Computational Responsibility)을 분산시키는 신경망 아키텍처(Neural Network Architecture)이다. 모든 입력에 대해 전체 네트워크를 활성화하는 대신, MoE 시스템은 입력의 특성에 따라 관련 전문가를 선택적으로 활성화한다. 이러한 접근 방식은 연산량(Computational Operations)의 비례적인 증가 없이 모델 용량(Model Capacity)을 상당히 확장할 수 있도록 한다.

MoE의 근본적인 목적은 매개변수 용량(Parameter Capacity)과 연산 비용(Computational Cost)을 분리하는 것이다. 기존의 밀집 신경망(Dense Neural Network)은 입력을 처리하는 과정에서 해당 계층(Layer) 내의 거의 모든 매개변수를 활성화한다. 이러한 모델의 규모가 증가하면 연산 요구사항(Computational Requirements)도 그에 따라 증가한다. MoE는 조건부 연산(Conditional Computation)을 도입하여 개별 입력에 대해 활성화되는 매개변수보다 훨씬 많은 매개변수를 모델 내부에 포함할 수 있도록 한다.

MoE의 개념적 기원은 모듈형 신경망(Modular Neural Network)과 적응형 지역 전문가 혼합(Adaptive Mixtures of Local Experts)에 관한 초기 연구로 거슬러 올라간다. 이러한 접근 방식은 복잡한 학습 문제(Learning Problem)를 특화된 구성 요소가 처리하는 작은 연산 작업(Computational Task)으로 분할하고자 하였다. 현대적인 MoE 아키텍처는 이러한 원리를 대규모 딥러닝(Large-Scale Deep Learning), 특히 다양한 언어적 패턴과 지식 영역(Knowledge Domain)을 처리해야 하는 트랜스포머 기반 언어 모델(Transformer-Based Language Model)로 확장한다.

일반적인 MoE 아키텍처는 여러 전문가 네트워크(Expert Network), 게이팅 네트워크(Gating Network), 출력 통합 메커니즘(Output Aggregation Mechanism)으로 구성된다. 각 전문가는 할당된 입력 표현(Input Representation)에 대해 학습된 변환(Learned Transformation)을 수행하며, 게이팅 네트워크는 어떤 전문가가 처리 과정에 참여해야 하는지를 결정한다. 출력 통합 메커니즘은 라우팅 가중치(Routing Weight)에 따라 선택된 전문가의 출력을 결합하여 후속 신경망 계층(Subsequent Network Layer)에 전달할 통합 표현(Unified Representation)을 생성한다.

트랜스포머 아키텍처(Transformer Architecture)에서 MoE는 일반적으로 일부 순방향 신경망 계층(Feedforward Network Layer)을 독립적인 전문가 네트워크의 집합으로 대체하는 방식으로 구현된다. 어텐션 메커니즘(Attention Mechanism)은 일반적으로 토큰(Token) 간에 공유되는 반면, 전문가 선택(Expert Selection)은 순방향 신경망 구성 요소 내부에서 수행된다. 이러한 아키텍처 구성은 어텐션을 통한 문맥 정보(Contextual Information)의 교환을 유지하면서 토큰 표현(Token Representation)의 변환 과정에 조건부 연산을 도입한다.

게이팅 네트워크(Gating Network)는 MoE 계층에서 의사결정(Decision-Making)을 담당하는 구성 요소이다. 게이팅 네트워크는 입력 표현을 수신하고 사용 가능한 전문가와 관련된 수치적 점수(Numerical Score)를 계산한다. 이러한 점수는 해당 입력을 처리하기 위한 각 전문가의 상대적 적합성(Relative Suitability)을 나타낸다. 선택 메커니즘(Selection Mechanism)은 하나 이상의 전문가를 식별하며, 게이팅 점수(Gating Score)에서 도출된 라우팅 가중치를 사용하여 전문가들의 출력을 결합한다.

전문가 특화(Expert Specialization)는 라우팅 결정(Routing Decision)과 매개변수 최적화(Parameter Optimization) 간의 상호작용을 통해 형성된다. 학습 과정에서 서로 다른 전문가들은 상이한 입력 표현 분포(Input Representation Distribution)를 전달받으며, 이를 통해 서로 다른 연산 능력(Computational Capability)을 개발할 수 있다. 그러나 이러한 특화가 반드시 인간이 명확하게 식별할 수 있는 지식 범주(Knowledge Category)와 일치하는 것은 아니다. 전문가들은 추상적인 언어적(Linguistic), 의미적(Semantic), 구조적(Structural) 또는 통계적(Statistical) 패턴을 학습할 수도 있다.

희소 활성화(Sparse Activation)는 현대적인 MoE 시스템을 정의하는 핵심적인 특성이다. 모델이 다수의 전문가를 포함하면서 각 토큰에 대해 소수의 전문가만 활성화하는 경우, 연산 요구사항을 상대적으로 제한된 수준으로 유지하면서 전체 매개변수 수(Total Parameter Count)를 상당히 증가시킬 수 있다. 예를 들어, 16개의 전문가를 포함하는 MoE 계층은 토큰당 2개의 전문가만 활성화하고, 나머지 전문가 네트워크는 해당 연산 과정에서 비활성화 상태(Inactive State)로 유지할 수 있다.

전체 매개변수(Total Parameters)와 활성 매개변수(Active Parameters)의 구분은 MoE 모델을 평가할 때 필수적이다. 전체 매개변수는 아키텍처가 보유한 전체 학습 용량(Learned Capacity)을 나타내는 반면, 활성 매개변수는 특정 순전파 연산(Forward Computation)에 참여하는 매개변수의 부분집합(Subset)을 의미한다. 따라서 수천억 개의 전체 매개변수를 보유한 MoE 모델은 동일한 전체 규모의 밀집 모델(Dense Model)보다 토큰당 산술 연산(Arithmetic Operations)을 상당히 적게 요구할 수 있다.

MoE 모델의 학습(Training)은 기존 밀집 아키텍처(Dense Architecture)에서 발생하는 문제 이외에도 추가적인 최적화 문제(Optimization Challenge)를 수반한다. 라우팅이 특정 입력을 전달받을 전문가를 결정하기 때문에 전문가 네트워크 간 학습 빈도(Training Frequency)와 기울기 분포(Gradient Distribution)가 불균등해질 수 있다. 빈번하게 선택되는 전문가는 과부하(Overload) 상태에 도달할 수 있으며, 거의 선택되지 않는 전문가는 충분히 학습되지 않을 수 있다. 이러한 불균형은 유효 모델 용량(Effective Model Capacity)을 감소시키고 연산 효율성(Computational Efficiency)을 저하시킬 수 있다.

부하 균형 메커니즘(Load Balancing Mechanism)은 연산 작업 부하(Computational Workload)를 보다 분산된 방식으로 할당하도록 유도함으로써 불균등한 전문가 활용률(Expert Utilization) 문제를 해결한다. 보조 손실 함수(Auxiliary Loss Function), 라우팅 제약조건(Routing Constraint), 전문가 용량 제한(Expert Capacity Limit), 적응형 라우팅 전략(Adaptive Routing Strategy)은 특정 전문가에 대한 과도한 집중을 방지하는 데 도움을 줄 수 있다. 효과적인 부하 균형은 학습 및 추론(Inference) 과정에서 사용 가능한 전문가 네트워크의 충분한 활용률을 유지하면서 의미 있는 전문가 특화를 보존해야 한다.

MoE 아키텍처는 분산 컴퓨팅(Distributed Computing) 측면에서도 중요한 고려사항을 도입한다. 전문가 네트워크는 전문가 병렬화(Expert Parallelism)를 통해 여러 그래픽 처리 장치(Graphics Processing Unit, GPU) 또는 특화된 인공지능 가속기(AI Accelerator)에 분산될 수 있다. 입력 표현은 선택된 전문가가 위치한 장치로 전송되어야 하며, 처리된 표현은 통합을 위해 다시 반환되어야 한다. 따라서 통신 대역폭(Communication Bandwidth)과 동기화 오버헤드(Synchronization Overhead)는 대규모 MoE 시스템의 실제 성능에 영향을 미친다.

희소 활성화의 산술 연산 효율성(Arithmetic Efficiency)에도 불구하고 메모리 요구사항(Memory Requirements)은 여전히 중요한 제약사항으로 남아 있다. 비활성 전문가(Inactive Expert) 역시 학습된 매개변수를 포함하고 있으며, 이러한 매개변수는 가속기 메모리(Accelerator Memory) 또는 접근 가능한 다른 메모리 계층 구조(Memory Hierarchy)에 저장되어야 한다. 효율적인 매개변수 배치(Parameter Placement), 양자화(Quantization), 분산 저장(Distributed Storage), 전문가 스케줄링(Expert Scheduling)은 중요한 공학적 고려사항이 된다. 연산량의 감소만으로 낮은 지연시간(Latency), 메모리 소비량(Memory Consumption) 또는 운영 비용(Operational Cost)이 보장되는 것은 아니다.

현대적인 MoE 아키텍처는 대규모 언어 모델(Large Language Model, LLM)과 생성형 인공지능(Generative AI) 시스템을 위한 대안적인 확장 패러다임(Scaling Paradigm)을 보여준다. 대표적인 기술 발전 사례에는 GShard, Switch Transformer, GLaM, Mixtral, DeepSeekMoE 등이 포함된다. 이러한 아키텍처는 라우팅 전략(Routing Strategy), 전문가 구성(Expert Configuration), 최적화 기법(Optimization Technique)에서 차이를 보이지만, 밀집 연산(Dense Computation)을 일률적으로 확장하는 대신 선택적 연산(Selective Computation)을 통해 표현 용량(Representational Capacity)을 증가시킨다는 공통된 목적을 가진다.

MoE의 광범위한 중요성은 모듈형 학습(Modular Learning), 적응형 연산(Adaptive Computation), 확장 가능한 표현 용량(Scalable Representation Capacity)의 결합에 있다. MoE의 효과는 전문가 네트워크, 라우팅 메커니즘(Routing Mechanism), 희소 활성화, 부하 균형, 연산 인프라(Computational Infrastructure)의 유기적인 설계에 의존한다. 이러한 기초 원리(Foundational Principle)는 고급 MoE 확장 전략(Advanced MoE Scaling Strategy)을 이해하고 신뢰성 높은 운영 시스템(Reliable Production System)을 구축하기 위한 공학적 기반을 확립한다.

## 20.01 Expert Routing

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

전문가 라우팅(Expert Routing)은 전문가 혼합 모델(Mixture of Experts, MoE) 아키텍처에서 특정 입력 표현(Input Representation)을 처리할 전문가 네트워크(Expert Network)를 결정하는 의사결정 메커니즘(Decision-Making Mechanism)이다. 모든 입력을 사용 가능한 전체 전문가에게 분산시키는 대신, 라우팅 메커니즘(Routing Mechanism)은 관련 연산 구성 요소(Computational Component)를 선택적으로 활성화한다. 이러한 연산 자원(Computational Resource)의 조건부 할당(Conditional Allocation)은 대규모 신경망의 연산 비용(Computational Expenditure)을 제어하면서 표현 용량(Representational Capacity)을 증가시킬 수 있도록 한다.

라우팅 과정(Routing Process)은 일반적으로 라우터(Router)라고도 불리는 학습 가능한 게이팅 네트워크(Trainable Gating Network)에 의해 수행된다. 라우터는 이전 신경망 계층(Neural Network Layer)에서 생성된 은닉 표현(Hidden Representation)을 수신하고 이를 라우팅 점수(Routing Score)의 집합으로 변환한다. 각 점수는 해당 입력을 처리하기 위한 개별 전문가의 추정 적합성(Estimated Suitability)을 나타낸다. 이러한 점수는 전문가 선택(Expert Selection), 작업 부하 분산(Workload Distribution), 후속 전문가 출력 통합(Expert Output Aggregation)의 기반을 형성한다.

트랜스포머 기반 MoE 아키텍처(Transformer-Based MoE Architecture)에서 라우팅은 일반적으로 토큰 수준(Token Level)에서 수행된다. 각 토큰 표현(Token Representation)은 라우팅 네트워크(Routing Network)에 의해 독립적으로 평가되며, 이를 통해 동일한 시퀀스(Sequence) 내의 서로 다른 토큰이 서로 다른 전문가를 활성화할 수 있다. 토큰 표현은 이전 어텐션 계층(Attention Layer)에서 생성된 문맥 정보(Contextual Information)를 포함하기 때문에 라우팅 결정(Routing Decision)은 단순히 개별 단어나 언어적 기호(Linguistic Symbol)의 정체성이 아닌 문맥적 의미(Contextual Meaning)를 반영할 수 있다.

일반적인 라우팅 네트워크는 각 토큰의 은닉 표현을 전문가 로짓 벡터(Expert Logit Vector)로 매핑하는 선형 투영(Linear Projection)을 빈번하게 사용한다. 이후 소프트맥스 함수(Softmax Function)는 이러한 로짓(Logit)을 정규화된 라우팅 확률(Normalized Routing Probability)로 변환할 수 있다. 생성된 확률 분포(Probability Distribution)는 사용 가능한 각 전문가에 대한 라우터의 상대적 선호도(Relative Preference)를 나타낸다. 선택된 확률은 활성화된 전문가 네트워크의 연산 출력을 결합할 때 가중 계수(Weighting Coefficient)로 활용될 수도 있다.

상위 K개 라우팅(Top-k Routing)은 현대적인 MoE 아키텍처에서 가장 널리 채택되는 전문가 선택 전략(Expert Selection Strategy) 중 하나이다. 이러한 메커니즘에서 라우터는 각 입력 토큰에 대해 가장 높은 라우팅 점수를 가진 K개의 전문가를 선택한다. 상위 1개 라우팅(Top-1 Routing)은 단일 전문가를 활성화하는 반면, 상위 2개 라우팅(Top-2 Routing)은 두 명의 전문가를 활성화한다. 선택되는 전문가의 수를 증가시키면 연산 다양성(Computational Diversity)과 유연성(Flexibility)을 향상시킬 수 있지만, 산술 연산량(Arithmetic Operations)과 통신 요구사항(Communication Requirements)도 증가한다.

소프트 라우팅(Soft Routing)과 하드 라우팅(Hard Routing)은 전문가 할당(Expert Allocation)을 위한 두 가지 근본적인 접근 방식이다. 소프트 라우팅은 연속적인 가중 계수(Continuous Weighting Coefficient)를 사용하여 전문가 출력을 결합하며, 사용 가능한 모든 전문가를 활용할 수 있기 때문에 더 많은 연산 비용을 발생시킬 수 있다. 하드 라우팅은 처리 과정을 이산적인 전문가 부분집합(Discrete Expert Subset)으로 제한한다. 현대적인 희소 MoE 아키텍처(Sparse MoE Architecture)는 일반적으로 이산적 전문가 선택(Discrete Expert Selection)과 선택된 출력의 연속적 가중치 적용(Continuous Weighting)을 결합하여 연산 효율성(Computational Efficiency)을 확보한다.

라우팅 네트워크의 최적화(Optimization)는 개별 전문가의 학습 동역학(Learning Dynamics)과 밀접하게 연결되어 있다. 역전파(Backpropagation) 과정에서 선택된 전문가는 자신이 처리한 토큰과 관련된 기울기(Gradient)를 전달받으며, 라우팅 매개변수(Routing Parameter)는 미분 가능한 가중치 경로(Differentiable Weighting Path)와 적용 가능한 보조 목적 함수(Auxiliary Objective)를 통해 갱신된다. 이산적 전문가 선택은 직접적으로 미분 가능하지 않기 때문에 라우팅 기울기(Routing Gradient)와 최적화 메커니즘(Optimization Mechanism)의 설계는 학습 안정성(Training Stability)에 상당한 영향을 미친다.

전문가 특화(Expert Specialization)는 라우팅 결정이 특정 입력 분포(Input Distribution)를 특정 전문가 네트워크로 반복적으로 전달하면서 발전한다. 지속적인 학습 반복(Training Iteration)을 통해 전문가들은 특정 의미적 구조(Semantic Structure), 언어적 패턴(Linguistic Pattern), 프로그래밍 구성 요소(Programming Construct) 또는 추상적 표현(Abstract Representation)을 처리하는 데 점차 높은 효율성을 확보할 수 있다. 그러나 전문가 특화는 최적화 과정에서 나타나는 창발적 특성(Emergent Property)이며, 반드시 사전에 정의된 인간의 지식 범주(Knowledge Category)와 일치하는 것은 아니다.

라우팅 붕괴(Routing Collapse)는 MoE 학습 과정에서 발생하는 중요한 문제이다. 라우팅 네트워크가 제한된 일부 전문가를 지속적으로 선호하면 빈번하게 선택되는 전문가는 불균형적으로 많은 작업 부하(Workload)를 전달받는 반면, 다른 전문가들은 낮은 활용률(Underutilization)을 유지하게 된다. 이러한 현상은 아키텍처의 유효 용량(Effective Capacity)을 감소시키고 기존의 라우팅 선호도(Routing Preference)를 더욱 강화할 수 있다. 보조 균형 목적 함수(Auxiliary Balancing Objective)와 적응형 라우팅 메커니즘(Adaptive Routing Mechanism)은 이러한 바람직하지 않은 동작을 완화하는 데 도움을 준다.

전문가 용량(Expert Capacity)은 개별 전문가가 특정 처리 배치(Processing Batch) 내에서 수용할 수 있는 토큰의 수를 정의한다. 용량 제약조건(Capacity Constraint)은 높은 선호도를 가진 전문가가 할당된 연산 자원을 초과하는 작업 부하를 전달받는 것을 방지한다. 전문가가 자신의 용량 한계(Capacity Limit)에 도달하면 추가적인 토큰은 아키텍처 구현(Architectural Implementation)과 라우팅 정책(Routing Policy)에 따라 다른 전문가로 재할당되거나, 대체 경로(Alternative Pathway)를 통해 처리되거나, 전문가 연산 과정에서 제외(Token Dropping)될 수 있다.

토큰 선택 라우팅(Token-Choice Routing)과 전문가 선택 라우팅(Expert-Choice Routing)은 연산 할당(Computational Allocation)에 대한 서로 다른 관점을 제공한다. 토큰 선택 라우팅은 각 토큰이 선호하는 전문가를 선택하도록 하며, 이로 인해 전문가별 작업 부하가 불균등해질 수 있다. 전문가 선택 라우팅은 개별 전문가가 라우팅 점수와 사전에 정의된 용량에 따라 토큰을 선택하도록 한다. 이러한 대안적 접근 방식은 작업 부하 예측 가능성(Workload Predictability)을 향상시킬 수 있지만, 각 토큰을 처리하는 전문가의 수는 달라질 수 있다.

계층적 라우팅(Hierarchical Routing)은 전문가들을 여러 그룹 또는 연산 계층(Computational Level)으로 구성함으로써 기존의 전문가 선택 방식을 확장한다. 초기 라우팅 단계(Initial Routing Stage)는 적절한 전문가 그룹(Expert Group)을 식별하며, 후속 라우팅 단계(Subsequent Routing Stage)는 해당 그룹 내에서 개별 전문가를 선택한다. 이러한 구조는 많은 수의 전문가를 포함하는 아키텍처에서 라우팅 복잡도(Routing Complexity)와 통신 오버헤드(Communication Overhead)를 감소시킬 수 있으며, 특히 전문가 그룹이 분산 하드웨어 자원(Distributed Hardware Resource)과 연계되어 구성된 경우 효과적이다.

공유 전문가 아키텍처(Shared Expert Architecture)는 선택적으로 활성화되는 전문가와 입력 토큰을 지속적으로 처리하는 전문가 네트워크를 결합한다. 공유 전문가(Shared Expert)는 광범위하게 적용 가능한 변환(Transformation)을 학습하는 반면, 라우팅 전문가(Routed Expert)는 보다 특화된 연산 능력(Computational Capability)을 개발한다. 이러한 구성은 개별 전문가 간의 중복 학습(Redundant Learning)을 감소시키고 대규모 생성 모델(Large-Scale Generative Model) 내부에서 범용 지식 표현(General-Purpose Knowledge Representation)과 특화 처리(Specialized Processing) 간의 분리를 향상시킬 수 있다.

분산 전문가 라우팅(Distributed Expert Routing)은 전문가의 논리적 선택(Logical Selection)과 연산 장치(Computational Device) 전반에 걸친 물리적 배치(Physical Placement) 간의 조정을 요구한다. 원격 전문가(Remote Expert)에 할당된 토큰은 고속 상호연결망(High-Speed Interconnect)을 통해 전송되어야 하며, 이 과정에서 전체 대 전체 통신 연산(All-to-All Communication Operation)이 빈번하게 사용된다. 하드웨어 인식 라우팅 전략(Hardware-Aware Routing Strategy)은 모델 품질(Model Quality), 균형 잡힌 자원 활용률(Balanced Utilization), 분산 가속기 클러스터(Distributed Accelerator Cluster) 전반의 효율적인 실행을 유지하면서 불필요한 데이터 이동(Data Movement)을 감소시키고자 한다.

전문가 라우팅의 효과는 궁극적으로 모델 품질, 전문가 활용률(Expert Utilization), 라우팅 엔트로피(Routing Entropy), 통신 오버헤드, 추론 지연시간(Inference Latency), 연산 처리량(Computational Throughput)을 통해 평가되어야 한다. 또한 다양한 입력 영역(Input Domain)과 운영 작업 부하(Operational Workload)에 대한 라우팅 동작(Routing Behavior)도 분석되어야 한다. 신뢰성 높은 전문가 라우팅(Reliable Expert Routing)은 희소 활성화(Sparse Activation), 효과적인 부하 균형(Load Balancing), 확장 가능한 MoE 학습(Scalable MoE Training), 효율적인 운영 환경 배포(Production Deployment)를 위한 아키텍처 기반(Architectural Foundation)을 확립한다.

## 20.02 Sparse Activation

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

희소 활성화(Sparse Activation)는 전문가 혼합 모델(Mixture of Experts, MoE) 아키텍처에서 각 입력에 대해 사용 가능한 매개변수(Parameter)의 제한된 부분집합(Subset)을 선택적으로 활성화할 수 있도록 하는 근본적인 연산 원리(Computational Principle)이다. 순전파(Forward Pass) 과정에서 모든 해당 연산 구성 요소를 실행하는 밀집 신경망(Dense Neural Network)과 달리, 희소 아키텍처(Sparse Architecture)는 입력 특성(Input Characteristic)에 따라 연산 자원(Computational Resource)을 동적으로 할당하여 산술 연산량(Arithmetic Operations)의 비례적인 증가 없이 모델 용량(Model Capacity)을 확장한다.

희소 활성화의 주요 목적은 전체 매개변수 수(Total Parameter Count)와 활성 연산 비용(Active Computational Cost)을 분리하는 것이다. 기존의 밀집 아키텍처(Dense Architecture)는 매개변수 수가 증가함에 따라 더 많은 연산 자원을 요구한다. 희소 활성화는 추가적인 전문가 네트워크(Expert Network)를 통해 모델의 표현 용량(Representational Capacity)을 확장하면서도 이러한 네트워크 중 일부만 개별 입력 토큰(Input Token)의 처리 과정에 참여하도록 하는 대안적인 확장 메커니즘(Scaling Mechanism)을 도입한다.

트랜스포머 기반 MoE 아키텍처(Transformer-Based MoE Architecture)에서 희소 활성화는 일반적으로 순방향 신경망 계층(Feedforward Network Layer)에 구현된다. 단일 밀집 순방향 신경망(Dense Feedforward Network)을 사용하는 대신, 선택된 트랜스포머 계층(Transformer Layer)은 여러 독립적인 전문가 네트워크를 포함한다. 라우팅 메커니즘(Routing Mechanism)은 각 토큰을 처리할 전문가를 결정하며, 공유 어텐션 계층(Shared Attention Layer)은 지속적으로 문맥 정보(Contextual Information)의 교환을 수행한다. 이러한 구성은 밀집 문맥 처리(Dense Contextual Processing)와 희소 비선형 변환(Sparse Nonlinear Transformation)을 결합한다.

희소성의 정도(Degree of Sparsity)는 사용 가능한 전체 전문가 수와 각 입력에 대해 활성화되는 전문가 수 사이의 관계에 의해 결정된다. 예를 들어, 32개의 전문가를 포함하고 상위 2개 라우팅(Top-2 Routing)을 사용하는 MoE 계층은 토큰당 전체 전문가 네트워크의 6.25%만 활성화한다. 그러나 어텐션 계층(Attention Layer), 임베딩(Embedding), 라우터(Router) 및 기타 공유 구성 요소(Shared Component)는 활성화 상태를 유지할 수 있으므로 이러한 비율은 전체 모델이 아닌 전문가 활성화(Expert Activation)에만 적용된다.

희소 활성화는 기존의 매개변수 가지치기(Parameter Pruning) 및 비정형 가중치 희소성(Unstructured Weight Sparsity)과 근본적으로 다르다. 매개변수 가지치기는 선택된 가중치(Weight)를 제거하거나 비활성화하여 일반적으로 비교적 정적인 희소 네트워크 구조(Static Sparse Network Structure)를 생성한다. 반면, MoE 기반 희소 활성화는 입력 표현(Input Representation)에 따라 전체 연산 하위 신경망(Computational Subnetwork)을 동적으로 선택한다. 따라서 서로 다른 입력은 모델의 전체 학습 용량(Learned Capacity)을 보존하면서 서로 다른 매개변수 부분집합(Parameter Subset)을 활성화할 수 있다.

희소 활성화의 연산적 이점(Computational Advantage)은 전문가 네트워크가 전체 모델 매개변수(Total Model Parameters)의 상당한 비중을 차지하는 경우 특히 중요하다. 선택된 순방향 전문가(Feedforward Expert)만 활성화함으로써 MoE 아키텍처는 동일한 전체 매개변수 수를 가진 밀집 모델(Dense Model)과 비교하여 부동소수점 연산량(Floating-Point Operations)을 감소시킬 수 있다. 그러나 실제 실행 효율성(Execution Efficiency)은 전문가 차원(Expert Dimension), 라우팅 오버헤드(Routing Overhead), 하드웨어 활용률(Hardware Utilization), 메모리 대역폭(Memory Bandwidth), 통신 요구사항(Communication Requirements)에 의존한다.

희소 활성화는 입력 의존적 연산 특화(Input-Dependent Computational Specialization)를 가능하게 한다. 학습(Training) 과정에서 서로 다른 전문가들은 상이한 토큰 분포(Token Distribution)를 전달받으며, 이를 통해 각 전문가의 매개변수가 서로 다른 표현 패턴(Representational Pattern)에 적응할 수 있다. 이러한 선택적 학습 과정(Selective Learning Process)은 언어적 구조(Linguistic Structure), 의미적 관계(Semantic Relationship), 수학적 표현(Mathematical Expression), 프로그래밍 구성 요소(Programming Construct)에 대한 특화된 변환(Specialized Transformation)을 지원할 수 있다. 그러나 의미 있는 전문가 특화는 희소성 자체에 의해 보장되는 것이 아니라 최적화(Optimization) 과정을 통해 형성되어야 한다.

희소 활성화와 기울기 전파(Gradient Propagation) 사이의 관계는 독특한 학습 동역학(Learning Dynamics)을 형성한다. 역전파(Backpropagation) 과정에서 라우팅된 전문가 매개변수(Routed Expert Parameter)는 일반적으로 해당 전문가 네트워크에 할당된 토큰으로부터만 기울기(Gradient)를 전달받는다. 따라서 전문가 활성화 빈도(Expert Activation Frequency)와 다양성(Diversity)은 매개변수 수렴(Parameter Convergence) 및 학습 품질(Learning Quality)에 영향을 미친다. 충분한 학습 신호(Training Signal)를 전달받지 못하는 전문가는 충분히 발달하지 못할 수 있으며, 이는 전체 아키텍처의 유효 표현 용량(Effective Representational Capacity)을 감소시킨다.

활성화 희소성(Activation Sparsity)은 전문가 용량(Expert Capacity) 및 작업 부하 분산(Workload Distribution)과 연계되어야 한다. 각 토큰이 제한된 수의 전문가만 활성화하더라도 다수의 토큰이 동시에 동일한 전문가를 선택할 수 있다. 이러한 집중 현상(Concentration)은 연산 병목현상(Computational Bottleneck)과 비효율적인 자원 활용(Resource Utilization)을 발생시킬 수 있다. 용량 제약조건(Capacity Constraint), 보조 균형 목적 함수(Auxiliary Balancing Objective), 적응형 라우팅 메커니즘(Adaptive Routing Mechanism)은 전문가 특화(Expert Specialization)를 과도하게 제한하지 않으면서 효율적인 희소 실행(Sparse Execution)을 유지하는 데 도움을 준다.

희소 활성화는 대규모 신경망(Large-Scale Neural Network) 내부의 메모리 접근 패턴(Memory Access Pattern)에도 영향을 미친다. 비활성 전문가(Inactive Expert)는 특정 순전파 연산(Forward Computation)에 참여하지 않지만, 해당 매개변수는 가속기 메모리(Accelerator Memory) 또는 접근 가능한 다른 저장 계층 구조(Storage Hierarchy)에 저장되어 있어야 한다. 동적 전문가 선택(Dynamic Expert Selection)은 불규칙한 메모리 접근 패턴(Irregular Memory Access Pattern)을 발생시킬 수 있으므로 매개변수 배치(Parameter Placement), 메모리 대역폭 최적화(Memory Bandwidth Optimization), 전문가 캐싱(Expert Caching), 양자화(Quantization)는 효율적인 MoE 구현(Implementation)의 중요한 구성 요소가 된다.

분산 희소 연산(Distributed Sparse Computation)은 개별 전문가 네트워크를 서로 다른 연산 장치(Computational Device)에 할당하는 전문가 병렬화(Expert Parallelism)에 빈번하게 의존한다. 입력 토큰은 선택된 전문가가 위치한 장치로 전달되고 독립적으로 처리된 후, 출력 통합(Output Aggregation)을 위해 다시 반환된다. 이러한 구성은 매개변수 저장(Parameter Storage)과 연산을 분산시키지만, 전문가 배치(Expert Placement)와 토큰 분산(Token Distribution)이 적절하게 최적화되지 않으면 통신 오버헤드(Communication Overhead)가 산술 연산량 절감(Arithmetic Savings)의 이점을 상쇄할 수 있다.

하드웨어 효율적인 희소 활성화(Hardware-Efficient Sparse Activation)는 선택된 전문가에 따라 토큰을 구성하는 특화된 실행 메커니즘(Specialized Execution Mechanism)을 요구한다. 그룹화된 행렬 곱셈(Grouped Matrix Multiplication), 융합 연산 커널(Fused Computational Kernel), 동적 배치 처리(Dynamic Batching), 통신과 연산의 중첩(Communication-Computation Overlap)은 가속기 활용률(Accelerator Utilization)을 향상시킬 수 있다. 이러한 최적화가 이루어지지 않으면 단편화된 작업 부하(Fragmented Workload)와 소규모 행렬 연산(Small Matrix Operation)으로 인해 이론적인 부동소수점 연산량 감소가 실제 실행 속도(Practical Execution Speed)의 상응하는 향상으로 이어지지 않을 수 있다.

희소 활성화의 효과는 학습(Training), 프롬프트 처리(Prompt Processing), 자기회귀 토큰 생성(Autoregressive Token Generation) 사이에서 다르게 나타날 수 있다. 대규모 학습 배치(Large Training Batch)와 프롬프트 시퀀스(Prompt Sequence)는 일반적으로 토큰을 효율적인 전문가 작업 부하(Expert Workload)로 그룹화할 수 있는 더 많은 기회를 제공한다. 소규모 배치 기반 자기회귀 디코딩(Low-Batch Autoregressive Decoding) 과정에서는 개별 전문가가 상대적으로 적은 토큰을 전달받을 수 있으며, 이에 따라 메모리 접근(Memory Access)과 라우팅 오버헤드의 상대적인 영향이 증가한다. 따라서 추론 최적화(Inference Optimization)는 활성화 희소성과 함께 작업 부하 특성(Workload Characteristic)을 고려해야 한다.

희소 활성화를 평가하기 위해서는 이론적 연산 효율성(Theoretical Computational Efficiency)과 측정된 시스템 성능(Measured System Performance)을 구분해야 한다. 관련 평가 지표(Evaluation Metric)에는 활성 매개변수 수(Active Parameter Count), 토큰당 부동소수점 연산량(Floating-Point Operations per Token), 전문가 활용률(Expert Utilization), 메모리 소비량(Memory Consumption), 에너지 소비량(Energy Expenditure), 추론 지연시간(Inference Latency), 토큰 처리량(Token Throughput)이 포함된다. 또한 밀집 아키텍처와의 비교에서는 의미 있는 효율성 평가(Efficiency Assessment)를 수행하기 위해 동등한 모델 품질(Model Quality), 하드웨어 구성(Hardware Configuration), 배치 크기(Batch Size), 시퀀스 길이(Sequence Length)를 고려해야 한다.

희소 활성화는 조건부 연산(Conditional Computation)을 통해 대규모 언어 모델(Large Language Model, LLM)을 확장하기 위한 중요한 아키텍처 기반(Architectural Foundation)을 확립한다. 실제 효과는 전문가 선택(Expert Selection), 매개변수 활용(Parameter Utilization), 작업 부하 균형(Workload Balancing), 메모리 관리(Memory Management), 분산 실행(Distributed Execution)의 유기적인 최적화에 의존한다. 성공적인 희소 아키텍처는 단순히 활성 매개변수의 수를 감소시키는 것을 넘어 연산 희소성(Computational Sparsity)을 확장 가능한 학습 용량(Scalable Learning Capacity)과 측정 가능한 운영 효율성(Measurable Operational Efficiency)으로 전환한다.

## 20.03 Load Balancing

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

부하 균형(Load Balancing)은 전문가 혼합 모델(Mixture of Experts, MoE) 아키텍처에서 사용 가능한 전문가 네트워크(Expert Network) 전반에 걸쳐 연산 작업 부하(Computational Workload)의 분포를 조절하는 근본적인 최적화 메커니즘(Optimization Mechanism)이다. 전문가 라우팅(Expert Routing)은 입력 토큰(Input Token)을 선택된 전문가에게 동적으로 할당하기 때문에 연산 수요(Computational Demand)가 불균등하게 분포될 수 있다. 효과적인 부하 균형은 희소 활성화(Sparse Activation)와 전문가 특화(Expert Specialization)의 이점을 유지하면서 작업 부하의 과도한 집중을 방지한다.

부하 균형의 주요 목적은 모델 품질(Model Quality)을 저하시키지 않으면서 전문가 네트워크의 유효 활용률(Effective Utilization)을 극대화하는 것이다. MoE 아키텍처는 다수의 전문가를 포함할 수 있지만, 실제 표현 용량(Representational Capacity)은 이러한 전문가들이 학습(Training)과 추론(Inference)에 얼마나 효과적으로 참여하는지에 따라 결정된다. 제한된 일부 전문가만 상당한 작업 부하를 전달받는 경우, 나머지 전문가들은 모델의 전체 연산 능력(Computational Capability)과 학습 능력(Learning Capability)에 충분히 기여하지 못한다.

부하 불균형(Load Imbalance)은 라우팅 결정(Routing Decision)과 전문가 최적화(Expert Optimization) 사이의 상호작용에서 빈번하게 발생한다. 학습 과정에서 초기에 더 많은 토큰을 전달받은 전문가들은 보다 우수한 연산 능력을 개발할 수 있으며, 이에 따라 라우팅 네트워크(Routing Network)에서 더욱 높은 선호도를 확보하게 된다. 이러한 양의 피드백 메커니즘(Positive Feedback Mechanism)은 토큰 할당(Token Assignment)을 소수의 전문가에게 점진적으로 집중시킬 수 있으며, 일반적으로 라우팅 붕괴(Routing Collapse) 또는 전문가 붕괴(Expert Collapse)라고 불리는 현상을 발생시킨다.

전문가 붕괴는 통계적 비효율성(Statistical Inefficiency)과 연산적 비효율성(Computational Inefficiency)을 동시에 발생시킨다. 빈번하게 활성화되는 전문가들은 과도한 학습 신호(Training Signal)를 전달받는 반면, 활용률이 낮은 전문가들은 의미 있는 표현(Meaningful Representation)을 개발하기에 충분한 기울기(Gradient)를 전달받지 못한다. 동시에 과부하된 전문가가 배치된 연산 장치(Computational Device)는 처리 병목현상(Processing Bottleneck)을 발생시킬 수 있다. 이러한 조건은 유효 모델 용량(Effective Model Capacity)을 감소시키고 분산 실행(Distributed Execution)을 방해하며, 희소 아키텍처(Sparse Architecture)의 이론적 효율성 이점을 저하시킨다.

보조 부하 균형 손실 함수(Auxiliary Load Balancing Loss)는 전문가 활용률(Expert Utilization)을 조절하기 위해 널리 채택되는 접근 방식이다. 이러한 추가적인 최적화 목적 함수(Optimization Objective)는 라우팅 네트워크가 사용 가능한 전문가 전반에 걸쳐 토큰을 보다 균등하게 분산하도록 유도한다. 일반적인 수학적 구성(Formulation)은 각 전문가에게 할당된 토큰의 비율(Proportion of Assigned Tokens)과 해당 전문가에 대한 평균 라우팅 확률(Average Routing Probability)을 함께 고려한다. 부하 균형 목적 함수(Balancing Objective)는 최적화 과정에서 기본 모델 학습 손실 함수(Primary Model Training Loss)와 결합된다.

보조 부하 균형 손실 함수에 할당되는 가중 계수(Weighting Coefficient)는 라우팅 동작(Routing Behavior)에 미치는 영향력을 결정한다. 지나치게 작은 가중 계수는 전문가 붕괴를 방지하지 못할 수 있으며, 반대로 지나치게 큰 가중 계수는 인위적인 균일성(Artificial Uniformity)을 강제하여 의미 있는 전문가 특화를 방해할 수 있다. 적절한 가중 계수를 선택하기 위해서는 작업 성능(Task Performance), 라우팅 유연성(Routing Flexibility), 전문가 활용률, 전체 학습 과정(Training Process)의 안정성(Stability) 사이에서 균형을 유지해야 한다.

전문가 용량(Expert Capacity)은 연산 작업 부하를 제어하기 위한 또 다른 중요한 메커니즘이다. 전문가 용량은 개별 전문가가 특정 처리 배치(Processing Batch) 내에서 수용할 수 있는 최대 토큰 할당 수(Maximum Number of Token Assignments)를 정의한다. 용량 계수(Capacity Factor)는 일반적으로 예상 평균 전문가 작업 부하(Expected Average Expert Workload)를 기준으로 이러한 한계를 결정한다. 높은 용량 계수는 용량 초과(Overflow)의 발생 확률을 감소시키지만, 메모리 할당(Memory Allocation), 연산 패딩(Computational Padding), 자원 소비량(Resource Consumption)을 증가시킬 수 있다.

토큰 할당량이 전문가의 가용 용량(Available Capacity)을 초과하면 아키텍처는 적절한 용량 초과 관리 전략(Overflow Management Strategy)을 적용해야 한다. 초과 토큰(Excess Token)은 대체 전문가(Alternative Expert)에게 재할당되거나, 공유 경로(Shared Pathway) 또는 잔차 경로(Residual Pathway)를 통해 처리되거나, 전문가 연산(Expert Computation) 과정에서 제외될 수 있다. 반면, 토큰 무손실 MoE 구현(Dropless MoE Implementation)은 동적 실행 메커니즘(Dynamic Execution Mechanism)을 통해 가변적인 전문가 작업 부하(Variable Expert Workload)를 수용한다. 이러한 방식은 토큰 처리를 보존하면서 추가적인 스케줄링(Scheduling) 및 자원 관리(Resource Management) 문제를 발생시킨다.

토큰 선택 라우팅(Token-Choice Routing)과 전문가 선택 라우팅(Expert-Choice Routing)은 작업 부하 균형(Workload Balancing)을 위한 서로 다른 접근 방식을 제공한다. 토큰 선택 라우팅은 개별 토큰이 선호하는 전문가를 선택하도록 하며, 이에 따라 전문가 작업 부하는 토큰 분포(Token Distribution)에 의존하게 된다. 전문가 선택 라우팅은 이러한 관계를 반대로 구성하여 전문가가 사전에 정의된 용량(Predefined Capacity)에 따라 토큰을 선택하도록 한다. 이러한 접근 방식은 보다 예측 가능한 전문가 작업 부하(Predictable Expert Workload)를 형성할 수 있지만, 개별 토큰에 할당되는 연산 처리 수준(Computational Attention Level)은 서로 달라질 수 있다.

보조 손실 함수 없는 부하 균형(Auxiliary-Loss-Free Balancing)은 동적으로 갱신되는 균형 편향값(Balancing Bias)을 사용하여 전문가 선택 점수(Expert Selection Score)를 조정하는 대안적인 접근 방식이다. 과부하된 전문가(Overloaded Expert)에게는 선택 가능성을 낮추는 편향값이 적용되는 반면, 활용률이 낮은 전문가(Underutilized Expert)에게는 선택 가능성을 높이는 편향값이 적용된다. 작업 부하 조절(Workload Regulation)을 기본 기울기 기반 학습 목적 함수(Primary Gradient-Based Learning Objective)로부터 분리함으로써 이러한 메커니즘은 전문가 균형 요구사항(Expert Balancing Requirement)과 모델 품질 최적화(Model Quality Optimization) 사이의 간섭(Interference)을 감소시킬 수 있다.

분산 MoE 아키텍처(Distributed MoE Architecture)는 전문가 수준(Expert Level)과 하드웨어 수준(Hardware Level) 모두에서 부하 균형을 요구한다. 토큰 할당이 전문가 전반에 걸쳐 균등하게 분포되더라도 전문가 배치(Expert Placement), 통신 패턴(Communication Pattern), 이기종 하드웨어 능력(Heterogeneous Hardware Capability)으로 인해 가속기(Accelerator) 간 연산 작업 부하는 여전히 불균등할 수 있다. 따라서 하드웨어 인식 부하 균형(Hardware-Aware Load Balancing)은 장치 활용률(Device Utilization), 가용 메모리(Memory Availability), 상호연결망 대역폭(Interconnect Bandwidth), 분산 실행의 동기화 요구사항(Synchronization Requirements)을 고려한다.

추론 과정의 부하 균형(Load Balancing During Inference)은 학습 과정에서 발생하는 문제와는 다른 도전 과제(Challenge)를 수반한다. 운영 환경 작업 부하(Production Workload)는 빈번하게 예측하기 어려운 요청량(Unpredictable Request Volume), 가변적인 시퀀스 길이(Variable Sequence Length), 변화하는 도메인 분포(Domain Distribution)를 나타낸다. 전문가 활용률은 처리 배치에 따라 상당히 변동할 수 있으며, 이로 인해 일시적인 연산 집중 지점(Computational Hotspot)이 발생할 수 있다. 동적 배치 처리(Dynamic Batching), 전문가 복제(Expert Replication), 적응형 스케줄링(Adaptive Scheduling), 토폴로지 인식 배치(Topology-Aware Placement)는 안정적인 처리량(Stable Throughput)을 유지하고 지연시간 변동(Latency Variation)을 감소시키는 데 도움을 준다.

부하 균형의 효과는 통계적 성능 지표(Statistical Performance Metric)와 시스템 수준 성능 지표(System-Level Performance Metric)를 모두 사용하여 평가해야 한다. 전문가 활성화 빈도(Expert Activation Frequency), 토큰 할당 분산(Token Assignment Variance), 라우팅 엔트로피(Routing Entropy), 평균 대비 최대 전문가 부하 비율(Maximum-to-Average Expert Load Ratio), 토큰 용량 초과율(Token Overflow Rate)은 작업 부하 분포에 대한 분석 정보를 제공한다. 가속기 활용률(Accelerator Utilization), 통신 오버헤드(Communication Overhead), 추론 지연시간(Inference Latency), 토큰 처리량(Token Throughput)은 개선된 통계적 균형(Statistical Balance)이 실제 연산 환경(Practical Computational Environment)에서 측정 가능한 이점으로 이어지는지를 보여준다.

효과적인 부하 균형이 반드시 완벽하게 균일한 전문가 활용률(Uniform Expert Utilization)을 요구하는 것은 아니다. 서로 다른 입력 분포(Input Distribution)는 실제로 서로 다른 연산 능력을 요구할 수 있으며, 과도한 균형 제약조건(Balancing Constraint)은 조건부 연산(Conditional Computation)의 이점을 약화시킬 수 있다. 따라서 성공적인 MoE 아키텍처는 의미 있는 전문가 특화를 보존하면서 충분한 작업 부하 분산(Workload Distribution)을 유지해야 한다. 이러한 접근 방식은 확장 가능한 학습(Scalable Training), 효율적인 추론(Efficient Inference), 신뢰성 높은 운영 환경 배포(Reliable Production Deployment)를 위한 기반을 확립한다.

## 20.04 Scaling MoE Models

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

전문가 혼합 모델(Mixture of Experts, MoE)의 확장(Scaling)은 개별 토큰을 처리하는 연산 비용(Computational Cost)을 비례적으로 증가시키지 않으면서 대규모 언어 모델(Large Language Model)의 학습 용량(Learning Capacity)을 증가시키기 위한 아키텍처 전략(Architectural Strategy)이다. MoE 아키텍처는 선택적 활성화(Selective Activation)를 유지하면서 사용 가능한 전문가 네트워크(Expert Network)의 수를 확장함으로써 기존 밀집 모델(Dense Model)의 확장 방식에 대한 대안을 제공하며, 연산 효율적인 생성형 인공지능(Generative AI) 시스템을 구축하기 위한 기반을 마련한다.

MoE의 근본적인 확장 원리(Scaling Principle)는 전체 매개변수 용량(Total Parameter Capacity)과 활성 매개변수 요구량(Active Parameter Requirements)을 분리하는 것이다. 밀집 아키텍처(Dense Architecture)에서는 모델 크기가 증가하면 일반적으로 각 순전파 연산(Forward Computation)에 참여하는 매개변수의 수도 증가한다. 반면 MoE 아키텍처는 모든 전문가를 동시에 활성화하지 않고도 추가적인 전문가를 도입할 수 있다. 이러한 분리를 통해 표현 용량(Representational Capacity), 연산 비용(Computational Expenditure), 메모리 요구사항(Memory Requirements)을 독립적으로 고려할 수 있다.

MoE 확장에 영향을 미치는 여러 아키텍처 차원(Architectural Dimension)에는 전문가 수(Number of Experts), 개별 전문가의 차원(Expert Dimensions), 토큰당 활성화되는 전문가 수(Activated Experts per Token), 네트워크 깊이(Network Depth), 은닉 표현 크기(Hidden Representation Size)가 포함된다. 전문가 수를 증가시키면 특화의 기회가 확대되며, 전문가 차원을 증가시키면 개별 연산 변환(Computational Transformation)의 표현 능력이 강화된다. 효과적인 확장을 위해서는 단일 아키텍처 매개변수(Parameter)를 독립적으로 극대화하기보다는 이러한 차원들을 유기적으로 조정해야 한다.

세분화된 전문가 아키텍처(Fine-Grained Expert Architecture)는 MoE 용량을 확장하기 위한 대안적인 접근 방식을 제공한다. 비교적 적은 수의 대규모 전문가를 구성하는 대신, 연산 용량(Computational Capacity)을 더 많은 소규모 전문가 네트워크로 분할한다. 여러 세분화된 전문가를 활성화하면 각 토큰에 제공되는 연산 조합(Computational Combination)의 다양성을 증가시킬 수 있으며, 연산 예산(Computational Budget)을 통제하면서 전문가 특화(Expert Specialization)를 향상시킬 가능성이 있다.

MoE 모델의 확장에는 학습 데이터 규모(Training Data Volume)와 전문가 용량(Expert Capacity) 사이의 관계를 신중하게 고려해야 한다. 전문가 수가 증가하면 각 전문가는 사용 가능한 학습 토큰(Training Token)의 더 작은 비율을 전달받을 수 있다. 토큰 노출(Token Exposure)이 충분하지 않으면 개별 전문가가 효과적인 표현을 개발하지 못할 수 있다. 따라서 대규모 MoE 학습에는 충분한 데이터 다양성(Data Diversity), 적절한 학습 기간(Training Duration), 전문가 네트워크 전반에 걸친 충분한 학습 신호(Learning Signal)가 필요하다.

MoE 아키텍처의 확장 법칙(Scaling Law)은 모델 크기(Model Size), 학습 데이터(Training Data), 연산 예산(Computational Budget), 예측 성능(Predictive Performance) 사이의 기존 관계를 확장한다. 밀집 모델의 확장과 달리 MoE 확장에서는 전체 매개변수(Total Parameters)와 활성 매개변수(Active Parameters)를 구분하고 라우팅 효율성(Routing Efficiency) 및 전문가 활용률(Expert Utilization)을 고려해야 한다. 학습 데이터, 연산 자원 또는 전문가 최적화(Expert Optimization)가 충분하지 않은 경우 전체 매개변수 용량을 증가시키더라도 성능이 비례적으로 향상되지는 않는다.

사용 가능한 전문가 수가 증가할수록 전문가 라우팅(Expert Routing)은 더욱 중요해진다. 전문가 집합이 커지면 선택 결정의 복잡성이 증가하고 추가적인 라우팅 오버헤드(Routing Overhead)가 발생할 수 있다. 계층적 라우팅(Hierarchical Routing), 그룹화된 전문가 선택(Grouped Expert Selection), 하드웨어 인식 라우팅(Hardware-Aware Routing)은 이러한 복잡성을 관리하는 데 도움을 줄 수 있다. 효과적인 라우팅 메커니즘은 의미 있는 전문가 특화를 보존하면서 예측 가능한 연산 요구사항과 효율적인 토큰 분산(Token Distribution)을 유지해야 한다.

부하 균형(Load Balancing)은 MoE 아키텍처 확장을 위한 핵심적인 요구사항이다. 전문가 집합이 증가하면 불균등한 토큰 할당(Token Allocation)으로 인해 학습 빈도(Training Frequency)와 연산 수요(Computational Demand)에 상당한 차이가 발생할 수 있다. 과부하된 전문가는 실행 병목현상(Execution Bottleneck)이 될 수 있으며, 활용률이 낮은 전문가는 모델 용량(Model Capacity)에 충분히 기여하지 못한다. 확장 가능한 균형 조정 메커니즘(Scalable Balancing Mechanism)은 특화된 표현(Specialized Representation)의 형성을 과도하게 제한하지 않으면서 작업 부하 분포(Workload Distribution)를 조절해야 한다.

전문가 병렬화(Expert Parallelism)는 대규모 MoE 모델의 전문가 네트워크를 여러 GPU 또는 특화된 인공지능 가속기(AI Accelerator)에 분산할 수 있도록 한다. 모든 전문가를 단일 장치에 저장하는 대신, 서로 다른 장치가 각기 다른 전문가 부분집합(Expert Subset)을 담당하도록 연산 자원을 구성한다. 입력 토큰은 선택된 전문가가 위치한 장치로 전송되고 처리된 후 다시 반환된다. 이러한 접근 방식은 개별 가속기의 메모리 용량 제한을 넘어 사용 가능한 매개변수 용량(Parameter Capacity)을 확장한다.

대규모 MoE 학습은 전문가 병렬화와 함께 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism)를 결합하는 경우가 많다. 데이터 병렬화는 학습 샘플을 분산시키고, 텐서 병렬화는 대규모 연산을 분할하며, 파이프라인 병렬화는 순차적인 네트워크 단계를 분산한다. 전문가 병렬화는 전문가 네트워크를 분할함으로써 이러한 기법을 보완하며, 분산된 가속기의 메모리와 연산 자원을 통합적으로 활용할 수 있도록 한다.

전문가가 다수의 연산 장치에 분산되면 통신 오버헤드(Communication Overhead)가 주요 확장 제약사항(Scaling Constraint)이 된다. 토큰 전달(Token Dispatch)과 출력 통합(Output Aggregation)은 빈번하게 전체 대 전체 통신(All-to-All Communication)을 요구하며, 가속기 간 상당한 데이터 이동(Data Movement)을 발생시킨다. 희소 연산(Sparse Computation)의 산술적 효율성을 유지하기 위해서는 고대역폭 상호연결망(High-Bandwidth Interconnect), 토폴로지 인식 전문가 배치(Topology-Aware Expert Placement), 효율적인 집단 통신(Collective Communication), 통신과 연산의 중첩(Communication-Computation Overlap)이 필수적이다.

메모리 확장성(Memory Scalability)은 비활성 전문가의 매개변수도 개별 순전파 연산에 참여하지 않는 동안 접근 가능한 상태로 유지해야 하므로 중요한 공학적 과제로 남아 있다. 학습 과정에서는 기울기(Gradient), 옵티마이저 상태(Optimizer State), 중간 활성화값(Intermediate Activation)을 위한 추가 메모리도 필요하다. 매개변수 샤딩(Parameter Sharding), 혼합 정밀도 학습(Mixed-Precision Training), 활성화 체크포인팅(Activation Checkpointing), 양자화(Quantization), 메모리 오프로딩(Memory Offloading)은 이러한 요구사항을 관리하는 데 도움을 줄 수 있지만, 각각 서로 다른 성능 절충점(Performance Trade-Off)을 수반한다.

추론 확장(Inference Scaling)은 대규모 학습과는 다른 요구사항을 도입한다. 자기회귀 생성(Autoregressive Generation) 과정에서는 상대적으로 작은 토큰 배치(Token Batch)로 인해 전문가 작업 부하가 단편화되고 가속기 활용률이 저하될 수 있다. 전문가 복제(Expert Replication), 동적 배치 처리(Dynamic Batching), 최적화된 행렬 곱셈(Optimized Matrix Multiplication), 적응형 스케줄링(Adaptive Scheduling)은 추론 처리량(Inference Throughput)을 향상시킬 수 있다. 실제 확장성(Practical Scalability)은 매개변수 접근성(Parameter Accessibility), 통신 오버헤드, 응답 지연시간(Response Latency) 사이의 균형에 달려 있다.

GShard, Switch Transformer, GLaM, Mixtral, DeepSeekMoE와 같은 대표적인 아키텍처는 조건부 연산(Conditional Computation)을 확장하기 위한 다양한 접근 방식을 보여준다. 이러한 아키텍처 설계는 전문가 수, 라우팅 세분성(Routing Granularity), 공유 구성 요소(Shared Component), 분산 실행(Distributed Execution)을 어떻게 조정하여 모델 용량을 확장할 수 있는지 보여준다. 이러한 기술 발전은 희소 확장(Sparse Scaling)을 위해 학습 알고리즘(Learning Algorithm)과 연산 인프라(Computational Infrastructure)의 공동 최적화가 필요하다는 점도 강조한다.

MoE 확장의 효과는 궁극적으로 예측 품질(Predictive Quality), 활성 매개변수 수(Active Parameter Count), 학습 효율성(Training Efficiency), 전문가 활용률, 메모리 소비량(Memory Consumption), 통신 오버헤드, 에너지 소비량(Energy Expenditure), 추론 처리량을 통해 평가해야 한다. 성공적인 확장은 단순히 전체 매개변수 수를 증가시키는 것이 아니다. 추가적인 전문가 용량을 학습 성능(Learning Performance), 연산 효율성(Computational Efficiency), 운영 확장성(Operational Scalability)의 측정 가능한 향상으로 전환해야 한다.

## 20.05 Production MoE Systems

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

운영 환경 전문가 혼합 모델 시스템(Production Mixture of Experts Systems, Production MoE Systems)은 희소 신경망 아키텍처(Sparse Neural Network Architecture)를 신뢰성 있고 확장 가능하며 경제적으로 지속 가능한 인공지능 서비스(Artificial Intelligence Service)로 전환한다. 실험적 MoE 모델(Experimental MoE Model)이 주로 예측 성능(Predictive Performance)과 연산 효율성(Computational Efficiency)을 강조하는 반면, 운영 환경(Production Environment)에서는 배포 아키텍처(Deployment Architecture), 하드웨어 활용률(Hardware Utilization), 운영 안정성(Operational Stability), 서비스 가용성(Service Availability), 작업 부하 관리(Workload Management)를 추가적으로 고려해야 한다.

운영 환경 MoE 아키텍처(Production MoE Architecture)는 모델 서빙 엔진(Model Serving Engine), 전문가 라우팅 메커니즘(Expert Routing Mechanism), 분산 가속기 자원(Distributed Accelerator Resource), 메모리 관리 시스템(Memory Management System), 통신 인프라(Communication Infrastructure), 운영 모니터링 구성 요소(Operational Monitoring Component)를 통합한다. 이러한 요소들은 독립적으로 최적화된 모듈(Module)이 아니라 상호 조정되는 하나의 연산 시스템(Computational System)으로 작동해야 한다. 개별 구성 요소에서 발생하는 비효율성(Inefficiency)은 희소 활성화(Sparse Activation)의 이론적인 연산적 이점을 저하시킬 수 있다.

하드웨어 자원 계획(Hardware Resource Planning)은 운영 환경 MoE 배포(Production MoE Deployment)를 위한 근본적인 요구사항이다. 각 토큰을 처리하는 과정에는 선택된 전문가만 참여하지만, 전체 모델 매개변수 집합(Model Parameter Set)은 접근 가능한 상태로 유지되어야 한다. 따라서 가속기 선택(Accelerator Selection)에서는 전체 메모리 용량(Total Memory Capacity), 메모리 대역폭(Memory Bandwidth), 연산 처리량(Computational Throughput), 상호연결망 성능(Interconnect Performance), 전력 소비량(Power Consumption)을 고려해야 한다. 활성 매개변수 수(Active Parameter Count)만으로는 인프라 요구사항(Infrastructure Requirements)을 결정하기에 충분하지 않다.

전문가 배치(Expert Placement)는 개별 전문가 네트워크(Expert Network)가 사용 가능한 연산 장치(Computational Device) 전반에 어떻게 분산되는지를 결정한다. 빈번하게 동시에 활성화되는 전문가들을 동일한 가속기(Accelerator) 또는 서버(Server)에 배치하면 장치 간 통신(Interdevice Communication)을 감소시킬 수 있다. 토폴로지 인식 배치(Topology-Aware Placement)는 물리적 네트워크 연결성(Physical Network Connectivity)과 통신 대역폭(Communication Bandwidth)을 추가적으로 고려한다. 효과적인 배치 전략(Placement Strategy)은 메모리 제약조건(Memory Constraint), 전문가 활용률(Expert Utilization), 통신 효율성(Communication Efficiency), 작업 부하 변동성(Workload Variability) 사이의 균형을 유지해야 한다.

운영 환경 MoE 시스템은 전문가 병렬화(Expert Parallelism)를 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism), 데이터 병렬화(Data Parallelism)와 결합하여 사용하는 경우가 많다. 이러한 상호 보완적인 기법은 매개변수 저장(Parameter Storage), 연산 작업(Computational Operation), 네트워크 단계(Network Stage), 서비스 작업 부하(Service Workload)를 가속기 클러스터(Accelerator Cluster) 전반에 분산시킨다. 적절한 병렬화 전략(Parallelization Strategy)은 모델 아키텍처(Model Architecture), 사용 가능한 하드웨어 자원(Hardware Resource), 배포 규모(Deployment Scale), 서비스 수준 성능 요구사항(Service-Level Performance Requirements)에 따라 결정된다.

효율적인 토큰 전달(Token Dispatch)과 출력 통합(Output Aggregation)은 분산 MoE 실행(Distributed MoE Execution)의 필수적인 구성 요소이다. 입력 토큰(Input Token)은 라우팅 결정(Routing Decision)에 따라 구성되고, 선택된 전문가에게 전송되어 처리된 후 원래의 연산 위치(Computational Position)로 반환되어야 한다. 최적화된 집단 통신(Optimized Collective Communication), 융합 연산 커널(Fused Computational Kernel), 그룹화된 행렬 곱셈(Grouped Matrix Multiplication), 비동기 실행(Asynchronous Execution)은 처리 오버헤드(Processing Overhead)를 감소시키고 가속기 활용률(Accelerator Utilization)을 향상시킬 수 있다.

추론 작업 부하(Inference Workload)는 일반적으로 사전 채우기(Prefill)와 디코딩(Decoding)이라고 불리는 두 가지 서로 다른 연산 단계(Computational Phase)로 구성된다. 사전 채우기는 입력 시퀀스(Input Sequence)를 처리하며, 일반적으로 효율적인 전문가 실행(Expert Execution)을 위한 더 큰 토큰 그룹(Token Group)을 제공한다. 자기회귀 디코딩(Autoregressive Decoding)은 후속 토큰을 점진적으로 생성하며, 상대적으로 작고 단편화된 전문가 작업 부하(Fragmented Expert Workload)를 발생시키는 경우가 많다. 운영 환경 서빙 엔진(Production Serving Engine)은 이러한 단계들의 서로 다른 연산 특성(Computational Characteristic)에 따라 최적화를 수행해야 한다.

동적 배치 처리(Dynamic Batching)는 여러 동시 추론 요청(Concurrent Inference Request)의 토큰을 더 큰 연산 작업 부하로 결합함으로써 운영 환경 MoE의 효율성을 향상시킨다. 연속 배치 처리(Continuous Batching)는 모든 시퀀스의 처리가 완료될 때까지 기다리지 않고 요청이 활성 처리 배치(Active Processing Batch)에 진입하거나 이탈할 수 있도록 한다. 이러한 메커니즘은 전문가 활용률과 토큰 처리량(Token Throughput)을 증가시킬 수 있지만, 스케줄링 정책(Scheduling Policy)은 개별 요청의 지연시간(Request Latency)과 서비스 공정성(Service Fairness)도 보장해야 한다.

실행 시간 부하 균형(Runtime Load Balancing)은 변화하는 요청량(Request Volume), 입력 도메인(Input Domain), 시퀀스 특성(Sequence Characteristic)으로 인해 발생하는 전문가 수요(Expert Demand)의 변동을 처리한다. 전문가 복제(Expert Replication)는 빈번하게 접근되는 전문가의 작업 부하를 여러 장치에 분산시킬 수 있으며, 적응형 스케줄링(Adaptive Scheduling)은 동등한 복제본(Equivalent Replica) 사이에서 실행을 재할당할 수 있다. 이러한 메커니즘은 연산 집중 지점(Computational Hotspot)과 과도한 지연시간 변동(Latency Variation)을 감소시키면서 모델의 학습된 라우팅 동작(Learned Routing Behavior)을 보존해야 한다.

메모리 최적화(Memory Optimization)는 운영 환경 MoE 시스템이 전문가 매개변수(Expert Parameter)와 실행 시간 추론 상태(Runtime Inference State)를 모두 수용해야 하기 때문에 특히 중요하다. 가중치 양자화(Weight Quantization)는 매개변수 저장 요구사항(Parameter Storage Requirements)을 감소시킬 수 있으며, 효율적인 키-값 캐시 관리(Key-Value Cache Management)는 시퀀스 생성(Sequence Generation) 과정에서 메모리 소비량(Memory Consumption)을 제어한다. 전문가 캐싱(Expert Caching)과 선택적 매개변수 오프로딩(Selective Parameter Offloading)은 배포 유연성(Deployment Flexibility)을 추가적으로 확장할 수 있지만, 데이터 전송 오버헤드(Data Transfer Overhead)로 인해 응답 지연시간(Response Latency)이 증가할 수 있다.

특화된 추론 프레임워크(Specialized Inference Framework)는 대규모 MoE 아키텍처를 배포하기 위한 실행 환경(Execution Environment)을 제공한다. 대표적인 기술에는 vLLM, TensorRT-LLM, SGLang, DeepSpeed-MoE 등이 포함된다. 이러한 기술의 기능은 지원되는 모델 아키텍처(Supported Model Architecture), 병렬화 방식(Parallelization Method), 양자화 형식(Quantization Format), 스케줄링 메커니즘(Scheduling Mechanism), 하드웨어 플랫폼(Hardware Platform)에 따라 서로 다르다. 따라서 프레임워크 선택(Framework Selection)은 단순한 이론적 기능 비교(Theoretical Feature Comparison)가 아니라 실제로 측정된 작업 부하 성능(Measured Workload Performance)을 기반으로 이루어져야 한다.

운영 관측 가능성(Operational Observability)은 엔지니어링 팀(Engineering Team)이 운영 환경 MoE 시스템 내부의 성능 저하(Performance Degradation)와 자원 활용 문제(Resource Utilization Problem)를 식별할 수 있도록 한다. 중요한 모니터링 지표(Monitoring Metric)에는 전문가 활성화 빈도(Expert Activation Frequency), 라우팅 분포(Routing Distribution), 가속기 메모리 활용률(Accelerator Memory Utilization), 통신 지연시간(Communication Latency), 토큰 처리량(Token Throughput), 요청 대기열 길이(Request Queue Length)가 포함된다. 첫 번째 토큰 생성까지의 시간(Time to First Token, TTFT)과 토큰 간 지연시간(Inter-Token Latency, ITL)은 생성형 인공지능 서비스(Generative AI Service)의 응답성(Responsiveness)에 대한 추가적인 분석 정보를 제공한다.

신뢰성 공학(Reliability Engineering)은 가속기 장애(Accelerator Failure), 통신 중단(Communication Interruption), 메모리 고갈(Memory Exhaustion), 전문가 실행 오류(Expert Execution Error)를 처리해야 한다. 상태 점검(Health Check), 중복 모델 인스턴스(Redundant Model Instance), 체크포인트 복구(Checkpoint Recovery), 요청 재시도(Request Retry), 제어된 트래픽 재분배(Controlled Traffic Redistribution)는 서비스 가용성(Service Availability)을 향상시킬 수 있다. 그러나 사용 불가능한 전문가를 임의의 대체 전문가로 교체하면 모델 동작(Model Behavior)이 변경될 수 있으므로, 출력 품질(Output Quality)을 보존하기 위해서는 검증된 복구 메커니즘(Validated Recovery Mechanism)이 필수적이다.

운영 환경 배포(Production Deployment)는 체계적인 모델 버전 관리(Model Version Management), 보안 제어(Security Control), 품질 보증(Quality Assurance)도 요구한다. 전문가 매개변수, 라우팅 네트워크(Routing Network), 양자화 구성(Quantization Configuration), 서빙 인프라(Serving Infrastructure)의 변경사항은 출시 전에 회귀 테스트(Regression Testing)를 거쳐야 한다. 카나리 배포(Canary Deployment)와 제어된 롤백 절차(Controlled Rollback Procedure)는 운영 위험(Operational Risk)을 감소시키며, 접근 제어(Access Control)와 감사 로그 기록(Audit Logging)은 분산 추론 환경(Distributed Inference Environment)의 안전한 관리를 지원한다.

운영 환경 MoE 시스템의 경제적 타당성(Economic Viability)은 희소 연산(Sparse Computation)을 측정 가능한 운영 비용 절감(Measurable Operational Savings)으로 전환하는 능력에 달려 있다. 인프라 도입 비용(Infrastructure Acquisition Cost), 가속기 활용률, 메모리 요구사항(Memory Requirements), 네트워크 비용(Networking Expense), 전력 소비량(Electricity Consumption), 유지보수 비용(Maintenance Cost)을 종합적으로 평가해야 한다. 처리된 100만 토큰당 비용(Cost per Million Processed Tokens)과 생성 토큰당 에너지 소비량(Energy Consumption per Generated Token)은 서로 다른 배포 구성(Deployment Configuration)을 비교할 때 유용한 평가 지표(Performance Indicator)를 제공한다.

성공적인 운영 환경 MoE 시스템은 모델 아키텍처(Model Architecture), 전문가 라우팅(Expert Routing), 희소 활성화(Sparse Activation), 부하 균형(Load Balancing), 분산 연산(Distributed Computation), 서비스 관리(Service Management) 전반에 걸친 유기적인 최적화(Coordinated Optimization)를 요구한다. 이러한 시스템의 효과는 궁극적으로 모델 품질(Model Quality), 예측 가능한 응답 지연시간(Predictable Response Latency), 지속적인 처리량(Sustained Throughput), 운영 신뢰성(Operational Reliability), 총소유비용(Total Cost of Ownership, TCO)을 통해 입증되어야 한다. 운영 환경 공학(Production Engineering)은 이론적인 희소 모델 용량(Theoretical Sparse Model Capacity)을 실용적이고 확장 가능한 인공지능 서비스(Practical and Scalable AI Service)로 전환한다.
