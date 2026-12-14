# 06. Transformer Foundations

## 06.00 Attention Mechanisms

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

어텐션 메커니즘(Attention Mechanisms)은 신경망(Neural Networks)이 입력 시퀀스(Input Sequence) 내에서 관련성이 높은 정보를 선택적으로 처리할 수 있도록 하는 트랜스포머 아키텍처(Transformer Architecture)의 핵심 연산 구성요소이다. 모든 요소를 동일하게 중요하게 처리하는 대신, 어텐션은 문맥적 관계(Contextual Relationships)에 따라 동적으로 가중치(Weights)를 할당한다. 이러한 능력은 모델이 복잡한 의존성(Dependencies)을 포착하고, 분산된 정보를 통합하며, 문맥에 민감한 표현(Context-Sensitive Representations)을 구성할 수 있도록 한다.

어텐션 메커니즘이 등장하기 이전에는 시퀀스 모델링(Sequence Modeling)이 주로 순환 신경망(Recurrent Neural Networks, RNNs)과 장단기 기억 신경망(Long Short-Term Memory, LSTM)에 의존하였다. 이러한 아키텍처는 정보를 순차적으로 처리하고 과거 정보를 은닉 상태(Hidden States)에 압축하였다. 다양한 응용 분야에서 효과적이었지만, 순환 아키텍처(Recurrent Architecture)는 장거리 의존성(Long-Range Dependencies)을 유지하고 긴 시퀀스에 대한 연산을 효율적으로 병렬화(Parallelization)하는 데 어려움이 있었다.

초기 어텐션 메커니즘은 신경망 기계 번역(Neural Machine Translation)을 위한 인코더-디코더 아키텍처(Encoder-Decoder Architecture)에 도입되었다. 기존 인코더-디코더 모델은 전체 입력 시퀀스를 고정 차원의 문맥 벡터(Context Vector)로 압축하여 정보 병목 현상(Information Bottleneck)을 발생시켰다. 어텐션은 디코더(Decoder)가 다양한 인코더 표현(Encoder Representations)에 동적으로 접근하도록 함으로써 이러한 한계를 해결하고, 긴 문장과 복잡한 언어 구조에 대한 번역 성능을 향상시켰다.

2017년 연구 논문인 "Attention Is All You Need"에서 소개된 트랜스포머 아키텍처(Transformer Architecture)는 어텐션을 시퀀스 모델링의 핵심 메커니즘으로 확립하였다. 순환 연산(Recurrence)을 어텐션 기반 정보 교환(Attention-Based Information Exchange)으로 대체함으로써 트랜스포머는 학습 과정에서 훨씬 높은 연산 병렬성(Computational Parallelism)을 구현하였다. 이러한 아키텍처의 변화는 현대 대규모 언어 모델(Large Language Models, LLMs)과 다양한 생성형 인공지능(Generative AI) 시스템의 기반을 확립하였다.

어텐션의 기본 원리는 질의(Query), 키(Key), 값(Value)이라고 불리는 세 가지 벡터 표현(Vector Representations)을 기반으로 한다. 질의는 요청하는 정보를 나타내고, 키는 해당 요청을 평가하는 기준이 되는 특성을 나타내며, 값은 정보 집계(Information Aggregation)에 활용할 수 있는 정보를 포함한다. 이러한 표현은 일반적으로 입력 또는 중간 특징 표현(Intermediate Feature Representations)에 학습 가능한 선형 변환(Trainable Linear Transformations)을 적용하여 생성된다.

어텐션 연산은 질의 벡터(Query Vector)와 키 벡터(Key Vector) 사이의 적합도(Compatibility)를 측정하는 과정에서 시작된다. 스케일드 내적 어텐션(Scaled Dot-Product Attention)에서는 해당 벡터 사이의 내적(Dot Product)을 통해 적합도를 계산한다. 계산된 어텐션 점수(Attention Scores)는 수치적 크기를 제어하기 위해 키 차원(Key Dimension)의 제곱근으로 나누어진다. 이러한 스케일링 연산(Scaling Operation)은 학습 과정에서 확률 분포(Probability Distribution)가 과도하게 집중되거나 기울기(Gradient)가 불안정해지는 현상을 방지하는 데 기여한다.

스케일링된 어텐션 점수는 이후 소프트맥스 함수(Softmax Function)를 통해 정규화된 어텐션 가중치(Normalized Attention Weights)로 변환된다. 각각의 가중치는 사용 가능한 값 벡터(Value Vector)가 최종 표현에 기여하는 상대적인 비중을 나타낸다. 어텐션 출력(Attention Output)은 값 벡터들의 가중 결합(Weighted Combination)을 통해 계산되며, 이를 통해 각 질의의 문맥적 요구사항에 따라 정보를 선택적으로 집계할 수 있다.

개별 표현에 학습된 변환(Learned Transformations)을 적용하는 기존 신경망 계층(Neural Network Layers)과 달리, 어텐션은 여러 입력 요소 사이에 동적 관계(Dynamic Relationships)를 형성한다. 이러한 관계는 고정된 매개변수(Fixed Parameters)에만 의존하지 않고 모델에 실제로 입력되는 콘텐츠(Content)에 따라 결정된다. 따라서 동일한 단어나 기호라도 서로 다른 문맥적 환경(Contextual Environments)에서 나타날 경우 상당히 다른 표현을 생성할 수 있다.

자기 어텐션(Self-Attention)은 질의(Query), 키(Key), 값(Value) 표현이 동일한 입력 시퀀스에서 생성되는 특수한 어텐션 메커니즘이다. 각각의 토큰(Token)은 접근 가능한 다른 토큰과의 관계를 평가하고 관련 문맥 정보(Contextual Information)를 자신의 표현에 통합할 수 있다. 이러한 메커니즘은 트랜스포머가 문법적 구조(Grammatical Structures), 의미적 연관성(Semantic Associations), 문맥적 의존성(Contextual Dependencies), 그리고 상당한 거리만큼 떨어진 요소 사이의 관계를 포착할 수 있도록 한다.

교차 어텐션(Cross-Attention)은 서로 다른 시퀀스 또는 정보 소스(Information Sources)에서 생성된 표현 사이의 관계를 형성한다. 일반적인 인코더-디코더 트랜스포머(Encoder-Decoder Transformer)에서는 디코더 표현이 질의를 생성하고, 인코더 출력(Encoder Outputs)이 키와 값을 제공한다. 이러한 구조는 디코더가 생성 과정에서 관련성이 높은 원본 정보를 검색할 수 있도록 하며, 기계 번역(Machine Translation), 이미지 캡셔닝(Image Captioning), 멀티모달 콘텐츠 생성(Multimodal Content Generation)과 같은 응용 분야를 지원한다.

어텐션 마스킹(Attention Masking)은 어텐션 연산에 참여할 수 있는 요소를 제어한다. 패딩 마스크(Padding Mask)는 인위적으로 추가된 패딩 토큰(Padding Tokens)이 의미 있는 표현에 영향을 미치는 것을 방지하며, 인과적 마스크(Causal Mask)는 토큰이 미래 시퀀스 위치에 접근하지 못하도록 제한한다. 인과적 마스킹(Causal Masking)은 순차적인 다음 토큰 예측(Next-Token Prediction)에 필요한 확률적 구조(Probabilistic Structure)를 유지하고 미래 정보 누출(Future Information Leakage)을 방지하므로 자기회귀 언어 모델링(Autoregressive Language Modeling)에서 특히 중요하다.

다중 헤드 어텐션(Multi-Head Attention)은 독립적으로 학습된 투영 행렬(Projection Matrices)을 통해 여러 어텐션 연산을 수행함으로써 기본적인 어텐션 메커니즘을 확장한다. 서로 다른 어텐션 헤드(Attention Heads)는 동일한 시퀀스 내에서 구문적 의존성(Syntactic Dependencies), 의미적 유사성(Semantic Similarities), 위치적 연관성(Positional Associations)과 같은 상호 보완적인 관계를 포착할 수 있다. 각각의 출력은 연결(Concatenation) 및 변환 과정을 거쳐 여러 학습된 특징 부분 공간(Feature Subspaces)의 정보를 포함하는 통합 표현(Unified Representation)으로 구성된다.

어텐션 메커니즘 자체는 입력 요소의 순차적 순서(Sequential Order)를 본질적으로 인코딩(Encoding)하지 않는다. 위치 정보(Positional Information)가 없는 경우, 제한되지 않은 자기 어텐션은 순열 등변성(Permutation Equivariance)을 가지며 시퀀스의 배열 순서를 독립적으로 구별할 수 없다. 따라서 트랜스포머 아키텍처는 위치 임베딩(Positional Embeddings), 상대적 위치 표현(Relative Position Representations), 또는 기타 위치 인코딩(Positional Encoding) 기법을 도입하여 구조적 정보(Structural Information)를 콘텐츠 의존적 어텐션 연산(Content-Dependent Attention Computation)과 통합한다.

기존의 밀집 어텐션(Dense Attention) 메커니즘은 뛰어난 표현 능력(Expressive Capabilities)에도 불구하고 상당한 연산 및 메모리 요구사항(Computational and Memory Requirements)을 발생시킨다. N개의 토큰을 포함하는 시퀀스에서 표준 자기 어텐션(Standard Self-Attention)은 약 N의 제곱에 해당하는 토큰 쌍의 관계를 평가한다. 이러한 이차 복잡도(Quadratic Complexity)는 방대한 문서, 고해상도 시각 표현(High-Resolution Visual Representations), 장시간 오디오 신호(Long-Duration Audio Signals), 그리고 많은 수의 토큰을 포함하는 기타 정보 소스를 처리할 때 어려움을 발생시킨다.

현대 어텐션 아키텍처는 희소 어텐션(Sparse Attention), 슬라이딩 윈도우 어텐션(Sliding-Window Attention), 그룹화 질의 어텐션(Grouped-Query Attention), 하드웨어 인지형 연산 알고리즘(Hardware-Aware Computational Algorithms)을 통해 이러한 한계를 해결한다. 이러한 접근 방식은 연산 오버헤드(Computational Overhead), 메모리 소비량(Memory Consumption), 추론 지연 시간(Inference Latency)을 발생시키는 서로 다른 요인을 개선하는 데 목적이 있다. 그러나 어텐션 효율성(Attention Efficiency)은 표현 품질(Representation Quality), 문맥 포괄 범위(Contextual Coverage), 수치적 안정성(Numerical Stability), 그리고 대상 응용 분야의 요구사항과 함께 평가되어야 한다.

궁극적으로 어텐션 메커니즘은 콘텐츠 의존적 정보 검색(Content-Dependent Information Retrieval)과 문맥적 표현 학습(Contextual Representation Learning)을 위한 범용 프레임워크(General Framework)를 제공한다. 그 적용 범위는 자연어 처리(Natural Language Processing)를 넘어 컴퓨터 비전(Computer Vision), 음성 인식(Speech Recognition), 과학적 모델링(Scientific Modeling), 로보틱스(Robotics), 멀티모달 인공지능(Multimodal AI)으로 확장된다. 어텐션에 대한 이해는 트랜스포머 인코더(Transformer Encoders), 디코더(Decoders), 위치 임베딩(Positional Embeddings), 아키텍처 확장(Architectural Scaling), 그리고 고도화된 생성형 인공지능 시스템(Advanced Generative AI Systems)을 학습하기 위한 개념적 기반을 확립한다.

## 06.01 Encoder Architectures

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

트랜스포머 인코더 아키텍처(Transformer Encoder Architecture)는 입력 시퀀스(Input Sequence)를 개별 요소 사이의 의미 있는 관계를 포착하는 문맥화된 표현(Contextualized Representations)으로 변환하도록 설계된다. 기존의 순차 처리 아키텍처(Sequential Processing Architecture)와 달리, 트랜스포머 인코더는 어텐션 메커니즘(Attention Mechanisms)을 활용하여 여러 위치의 정보를 동시에 통합한다. 이러한 능력은 효율적인 표현 학습(Representation Learning)을 가능하게 하며, 언어 이해(Language Understanding)와 멀티모달 정보 처리(Multimodal Information Processing)의 기반을 제공한다.

초기 트랜스포머 아키텍처(Transformer Architecture)는 인코더(Encoder)가 원본 시퀀스(Source Sequence)를 처리하고 디코더(Decoder)가 대상 시퀀스(Target Sequence)를 생성하는 인코더-디코더 프레임워크(Encoder-Decoder Framework)를 도입하였다. 인코더는 입력으로부터 추출된 의미적 정보(Semantic Information)와 구조적 정보(Structural Information)를 포함하는 중간 표현(Intermediate Representations)을 구성한다. 이러한 표현은 이후 시퀀스 생성(Sequence Generation), 분류(Classification), 정보 검색(Information Retrieval), 의미 분석(Semantic Analysis), 다양한 후속 인공지능 작업(Downstream AI Tasks)을 지원할 수 있다.

인코더 처리 파이프라인(Encoder Processing Pipeline)은 원시 정보(Raw Information)를 토큰(Token)이라고 불리는 이산적 연산 단위(Discrete Computational Units)로 변환하는 입력 토큰화(Input Tokenization)에서 시작된다. 자연어 처리(Natural Language Processing, NLP)에서 이러한 토큰은 단어(Word), 하위 단어(Subword), 문자(Character), 또는 기타 언어적 단위(Linguistic Units)를 나타낼 수 있다. 이후 각 토큰은 임베딩 계층(Embedding Layer)을 통해 연속적인 벡터 표현(Continuous Vector Representation)으로 매핑되어 신경망 연산(Neural Network Computation)에 적합한 수치적 표현(Numerical Representation)을 형성한다.

어텐션 메커니즘은 본질적으로 순차적 순서(Sequential Ordering)를 유지하지 않으므로 트랜스포머 인코더는 입력 표현(Input Representations)에 위치 정보(Positional Information)를 통합한다. 위치 임베딩(Positional Embeddings) 또는 위치 인코딩(Positional Encoding) 기법은 토큰의 위치와 시퀀스 위치 사이의 관계에 대한 정보를 제공한다. 토큰 임베딩(Token Embeddings)과 위치 정보를 결합함으로써 인코더는 동일한 토큰이 서로 다른 순서로 배열된 시퀀스를 구별할 수 있다.

일반적인 트랜스포머 인코더(Transformer Encoder)는 여러 개의 적층된 인코더 블록(Stacked Encoder Blocks)으로 구성되며, 각 블록은 자기 어텐션 메커니즘(Self-Attention Mechanism)과 위치별 순방향 신경망(Position-Wise Feedforward Neural Network)을 포함한다. 최적화 안정성(Optimization Stability)과 정보 전파(Information Propagation)를 향상시키기 위해 잔차 연결(Residual Connections)과 정규화 연산(Normalization Operations)이 도입된다. 연속적으로 적층된 인코더 블록은 초기 토큰 임베딩을 점차적으로 문맥화되고 작업 관련성이 높은 특징 표현(Task-Relevant Feature Representations)으로 변환한다.

인코더 내부의 자기 어텐션(Self-Attention)은 각 토큰이 입력 시퀀스 내에서 접근 가능한 다른 토큰과의 관계를 평가할 수 있도록 한다. 질의(Query), 키(Key), 값(Value) 표현은 학습된 선형 투영(Learned Linear Projections)을 통해 생성되며, 어텐션 가중치(Attention Weights)는 서로 다른 위치의 정보가 집계되는 방식을 결정한다. 인과적 디코더 어텐션(Causal Decoder Attention)과 달리, 일반적인 인코더 자기 어텐션(Encoder Self-Attention)은 사용 가능한 전체 입력 시퀀스에서 양방향 정보 교환(Bidirectional Information Exchange)을 허용한다.

다중 헤드 어텐션(Multi-Head Attention)은 서로 다른 학습된 특징 부분 공간(Feature Subspaces)에서 여러 어텐션 연산을 수행함으로써 인코더의 표현 능력(Representation Capabilities)을 향상시킨다. 개별 어텐션 헤드(Attention Heads)는 상호 보완적인 언어적 관계(Linguistic Relationships), 의미적 관계(Semantic Relationships), 구조적 관계(Structural Relationships), 또는 위치적 관계(Positional Relationships)를 포착할 수 있다. 각각의 출력은 연결(Concatenation) 및 투영(Projection)을 통해 통합 표현(Unified Representation)으로 변환되며, 인코더가 문맥화된 토큰 표현을 구성할 때 다양한 관점을 통합할 수 있도록 한다.

어텐션 연산(Attention Operation) 이후 각 인코더 블록은 개별 토큰 표현에 위치별 순방향 신경망(Position-Wise Feedforward Neural Network, FFN)을 독립적으로 적용한다. 이러한 구성요소는 일반적으로 특징 차원(Feature Dimension)을 확장하고, 비선형 활성화 함수(Nonlinear Activation Function)를 적용한 후, 변환된 표현을 원래의 모델 차원(Model Dimension)으로 다시 투영한다. 순방향 신경망(Feedforward Neural Network)은 표현 용량(Representational Capacity)을 증가시키고 비선형 특징 변환(Nonlinear Feature Transformation)을 지원한다.

잔차 연결(Residual Connections)은 연산 하위 계층(Computational Sublayer)의 입력을 변환된 출력에 더함으로써 정보를 보존한다. 이러한 연결은 심층 인코더 아키텍처(Deep Encoder Architecture)에서 기울기 전파(Gradient Propagation)를 원활하게 하고, 표현을 반복적으로 변환하는 과정에서 발생하는 최적화 문제(Optimization Difficulties)를 완화한다. 계층 정규화(Layer Normalization)는 개별 토큰 표현 내부의 특징 통계량(Feature Statistics)을 조절함으로써 학습 안정성(Training Stability)을 추가적으로 향상시킨다.

정규화 연산(Normalization Operations)의 배치 위치는 인코더의 최적화 동작(Optimization Behavior)에 상당한 영향을 미친다. 사후 정규화(Post-Normalization)는 잔차 덧셈(Residual Addition) 이후에 정규화를 적용하는 반면, 사전 정규화(Pre-Normalization)는 어텐션 또는 순방향 변환(Feedforward Transformation) 이전에 정규화를 적용한다. 사전 정규화는 일반적으로 기울기 전파를 개선하고 다수의 인코더 블록을 포함하는 신경망의 학습을 용이하게 하므로 심층 트랜스포머 아키텍처(Deep Transformer Architecture)에서 빈번하게 채택된다.

인코더 전용 아키텍처(Encoder-Only Architecture)는 자기회귀 디코딩(Autoregressive Decoding)을 통해 출력 시퀀스를 직접 생성하기보다는 문맥적 표현(Contextual Representations)을 구성하는 데 특화되어 있다. 트랜스포머 기반 양방향 인코더 표현(Bidirectional Encoder Representations from Transformers, BERT)은 이러한 아키텍처 패러다임(Architectural Paradigm)의 대표적인 사례이다. 마스크 언어 모델링(Masked Language Modeling, MLM)과 같은 학습 목표(Training Objectives)를 통해 인코더 전용 모델은 주변 위치의 정보를 활용하여 선택된 토큰을 복원함으로써 문맥적 관계를 학습한다.

트랜스포머 인코더는 특수화된 출력 계층(Specialized Output Layers) 또는 풀링 메커니즘(Pooling Mechanisms)을 통해 다양한 후속 응용 분야(Downstream Applications)에 적용할 수 있는 표현을 생성한다. 토큰 수준 표현(Token-Level Representations)은 개체명 인식(Named Entity Recognition)과 시퀀스 레이블링(Sequence Labeling)을 지원하며, 집계된 시퀀스 표현(Aggregated Sequence Representations)은 문서 분류(Document Classification), 의미적 유사도 추정(Semantic Similarity Estimation), 정보 검색(Information Retrieval)을 지원한다. 미세 조정(Fine-Tuning) 또는 작업별 학습(Task-Specific Training)을 통해 사전 학습된 인코더(Pretrained Encoders)는 특수한 응용 분야의 요구사항을 충족할 수 있다.

인코더 아키텍처의 적용 범위는 자연어 처리(Natural Language Processing)를 넘어 컴퓨터 비전(Computer Vision), 음성 처리(Speech Processing), 멀티모달 인공지능(Multimodal AI)으로 확장된다. 비전 트랜스포머(Vision Transformer, ViT)는 이미지 패치(Image Patches)를 토큰 시퀀스로 처리하며, 음성 인코더(Speech Encoder)는 음향 표현(Acoustic Representations)을 문맥적 특징(Contextual Features)으로 변환한다. 멀티모달 인코더(Multimodal Encoder)는 이종 정보 소스(Heterogeneous Sources)의 정보를 통합하여 교차 모달 표현 학습(Cross-Modal Representation Learning)과 의미적 정렬(Semantic Alignment)을 지원한다.

인코더의 확장성(Encoder Scalability)은 아키텍처 깊이(Architectural Depth), 임베딩 차원(Embedding Dimensions), 어텐션 헤드 구성(Attention Head Configurations), 순방향 신경망 차원(Feedforward Dimensions), 사용 가능한 연산 자원(Computational Resources)에 따라 결정된다. 기존의 밀집 자기 어텐션(Dense Self-Attention)은 시퀀스 길이에 대해 이차 연산 복잡도(Quadratic Computational Complexity)를 발생시키므로 효율적인 어텐션 메커니즘(Efficient Attention Mechanisms)과 하드웨어 인지형 구현(Hardware-Aware Implementations)의 필요성을 증가시킨다. 아키텍처 설계에서는 표현 품질(Representation Quality), 학습 효율성(Training Efficiency), 추론 지연 시간(Inference Latency), 메모리 소비량(Memory Consumption) 사이의 균형을 확보해야 한다.

궁극적으로 트랜스포머 인코더 아키텍처는 다양한 정보 영역(Information Domains)에 걸쳐 문맥적 표현 학습(Contextual Representation Learning)을 수행하기 위한 범용 연산 프레임워크(General Computational Framework)를 확립한다. 양방향 어텐션(Bidirectional Attention), 비선형 특징 변환(Nonlinear Feature Transformation), 잔차 정보 전달 경로(Residual Information Pathways), 계층적 표현 정제(Hierarchical Representation Refinement)의 결합은 수많은 현대 인공지능 시스템(Modern AI Systems)을 지원한다. 인코더 아키텍처에 대한 이해는 디코더 아키텍처(Decoder Architectures), 위치 임베딩(Positional Embeddings), 트랜스포머 확장(Transformer Scaling), 고도화된 기반 모델(Advanced Foundation Models)을 학습하기 위한 필수적인 기반을 제공한다.

## 06.02 Decoder Architectures

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

트랜스포머 디코더 아키텍처(Transformer Decoder Architecture)는 문맥 정보(Contextual Information)를 연속적인 예측(Successive Predictions)으로 변환하여 출력 시퀀스(Output Sequence)를 생성하도록 설계된다. 기존 입력의 표현을 구성하는 데 중점을 두는 인코더 아키텍처(Encoder Architecture)와 달리, 디코더 아키텍처는 조건부 생성(Conditional Generation) 또는 자기회귀 생성(Autoregressive Generation)에 특화되어 있다. 순차적 의존성(Sequential Dependencies)을 모델링하는 능력은 현대 대규모 언어 모델(Large Language Models, LLMs)과 생성형 인공지능(Generative AI) 시스템의 아키텍처 기반을 확립한다.

초기 트랜스포머 아키텍처(Transformer Architecture)는 시퀀스 간 학습(Sequence-to-Sequence Learning)을 위한 인코더-디코더 프레임워크(Encoder-Decoder Framework)의 일부로 디코더를 도입하였다. 인코더는 원본 시퀀스(Source Sequence)를 처리하며, 디코더는 이전에 생성된 토큰(Previously Generated Tokens)과 인코더 표현(Encoder Representations)을 활용하여 대상 시퀀스(Target Sequence)를 생성한다. 이러한 아키텍처의 분리(Architectural Separation)는 모델이 서로 다른 시퀀스 영역(Sequence Domains) 사이에서 정보를 변환할 수 있도록 하며, 기계 번역(Machine Translation)과 문서 요약(Document Summarization) 등의 응용 분야를 지원한다.

일반적인 트랜스포머 디코더(Transformer Decoder)는 마스킹된 자기 어텐션(Masked Self-Attention), 교차 어텐션(Cross-Attention), 위치별 순방향 신경망(Position-Wise Feedforward Neural Networks)을 포함하는 여러 개의 적층된 디코더 블록(Stacked Decoder Blocks)으로 구성된다. 잔차 연결(Residual Connections)과 정규화 연산(Normalization Operations)은 이러한 블록 전체에서 안정적인 정보 전파(Information Propagation)를 지원한다. 연속적으로 배치된 각 디코더 계층(Decoder Layer)은 과거 시퀀스 정보(Historical Sequence Information)와 사용 가능한 경우 인코더의 문맥 정보를 통합하여 중간 표현(Intermediate Representations)을 정제한다.

마스킹된 자기 어텐션(Masked Self-Attention)은 자기회귀 디코더 아키텍처(Autoregressive Decoder Architecture)의 핵심 구성요소이다. 양방향 인코더 어텐션(Bidirectional Encoder Attention)과 달리, 마스킹된 자기 어텐션은 각 토큰이 현재 위치와 이전 시퀀스 위치에만 접근하도록 제한한다. 이러한 제한은 미래 토큰(Future Tokens)이 이전 예측에 영향을 미치는 것을 방지하는 인과적 어텐션 마스크(Causal Attention Mask)를 통해 구현되며, 자기회귀 시퀀스 생성(Autoregressive Sequence Generation)에 필요한 확률적 구조(Probabilistic Structure)를 유지한다.

어텐션 연산(Attention Computation) 과정에서 디코더 표현(Decoder Representations)은 학습 가능한 투영 행렬(Trainable Projection Matrices)을 통해 질의(Query), 키(Key), 값(Value) 벡터로 변환된다. 질의와 키 사이의 적합도 점수(Compatibility Scores)는 접근 가능한 시퀀스 위치의 상대적 중요도(Relative Importance)를 결정한다. 스케일링(Scaling)과 소프트맥스 함수(Softmax Function)를 통한 정규화 이후, 생성된 어텐션 가중치(Attention Weights)는 값 벡터(Value Vectors)에 적용되어 관련 과거 정보를 포함하는 문맥적 표현(Contextual Representations)을 구성한다.

교차 어텐션(Cross-Attention)은 디코더가 인코더에서 생성된 표현(Encoder-Generated Representations)으로부터 정보를 검색할 수 있도록 한다. 이러한 메커니즘에서 질의(Query)는 디코더의 중간 표현(Intermediate Decoder Representations)에서 생성되는 반면, 키(Key)와 값(Value)은 인코더 출력(Encoder Outputs)에서 생성된다. 이러한 구성은 디코더가 각 생성 단계(Generation Step)에서 관련성이 높은 원본 정보를 동적으로 식별할 수 있도록 하며, 입력 시퀀스와 출력 시퀀스 사이의 정렬(Alignment)이 필요한 조건부 생성 작업(Conditional Generation Tasks)을 지원한다.

어텐션 연산 이후 위치별 순방향 신경망(Position-Wise Feedforward Neural Networks, FFNs)은 개별 토큰 표현(Token Representations)을 독립적으로 변환한다. 이러한 신경망은 일반적으로 내부 특징 차원(Internal Feature Dimension)을 확장하고, 비선형 활성화 함수(Nonlinear Activation Functions)를 적용한 후, 생성된 특징을 원래의 모델 차원(Model Dimension)으로 다시 투영한다. 이러한 변환은 표현 용량(Representational Capacity)을 증가시키며, 디코더 블록이 어텐션 기반 정보 집계(Attention-Based Information Aggregation)를 넘어 복잡한 관계를 학습할 수 있도록 한다.

잔차 연결(Residual Connections)과 정규화 메커니즘(Normalization Mechanisms)은 디코더의 학습 안정성(Training Stability)을 유지하는 데 중요한 역할을 수행한다. 잔차 경로(Residual Pathways)는 중간 정보를 보존하고 다수의 연산 계층(Computational Layers)에 걸쳐 기울기 전파(Gradient Propagation)를 원활하게 한다. 현대 디코더 아키텍처는 최적화 동작(Optimization Behavior)을 개선하고 더욱 깊은 신경망(Deep Neural Networks)의 구축을 지원하기 위해 사전 정규화(Pre-Normalization) 또는 제곱평균제곱근 계층 정규화(Root Mean Square Layer Normalization, RMSNorm)를 빈번하게 활용한다.

디코더 전용 트랜스포머 아키텍처(Decoder-Only Transformer Architecture)는 별도의 인코더와 기존의 인코더-디코더 교차 어텐션 메커니즘(Encoder-Decoder Cross-Attention Mechanism)을 제거한다. 대신 입력 프롬프트(Input Prompts)와 생성된 출력(Generated Outputs)은 인과적 자기 어텐션(Causal Self-Attention)을 통해 처리되는 통합 토큰 시퀀스(Unified Token Sequence) 내에서 표현된다. 이러한 아키텍처의 단순화(Architectural Simplification)는 언어 모델링(Language Modeling), 지시 수행(Instruction Following), 대화형 상호작용(Conversational Interaction), 코드 생성(Code Generation), 그리고 다양한 생성형 인공지능 응용 분야를 위한 유연한 프레임워크(Flexible Framework)를 제공한다.

일반적인 디코더 전용 언어 모델(Decoder-Only Language Models)의 학습 목표(Training Objective)는 다음 토큰 예측(Next-Token Prediction)을 기반으로 한다. 이전 토큰으로 구성된 시퀀스가 주어지면 모델은 이후에 등장할 수 있는 토큰에 대한 조건부 확률 분포(Conditional Probability Distribution)를 추정한다. 학습 과정에서는 정답 대상 시퀀스(Known Target Sequences)를 활용하여 인과적 마스킹(Causal Masking) 조건에서 여러 위치의 예측을 병렬로 계산할 수 있으며, 교차 엔트로피 손실(Cross-Entropy Loss)과 기울기 기반 학습 알고리즘(Gradient-Based Learning Algorithms)을 통해 효율적인 최적화를 수행할 수 있다.

자기회귀 추론(Autoregressive Inference) 과정에서 디코더는 각각의 새로운 예측이 이전에 생성된 콘텐츠에 의존하므로 토큰을 순차적으로 생성한다. 모델은 출력 투영 계층(Output Projection Layer)을 통해 최종 은닉 표현(Final Hidden Representation)을 어휘 로짓(Vocabulary Logits)으로 변환한다. 이러한 로짓은 확률 분포(Probability Distributions)로 변환되며, 탐욕적 디코딩(Greedy Decoding), 온도 기반 샘플링(Temperature-Based Sampling), 상위 K개 샘플링(Top-K Sampling), 핵심 집합 샘플링(Nucleus Sampling)과 같은 디코딩 전략(Decoding Strategies)을 통해 후속 토큰이 선택된다.

순차적 토큰 생성(Sequential Token Generation)은 과거 어텐션 정보를 반복적으로 처리해야 할 수 있으므로 연산상의 어려움(Computational Challenges)을 발생시킨다. 키-값 캐싱(Key-Value Caching, KV Caching)은 디코더 계층 전체에서 이전에 계산된 키와 값 표현을 저장함으로써 이러한 한계를 해결한다. 이후 생성 단계에서는 캐싱된 표현(Cached Representations)이 재사용되어 중복 연산(Redundant Computation)을 감소시키지만, 시퀀스 길이(Sequence Length)가 증가함에 따라 추가적인 메모리 요구사항(Memory Requirements)이 발생한다.

인과적 어텐션(Causal Attention)만으로는 토큰 위치(Token Position)와 상대적 거리(Relative Distance)의 모든 측면을 명시적으로 표현할 수 없으므로 위치 정보(Positional Information)는 디코더 아키텍처에서도 필수적이다. 현대 디코더는 학습된 위치 임베딩(Learned Positional Embeddings), 상대적 위치 표현(Relative Positional Representations), 또는 회전 위치 임베딩(Rotary Position Embeddings, RoPE)을 도입한다. 이러한 메커니즘은 시퀀스 순서(Sequence Ordering), 문맥적 관계(Contextual Relationships), 그리고 서로 다른 시퀀스 위치에 분산된 정보의 효과적인 처리를 지원한다.

디코더 아키텍처의 확장성(Decoder Architecture Scalability)은 모델 깊이(Model Depth), 은닉 차원(Hidden Dimensions), 어텐션 구성(Attention Configurations), 순방향 신경망 용량(Feedforward Capacity), 어휘 크기(Vocabulary Size), 연산 인프라(Computational Infrastructure)에 따라 결정된다. 현대 구현 방식은 그룹화 질의 어텐션(Grouped-Query Attention, GQA), 효율적인 어텐션 커널(Efficient Attention Kernels), 게이트 기반 순방향 신경망(Gated Feedforward Networks), 분산 연산(Distributed Computation)을 활용하여 운영 효율성(Operational Efficiency)을 향상시킨다. 아키텍처 설계에서는 생성 품질(Generation Quality), 문맥 처리 용량(Contextual Capacity), 추론 지연 시간(Inference Latency), 처리량(Throughput), 메모리 소비량(Memory Consumption) 사이의 균형을 확보해야 한다.

디코더 아키텍처의 적용 범위는 텍스트 생성(Text Generation)을 넘어 멀티모달 인공지능(Multimodal AI)으로 확장되었으며, 텍스트 표현(Textual Representations), 시각 표현(Visual Representations), 음향 표현(Acoustic Representations), 그리고 기타 표현들이 통합되거나 조건부로 연결된 생성 과정(Generation Processes)에 참여할 수 있다. 이러한 시스템은 이미지 설명(Image Descriptions), 실행 가능한 코드(Executable Code), 구조화된 응답(Structured Responses), 행동 시퀀스(Action Sequences)를 생성할 수 있다. 이러한 유연성(Flexibility)은 디코더 기반 아키텍처를 멀티모달 기반 모델(Multimodal Foundation Models)과 지능형 에이전트 시스템(Intelligent Agent Systems)의 중요한 구성요소로 자리 잡게 한다.

궁극적으로 트랜스포머 디코더 아키텍처(Transformer Decoder Architecture)는 인과적 정보 처리(Causal Information Processing)와 문맥적 예측(Contextual Prediction)을 통해 확률적 시퀀스 생성(Probabilistic Sequence Generation)을 수행하기 위한 범용 연산 프레임워크(General Computational Framework)를 제공한다. 어텐션 메커니즘(Attention Mechanisms), 비선형 변환(Nonlinear Transformations), 위치 표현(Positional Representations), 자기회귀 디코딩(Autoregressive Decoding)의 결합은 현대 생성형 인공지능의 다양한 능력(Generative AI Capabilities)을 지원한다. 디코더 아키텍처에 대한 이해는 트랜스포머 확장(Transformer Scaling), 어텐션 최적화(Attention Optimization), 사전 학습(Pretraining), 고도화된 언어 모델 시스템(Advanced Language Model Systems)을 학습하기 위한 기반을 확립한다.

## 06.03 Positional Embeddings

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

위치 임베딩(Positional Embeddings)은 입력 시퀀스(Input Sequence) 내 요소들의 순서와 구조적 관계(Structural Relationships)에 대한 정보를 제공하는 트랜스포머 아키텍처(Transformer Architecture)의 핵심 구성요소이다. 정보를 순차적으로 처리하는 순환 신경망(Recurrent Neural Networks, RNNs)과 달리, 트랜스포머는 주로 어텐션 메커니즘(Attention Mechanisms)에 의존한다. 따라서 위치 표현(Positional Representations)은 이러한 아키텍처가 시퀀스 순서(Sequence Order)를 문맥적 표현 학습(Contextual Representation Learning)에 통합할 수 있도록 한다.

위치 정보(Positional Information)의 필요성은 자기 어텐션(Self-Attention)의 수학적 특성(Mathematical Properties)에서 비롯된다. 위치 정보 또는 위치 의존적 마스킹(Position-Dependent Masking)이 없는 경우, 자기 어텐션은 순열 등변성(Permutation Equivariance)을 나타내며, 이는 입력 토큰의 배열을 변경하면 출력 표현(Output Representations)도 이에 대응하여 재배열된다는 것을 의미한다. 따라서 어텐션 메커니즘만으로는 동일한 요소가 서로 다른 순서로 배열된 시퀀스를 구별할 수 없다.

자연어 처리(Natural Language Processing, NLP)에서 토큰 순서(Token Ordering)는 문법적 구조(Grammatical Structure), 의미적 해석(Semantic Interpretation), 문맥적 의미(Contextual Meaning)에 상당한 영향을 미친다. 동일한 단어를 포함하는 문장이라도 배열 방식에 따라 완전히 다른 의미를 전달할 수 있다. 위치 임베딩은 토큰 위치(Token Positions)에 대한 수치적 표현(Numerical Representations)을 도입함으로써 이러한 요구사항을 충족하며, 트랜스포머 모델이 토큰의 정체성(Token Identity)만으로는 추론할 수 없는 구조적 관계를 구별할 수 있도록 한다.

초기 트랜스포머 아키텍처는 시퀀스 위치를 표현하기 위한 결정론적 접근 방식(Deterministic Approach)으로 사인파 위치 인코딩(Sinusoidal Positional Encoding)을 도입하였다. 이러한 방법은 서로 다른 주파수(Frequencies)에서 동작하는 사인 함수(Sine Function)와 코사인 함수(Cosine Function)를 활용하여 위치 의존적 벡터(Position-Dependent Vectors)를 생성한다. 각각의 차원(Dimension)은 특정 주파수에서 위치 정보를 포착하며, 생성된 표현이 국소적 위치 차이(Local Positional Differences)와 보다 광범위한 구조적 관계를 모두 인코딩할 수 있도록 한다.

사인파 위치 인코딩은 학습된 매개변수(Learned Parameters)가 아닌 사전 정의된 함수(Predefined Functions)를 통해 표현을 생성하므로 여러 가지 수학적 이점(Mathematical Advantages)을 제공한다. 위치 벡터(Positional Vectors) 사이의 관계는 상대적 위치 오프셋(Relative Positional Offsets)과 관련된 변환(Transformations)을 통해 표현할 수 있다. 사인파 함수는 학습 시퀀스 길이(Training Sequence Length)를 초과하는 위치에 대한 표현도 생성할 수 있지만, 성공적인 외삽(Extrapolation)은 전체 모델의 학습된 동작 특성(Learned Behavior)에 따라 결정된다.

학습형 절대 위치 임베딩(Learned Absolute Positional Embeddings)은 각 시퀀스 위치에 학습 가능한 임베딩 벡터(Trainable Embedding Vector)를 할당하는 대안적 접근 방식(Alternative Approach)이다. 이러한 벡터는 학습 과정에서 다른 모델 매개변수(Model Parameters)와 함께 최적화되며, 신경망이 학습 목표(Learning Objectives)에 적합한 위치 의존적 표현(Position-Dependent Representations)을 발견할 수 있도록 한다. 이러한 접근 방식은 트랜스포머 기반 양방향 인코더 표현(BERT)과 초기 생성형 사전 학습 트랜스포머(GPT) 모델 등의 아키텍처에서 활용된다.

절대 위치 임베딩(Absolute Positional Embeddings)은 일반적으로 트랜스포머 처리 계층(Transformer Processing Layers)에 입력되기 전에 요소별 덧셈(Element-Wise Addition)을 통해 토큰 임베딩(Token Embeddings)과 결합된다. 생성된 표현은 토큰의 정체성과 시퀀스 위치에 대한 정보를 동시에 포함한다. 그러나 학습형 절대 위치 임베딩은 일반적으로 사전 정의된 최대 시퀀스 길이(Maximum Sequence Length)에 의존하므로, 모델이 초기 학습 구성(Original Training Configuration)을 초과하는 위치를 처리해야 할 때 어려움이 발생한다.

상대적 위치 표현(Relative Positional Representations)은 시퀀스 요소 사이의 거리(Distance) 또는 방향적 관계(Directional Relationships)를 강조함으로써 절대 위치 임베딩의 일부 한계를 해결한다. 이러한 메커니즘은 개별 토큰의 위치를 식별하는 데만 의존하는 대신, 위치 오프셋(Positional Offsets)을 어텐션 연산(Attention Computation)에 통합한다. 이러한 접근 방식은 토큰의 절대적 위치(Absolute Locations)와 관계없이 토큰 사이의 관계를 보다 직접적으로 표현할 수 있도록 한다.

회전 위치 임베딩(Rotary Position Embeddings, RoPE)은 어텐션 메커니즘 내부의 질의(Query) 벡터와 키(Key) 벡터에 위치 의존적 회전(Position-Dependent Rotations)을 적용하여 위치 정보를 도입한다. 서로 다른 특징 차원(Feature Dimensions)은 토큰 위치와 관련된 사전 정의된 주파수에 따라 회전된다. 그 결과 생성되는 내적 어텐션 점수(Dot-Product Attention Scores)는 상대적 위치 관계(Relative Positional Relationships)를 포함하면서도 효율적인 벡터 기반 어텐션 연산(Vector-Based Attention Computation)을 수행할 수 있는 능력을 유지한다.

회전 위치 임베딩(RoPE)은 자기회귀 생성(Autoregressive Generation) 및 효율적인 어텐션 구현(Efficient Attention Implementations)과의 호환성(Compatibility)으로 인해 현대 디코더 전용 트랜스포머 아키텍처(Decoder-Only Transformer Architectures)에서 널리 채택되고 있다. 덧셈 기반 절대 위치 임베딩(Additive Absolute Positional Embeddings)과 달리, 회전 변환(Rotary Transformations)은 위치 관계를 어텐션 계산에 직접 통합한다. 그러나 RoPE 기반 모델을 학습 문맥 길이(Training Context Length) 이상으로 확장하려면 주파수 스케일링(Frequency Scaling)과 일반화 특성(Generalization Behavior)을 신중하게 고려해야 한다.

선형 편향 기반 어텐션(Attention with Linear Biases, ALiBi)은 거리 의존적 편향(Distance-Dependent Biases)을 어텐션 점수에 직접 도입하는 또 다른 위치 표현 접근 방식이다. 서로 다른 어텐션 헤드(Attention Heads)는 서로 다른 편향 기울기(Bias Slopes)를 활용하여 가까운 토큰이나 멀리 떨어진 토큰에 대해 다양한 선호 특성(Preferences)을 나타낼 수 있다. 이러한 메커니즘은 명시적인 위치 임베딩 테이블(Positional Embedding Tables)을 필요로 하지 않으며, 적절한 학습 조건(Training Conditions)에서 향상된 시퀀스 길이 외삽(Sequence-Length Extrapolation)을 지원할 수 있다.

서로 다른 정보 모달리티(Information Modalities)는 고유한 구조적 특성(Structural Characteristics)을 가지므로 위치 표현은 멀티모달 트랜스포머 아키텍처(Multimodal Transformer Architectures)에서도 중요하다. 비전 트랜스포머(Vision Transformers)는 이미지 패치(Image Patches)와 관련된 공간적 위치 정보(Spatial Positional Information)를 통합하며, 비디오 트랜스포머(Video Transformers)는 공간적 관계(Spatial Relationships)와 시간적 관계(Temporal Relationships)를 모두 표현할 수 있다. 음성 및 오디오 트랜스포머(Speech and Audio Transformers) 역시 음향 시퀀스(Acoustic Sequences) 전반의 시간적 의존성(Temporal Dependencies)을 유지하기 위해 위치 정보를 활용한다.

위치 표현 기법(Positional Representation Techniques)의 선택은 장문 문맥 처리 능력(Long-Context Processing Capabilities)에 상당한 영향을 미친다. 시퀀스 길이가 증가함에 따라 모델은 학습 과정에서 관찰된 분포와 상당히 다른 위치 분포(Positional Distributions)에 직면할 수 있다. 위치 보간(Position Interpolation), 주파수 재스케일링(Frequency Rescaling), 문맥 확장 학습(Context-Extension Training)은 이러한 분포 변화(Distribution Shifts)를 완화할 수 있지만, 그 효과는 아키텍처 특성(Architectural Characteristics)과 작업 요구사항(Task Requirements)에 따라 결정된다.

엔지니어링 관점(Engineering Perspective)에서 위치 임베딩 설계는 연산 오버헤드(Computational Overhead), 매개변수 요구사항(Parameter Requirements), 수치적 안정성(Numerical Stability), 메모리 소비량(Memory Consumption), 어텐션 최적화 기법(Attention Optimization Techniques)과의 호환성을 고려해야 한다. 자기회귀 추론(Autoregressive Inference) 과정에서 위치 인덱스(Positional Indices)는 캐싱된 키 및 값 표현(Cached Key and Value Representations)과 일관성을 유지해야 한다. 잘못된 위치 인덱싱(Positional Indexing)은 문맥적 관계를 손상시키고 생성 품질(Generation Quality)을 상당히 저하시킬 수 있다.

위치 표현 방법의 평가(Evaluation)는 국소적 관계(Local Relationships)를 보존하고, 장거리 의존성(Long-Range Dependencies)을 포착하며, 서로 다른 시퀀스 길이에 걸쳐 일반화(Generalization)할 수 있는 능력을 검토해야 한다. 관련 평가 접근 방식에는 언어 모델링 혼란도(Language Modeling Perplexity), 장문 문맥 정보 검색(Long-Context Information Retrieval), 시퀀스 외삽(Sequence Extrapolation), 후속 작업 성능(Downstream Task Performance)이 포함된다. 지원되는 문맥 길이(Supported Context Length)를 증가시키는 것이 사용 가능한 모든 문맥 정보(Contextual Information)의 효과적인 활용을 반드시 보장하는 것은 아니다.

궁극적으로 위치 임베딩(Positional Embeddings)과 관련 위치 인코딩 메커니즘(Positional Encoding Mechanisms)은 트랜스포머가 순서가 있는 정보(Ordered Information)를 효과적으로 처리할 수 있도록 하는 구조적 기반(Structural Foundation)을 확립한다. 절대 위치 표현에서 상대적 위치 표현, 회전 기반 접근 방식(Rotary Approaches), 어텐션 편향 기반 접근 방식(Attention-Bias Approaches)으로의 발전은 현대 기반 모델(Modern Foundation Models)의 증가하는 요구사항을 반영한다. 이러한 메커니즘에 대한 이해는 트랜스포머 확장(Transformer Scaling), 장문 문맥 아키텍처(Long-Context Architectures), 효율적인 생성형 인공지능 시스템(Efficient Generative AI Systems)을 학습하는 데 필수적이다.

## 06.04 Scaling Transformers

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image6.png){width="7.268055555555556in" height="4.845138888888889in"}

트랜스포머 확장(Scaling Transformers)은 트랜스포머 아키텍처(Transformer Architecture)의 연산 용량(Computational Capacity), 표현 능력(Representational Power), 일반화 능력(Generalization Capabilities)을 향상시키기 위한 체계적인 확장(Systematic Expansion)을 의미한다. 이러한 과정에는 모델 매개변수(Model Parameters), 학습 데이터셋 크기(Training Dataset Size), 연산 자원(Computational Resources), 지원되는 문맥 길이(Context Length)의 증가가 포함된다. 효과적인 확장은 대규모 언어 모델(Large Language Models, LLMs)과 생성형 인공지능(Generative AI) 시스템 개발의 핵심 엔지니어링 원칙(Engineering Principle)으로 자리 잡았다.

트랜스포머 아키텍처는 모듈형 구조(Modular Structure)를 기반으로 반복적인 연산 블록(Computational Blocks)을 점차적으로 대규모 신경망(Neural Networks)으로 구성할 수 있으므로 확장에 특히 적합하다. 학습 과정에서 순차적 의존성(Sequential Dependencies)을 발생시키는 순환 아키텍처(Recurrent Architecture)와 달리, 트랜스포머는 시퀀스 위치 전반에 걸쳐 광범위한 병렬 연산(Parallel Computation)을 지원한다. 이러한 특성은 현대 그래픽 처리 장치(Graphics Processing Units, GPUs)와 특수 인공지능 가속기(Specialized AI Accelerators)의 효율적인 활용을 가능하게 한다.

모델 확장(Model Scaling)은 신경망 깊이(Network Depth), 은닉 표현 너비(Hidden Representation Width), 어텐션 헤드 구성(Attention Head Configurations), 순방향 신경망 용량(Feedforward Network Capacity)을 포함하는 여러 상호 연결된 아키텍처 차원(Architectural Dimensions)을 수반한다. 신경망 깊이를 증가시키면 문맥적 표현(Contextual Representations)의 연속적인 변환이 가능해지며, 신경망 너비를 증가시키면 내부 특징(Internal Features)의 차원성이 확장된다. 효과적인 학습과 연산 효율성(Computational Efficiency)을 확보하기 위해 이러한 차원 사이의 균형을 유지해야 한다.

트랜스포머 계층(Transformer Layers)의 수를 증가시키면 모델은 계층적 정보 처리(Hierarchical Information Processing)를 통해 점차적으로 정교한 표현을 구성할 수 있다. 그러나 더욱 깊은 아키텍처는 기울기 전파(Gradient Propagation), 수치적 안정성(Numerical Stability), 연산 오버헤드(Computational Overhead)와 관련된 최적화 문제(Optimization Challenges)를 발생시킨다. 잔차 연결(Residual Connections), 정규화 기법(Normalization Techniques), 매개변수 초기화 전략(Parameter Initialization Strategies), 신중하게 설계된 학습률 스케줄(Learning Rate Schedules)은 이러한 문제를 완화하는 데 기여한다.

은닉 차원(Hidden Dimensions)을 증가시키면 개별 트랜스포머 블록(Transformer Blocks)의 표현 용량(Representational Capacity)이 확장되지만, 연산 및 메모리 요구사항(Computational and Memory Requirements)도 함께 증가한다. 어텐션 투영(Attention Projections)과 순방향 변환(Feedforward Transformations)은 차원 비율(Dimensional Ratios)이 일정하게 유지될 경우 일반적으로 은닉 차원에 대해 이차적인 매개변수 증가(Quadratic Parameter Growth)를 나타낸다. 따라서 아키텍처 너비(Architectural Width)는 사용 가능한 연산 자원과 성능 목표(Performance Objectives)에 따라 선택되어야 한다.

경험적 스케일링 법칙(Empirical Scaling Laws)은 모델 크기(Model Size), 학습 데이터 규모(Training Data Volume), 연산 자원 지출(Computational Expenditure), 예측 성능(Predictive Performance) 사이의 관계를 설명한다. 여러 연구에서는 연구 대상 범위 내에서 이러한 자원이 증가함에 따라 언어 모델링 손실(Language Modeling Loss)이 근사적인 멱법칙 관계(Power-Law Relationships)에 따라 감소하는 경우가 많다는 것을 입증하였다. 이러한 관찰 결과는 특정 성능 목표를 달성하는 데 필요한 자원을 추정하기 위한 정량적 지침(Quantitative Guidance)을 제공한다.

연산 최적 확장(Compute-Optimal Scaling)은 매개변수 수(Parameter Count)를 독립적으로 최대화하는 대신 모델 매개변수와 학습 데이터의 조화로운 확장(Coordinated Expansion)을 강조한다. 학습 데이터가 부족한 모델은 상당한 표현 용량을 보유하고 있음에도 불구하고 불충분한 학습 상태(Undertrained State)에 머무를 수 있다. 반대로 상대적으로 작은 모델을 과도하게 학습시키면 수익 체감(Diminishing Returns)이 발생할 수 있으므로, 균형 잡힌 자원 할당(Balanced Resource Allocation)은 효율적인 트랜스포머 개발에 필수적이다.

트랜스포머 아키텍처가 확장됨에 따라 학습 데이터 품질(Training Data Quality)의 중요성도 증가한다. 대규모 데이터셋(Large-Scale Datasets)은 일반화를 지원하기 위해 충분한 다양성(Diversity), 정보 포괄 범위(Informational Coverage), 언어적 복잡성(Linguistic Complexity), 도메인 관련성(Domain Relevance)을 제공해야 한다. 데이터 중복 제거(Data Deduplication), 품질 필터링(Quality Filtering), 데이터 오염 방지(Contamination Prevention), 균형 잡힌 말뭉치 구성(Balanced Corpus Construction)은 학습 효율성(Training Efficiency)을 향상시키고 암기(Memorization) 또는 바람직하지 않은 행동 패턴(Undesirable Behavioral Patterns)의 발생 위험을 감소시킨다.

트랜스포머 아키텍처의 확장에는 지원되는 문맥 길이(Supported Context Length)의 확장도 포함된다. 기존의 밀집 자기 어텐션(Dense Self-Attention)은 시퀀스 길이(Sequence Length)에 대해 이차 연산 복잡도(Quadratic Computational Complexity)를 발생시키므로 장문 문맥 처리(Long-Context Processing)에 상당한 자원 요구사항을 초래한다. 효율적인 어텐션 알고리즘(Efficient Attention Algorithms), 희소 어텐션 패턴(Sparse Attention Patterns), 위치 표현 기법(Positional Representation Techniques)은 유용한 문맥적 관계(Contextual Relationships)를 유지하면서 이러한 한계를 해결하는 데 기여한다.

대규모 트랜스포머 학습(Large-Scale Transformer Training)은 개별 가속기(Individual Accelerators)의 메모리 및 연산 용량을 초과하는 경우가 많다. 분산 학습 전략(Distributed Training Strategies)은 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism), 시퀀스 병렬화(Sequence Parallelism)를 통해 이러한 한계를 해결한다. 이러한 기법은 모델 매개변수, 연산 작업(Computational Operations), 학습 샘플(Training Samples), 또는 시퀀스 표현(Sequence Representations)을 상호 연결된 여러 처리 장치(Processing Devices)에 분산시킨다.

메모리 최적화(Memory Optimization)는 트랜스포머 확장을 위한 또 다른 필수 요구사항이다. 모델 매개변수(Model Parameters), 기울기(Gradients), 옵티마이저 상태(Optimizer States), 중간 활성화 값(Intermediate Activations)은 학습 과정에서 상당한 가속기 메모리(Accelerator Memory)를 소비한다. 혼합 정밀도 연산(Mixed-Precision Computation), 활성화 체크포인팅(Activation Checkpointing), 옵티마이저 상태 분할(Optimizer State Partitioning), 매개변수 샤딩(Parameter Sharding)은 제한된 하드웨어 환경(Constrained Hardware Environments)에서도 더욱 큰 아키텍처를 운용할 수 있도록 하지만, 일부 기법은 추가적인 연산을 발생시킨다.

희소 아키텍처 접근 방식(Sparse Architectural Approaches)은 각 토큰에 대한 연산량을 비례적으로 증가시키지 않으면서 전체 모델 용량(Total Model Capacity)을 확장하는 대안적인 확장 전략(Alternative Scaling Strategies)을 제공한다. 전문가 혼합 아키텍처(Mixture-of-Experts Architecture, MoE)는 라우팅 메커니즘(Routing Mechanisms)을 활용하여 처리 과정에서 선택된 전문가 신경망(Expert Networks)을 활성화한다. 조건부 연산(Conditional Computation)은 잠재적인 확장 효율성(Scaling Efficiency)을 향상시키지만, 전문가 부하 분산(Expert Load Balancing), 통신 오버헤드(Communication Overhead), 라우팅 안정성(Routing Stability)은 여전히 중요한 엔지니어링 고려사항이다.

대규모 아키텍처는 일반적으로 배포 과정에서 더 많은 연산 자원을 요구하므로 트랜스포머 확장은 추론 효율성(Inference Efficiency)도 고려해야 한다. 키-값 캐싱(Key-Value Caching, KV Caching), 그룹화 질의 어텐션(Grouped-Query Attention, GQA), 모델 양자화(Model Quantization), 최적화된 어텐션 커널(Optimized Attention Kernels), 분산 추론(Distributed Inference)은 운영 오버헤드(Operational Overhead)를 감소시키는 데 기여한다. 이러한 기법의 효과는 워크로드 특성(Workload Characteristics), 하드웨어 성능(Hardware Capabilities), 문맥 길이(Context Lengths), 응용 분야별 지연 시간 요구사항(Application-Specific Latency Requirements)에 따라 결정된다.

모델 규모(Model Scale)의 증가는 언어 이해(Language Understanding), 문맥 내 학습(Contextual Learning), 지식 표현(Knowledge Representation), 다양한 후속 작업(Downstream Tasks)에 대한 성능을 향상시킬 수 있다. 그러나 더욱 큰 모델이 신뢰할 수 있는 추론(Reliable Reasoning), 사실적 정확성(Factual Accuracy), 강건한 일반화(Robust Generalization)를 자동으로 보장하는 것은 아니다. 관찰되는 창발적 능력(Emergent Capabilities) 역시 평가 방법(Evaluation Methods)에 따라 달라질 수 있으므로, 실질적인 성능 향상과 측정상의 인공적 효과(Measurement Artifacts)를 구별하기 위해 체계적인 벤치마킹(Systematic Benchmarking)이 필수적이다.

연산 요구사항이 증가함에 따라 트랜스포머 확장의 경제적 및 환경적 측면(Economic and Environmental Dimensions)도 점차 중요해지고 있다. 가속기 확보(Accelerator Acquisition), 전력 소비(Electricity Consumption), 냉각 인프라(Cooling Infrastructure), 고속 네트워킹(High-Speed Networking), 운영 유지보수(Operational Maintenance)는 전체 시스템 비용(Total System Costs)을 구성한다. 따라서 지속 가능한 확장(Sustainable Scaling)을 위해서는 학습 비용(Training Expenditure), 추론 수요(Inference Demand), 에너지 효율성(Energy Efficiency), 예상 응용 가치(Expected Application Value)에 대비한 성능 향상을 평가해야 한다.

궁극적으로 트랜스포머 확장(Transformer Scaling)은 아키텍처 설계(Architectural Design), 통계적 학습(Statistical Learning), 분산 연산(Distributed Computation), 자원 최적화(Resource Optimization)를 통합하는 다차원적 엔지니어링 분야(Multidimensional Engineering Discipline)를 의미한다. 성공적인 확장을 위해서는 무분별한 모델 크기 증가보다는 상호 조율된 의사결정(Coordinated Decisions)이 필요하다. 이러한 원칙은 고도화된 어텐션 메커니즘(Advanced Attention Mechanisms), 사전 학습 파이프라인(Pretraining Pipelines), 효율적인 추론(Efficient Inference), 기반 모델(Foundation Models)의 지속적인 발전을 이해하기 위한 핵심 기반을 확립한다.

## 06.05 Transformer Ecosystem

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

트랜스포머 생태계(Transformer Ecosystem)는 트랜스포머 기반 인공지능(Transformer-Based AI)을 중심으로 발전한 아키텍처 혁신(Architectural Innovations), 소프트웨어 프레임워크(Software Frameworks), 연산 인프라(Computational Infrastructure), 사전 학습 모델(Pretrained Models), 응용 플랫폼(Application Platforms)을 포괄한다. 초기 트랜스포머 아키텍처(Transformer Architecture)가 도입된 이후, 이러한 생태계는 자연어 처리(Natural Language Processing, NLP)를 넘어 컴퓨터 비전(Computer Vision), 음성 처리(Speech Processing), 과학적 연산(Scientific Computing), 로보틱스(Robotics), 멀티모달 생성 시스템(Multimodal Generative Systems)으로 확장되었다.

트랜스포머 생태계의 아키텍처 기반(Architectural Foundation)은 인코더 전용 모델(Encoder-Only Models), 디코더 전용 모델(Decoder-Only Models), 인코더-디코더 모델(Encoder-Decoder Models)로 구성된다. 인코더 전용 아키텍처는 문맥적 표현 학습(Contextual Representation Learning)에 특화되어 있으며, 디코더 전용 아키텍처는 자기회귀 생성(Autoregressive Generation)에 중점을 둔다. 인코더-디코더 아키텍처는 조건부 시퀀스 변환(Conditional Sequence Transformation)을 지원한다. 이러한 상호 보완적인 패러다임(Complementary Paradigms)은 다양한 인공지능 응용 분야를 위한 유연한 연산 기반(Flexible Computational Foundations)을 제공한다.

BERT, RoBERTa, DeBERTa와 같은 인코더 기반 모델(Encoder-Based Models)은 양방향 문맥적 표현 학습(Bidirectional Contextual Representation Learning)의 효과를 보여준다. 이러한 아키텍처는 언어 이해(Language Understanding), 의미적 유사도 추정(Semantic Similarity Estimation), 문서 분류(Document Classification), 정보 검색(Information Retrieval), 개체명 인식(Named Entity Recognition)을 지원한다. 사전 학습된 표현(Pretrained Representations)은 미세 조정(Fine-Tuning), 특징 추출(Feature Extraction), 작업별 출력 계층(Task-Specific Output Layers)을 통해 특수한 후속 응용 분야(Downstream Applications)에 적응할 수 있다.

디코더 전용 아키텍처(Decoder-Only Architecture)는 GPT, Llama, Mistral, Qwen 모델 계열(Model Families)을 포함하는 수많은 현대 대규모 언어 모델(Large Language Models, LLMs)의 기반을 형성한다. 이러한 아키텍처는 일관성 있는 시퀀스(Coherent Sequences)를 생성하기 위해 인과적 어텐션(Causal Attention)과 자기회귀 예측(Autoregressive Prediction)을 활용한다. 그 능력은 대화형 상호작용(Conversational Interaction), 문서 생성(Document Generation), 소프트웨어 개발(Software Development), 수학적 문제 해결(Mathematical Problem-Solving), 지시 수행(Instruction Following), 도구 지원 인공지능 워크플로(Tool-Assisted AI Workflows)로 확장된다.

T5, BART, 다국어 시퀀스 간 모델(Multilingual Sequence-to-Sequence Models)과 같은 인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 입력 정보를 대상 시퀀스(Target Sequence)로 변환하기 위한 특화된 프레임워크(Specialized Frameworks)를 제공한다. 표현 학습(Representation Learning)과 조건부 생성(Conditional Generation)을 분리하는 구조는 기계 번역(Machine Translation), 문서 요약(Summarization), 질의응답(Question Answering), 구조화된 정보 변환(Structured Information Transformation)을 지원한다. 이러한 아키텍처는 원본 표현(Source Representations)과 대상 표현(Target Representations) 사이의 명시적인 관계(Explicit Relationships)가 필요한 응용 분야에서 여전히 중요한 가치를 가진다.

트랜스포머 생태계는 오픈소스 소프트웨어 프레임워크(Open-Source Software Frameworks)와 모델 저장소(Model Repositories)의 발전을 통해 상당히 확장되었다. PyTorch, TensorFlow, JAX, Hugging Face Transformers는 트랜스포머 아키텍처의 구현(Implementation), 학습(Training), 평가(Evaluation), 배포(Deployment)를 위한 연산 추상화(Computational Abstractions)를 제공한다. 표준화된 인터페이스(Standardized Interfaces)는 상호운용성(Interoperability)을 향상시키며, 연구자와 엔지니어가 사전 학습 모델, 토크나이저(Tokenizers), 구성 파일(Configuration Files), 최적화 기법(Optimization Techniques)을 재사용할 수 있도록 한다.

사전 학습 모델 저장소(Pretrained Model Repositories)는 조직이 모든 아키텍처를 처음부터 학습시키는 대신 기존 기반 모델(Foundation Models)을 활용할 수 있도록 함으로써 개발 프로세스(Development Process)를 변화시켰다. 전이 학습(Transfer Learning), 지도 미세 조정(Supervised Fine-Tuning), 매개변수 효율적 미세 조정(Parameter-Efficient Fine-Tuning, PEFT)은 범용 모델(General-Purpose Models)을 특수한 도메인(Specialized Domains)에 적응시키기 위한 실용적인 메커니즘(Practical Mechanisms)을 제공한다. 이러한 접근 방식은 개발 비용(Development Costs)을 감소시키면서 실험(Experimentation)과 응용 시스템 통합(Application Integration)을 가속화한다.

대규모 트랜스포머 개발(Large-Scale Transformer Development)은 방대한 학습 워크로드(Training Workloads)를 지원할 수 있는 분산 연산 인프라(Distributed Computational Infrastructure)에 의존한다. 그래픽 처리 장치(Graphics Processing Units, GPUs), 텐서 처리 장치(Tensor Processing Units, TPUs), 고대역폭 메모리(High-Bandwidth Memory, HBM), 고속 상호연결 기술(High-Speed Interconnects)은 모델 확장(Model Scaling)을 위한 물리적 기반(Physical Foundation)을 제공한다. 분산 학습 프레임워크(Distributed Training Frameworks)는 여러 처리 장치에 걸쳐 연산 작업(Computational Operations), 매개변수 저장(Parameter Storage), 기울기 동기화(Gradient Synchronization), 통신(Communication)을 조율한다.

추론 최적화(Inference Optimization)는 트랜스포머 생태계의 또 다른 주요 구성요소이다. 플래시 어텐션(FlashAttention), 키-값 캐싱(Key-Value Caching, KV Caching), 양자화(Quantization), 추측 디코딩(Speculative Decoding), 연속 배치 처리(Continuous Batching)와 같은 기술은 모델 배포 과정에서 연산 효율성(Computational Efficiency)을 향상시킨다. vLLM과 TensorRT-LLM 등의 추론 엔진(Inference Engines)은 특화된 최적화 기법(Specialized Optimization Techniques)을 통합하여 확장 가능한 모델 서빙(Scalable Model Serving), 지연 시간 감소(Latency Reduction), 효율적인 가속기 활용(Efficient Accelerator Utilization)을 지원한다.

트랜스포머 생태계는 기존 어텐션의 한계(Conventional Attention Limitations)를 극복하기 위해 설계된 고도화된 아키텍처 혁신(Advanced Architectural Innovations)도 포함한다. 희소 어텐션(Sparse Attention), 슬라이딩 윈도우 어텐션(Sliding-Window Attention), 그룹화 질의 어텐션(Grouped-Query Attention, GQA), 전문가 혼합 아키텍처(Mixture-of-Experts Architecture, MoE)는 연산 확장(Computational Scaling)을 위한 대안적인 접근 방식을 제공한다. 이러한 혁신은 장문 문맥 처리(Long-Context Processing), 메모리 소비량(Memory Consumption), 조건부 연산(Conditional Computation), 기반 모델의 증가하는 운영 요구사항(Operational Requirements)과 관련된 문제를 해결한다.

멀티모달 트랜스포머(Multimodal Transformers)는 텍스트 표현(Textual Representations), 시각 표현(Visual Representations), 음향 표현(Acoustic Representations), 기타 정보 표현을 통합함으로써 생태계의 범위를 확장한다. 비전 트랜스포머(Vision Transformers, ViTs)는 이미지를 패치 시퀀스(Patch Sequences)로 처리하며, 비전-언어 아키텍처(Vision-Language Architectures)는 시각적 특징(Visual Features)과 언어적 표현(Linguistic Representations) 사이의 관계를 형성한다. 멀티모달 기반 모델(Multimodal Foundation Models)은 이러한 능력을 결합하여 이미지 이해(Image Understanding), 음성 상호작용(Speech Interaction), 비디오 분석(Video Analysis), 교차 모달 콘텐츠 생성(Cross-Modal Content Generation)을 지원한다.

트랜스포머와 외부 지식 시스템(External Knowledge Systems)의 통합은 검색 증강 생성(Retrieval-Augmented Generation, RAG)과 같은 추가적인 아키텍처 패러다임(Architectural Paradigms)을 확립하였다. 임베딩 모델(Embedding Models), 벡터 데이터베이스(Vector Databases), 문서 처리 파이프라인(Document Processing Pipelines), 검색 메커니즘(Retrieval Mechanisms)은 관련성이 높은 문맥 정보(Contextual Information)를 제공함으로써 사전 학습된 언어 모델(Pretrained Language Models)을 보완한다. 이러한 구성요소는 지식의 한계(Knowledge Limitations)를 해결하는 데 기여하며, 외부 정보(External Information)에 대한 접근이 필요한 도메인 특화 응용 분야(Domain-Specific Applications)를 지원한다.

에이전트형 인공지능 시스템(Agentic AI Systems)은 언어 모델(Language Models)을 계획 메커니즘(Planning Mechanisms), 메모리 시스템(Memory Systems), 외부 도구(External Tools), 실행 환경(Execution Environments)과 통합함으로써 트랜스포머 생태계를 더욱 확장한다. 트랜스포머 기반 모델(Transformer-Based Models)은 지시사항(Instructions)을 해석하고, 구조화된 행동(Structured Actions)을 생성하며, 다단계 워크플로(Multistep Workflows)를 조율할 수 있다. 그러나 신뢰할 수 있는 에이전트 개발(Reliable Agent Development)을 위해서는 명시적인 검증(Explicit Validation), 권한 관리(Permission Management), 실행 모니터링(Execution Monitoring), 적절한 안전 제어(Safety Controls)가 필요하다.

평가(Evaluation)와 운영 거버넌스(Operational Governance)는 성숙한 트랜스포머 생태계(Mature Transformer Ecosystem)의 필수 구성요소이다. 벤치마킹 프레임워크(Benchmarking Frameworks)는 예측 성능(Predictive Performance), 생성 품질(Generation Quality), 사실적 정확성(Factual Accuracy), 강건성(Robustness), 연산 효율성(Computational Efficiency)을 평가한다. 대규모 언어 모델 운영(Large Language Model Operations, LLMOps)은 모델 버전 관리(Model Version Management), 프롬프트 평가(Prompt Evaluation), 배포 모니터링(Deployment Monitoring), 보안 평가(Security Assessment), 지속적인 성능 검증(Continuous Performance Validation)을 통해 기존 기계 학습 운영(Machine Learning Operations, MLOps)의 범위를 확장한다.

트랜스포머 생태계의 경제적 구조(Economic Structure)는 반도체 제조업체(Semiconductor Manufacturers), 클라우드 인프라 제공업체(Cloud Infrastructure Providers), 기반 모델 개발업체(Foundation Model Developers), 오픈소스 커뮤니티(Open-Source Communities), 응용 프로그램 개발업체(Application Developers)를 포괄한다. 가중치 공개 모델(Open-Weight Models)과 독점 서비스(Proprietary Services)는 접근성(Accessibility), 맞춤화(Customization), 지식재산권 관리(Intellectual Property Management), 상용화(Commercialization)에 대해 서로 다른 접근 방식을 제공한다. 이러한 모델과 서비스의 공존(Coexistence)은 연구(Research), 기업(Enterprise), 산업 환경(Industrial Environments) 전반에서 다양한 개발 경로(Development Pathways)를 형성한다.

궁극적으로 트랜스포머 생태계(Transformer Ecosystem)는 단일 신경망 아키텍처(Single Neural Network Architecture)가 아니라 상호 연결된 기술 환경(Interconnected Technological Environment)을 의미한다. 이러한 생태계의 지속적인 발전(Continued Evolution)은 모델 설계(Model Design), 어텐션 메커니즘(Attention Mechanisms), 연산 인프라(Computational Infrastructure), 학습 방법론(Training Methodologies), 추론 최적화(Inference Optimization), 응용 시스템 엔지니어링(Application Engineering)의 조화로운 발전에 의존한다. 이러한 생태계에 대한 이해는 고도화된 어텐션 아키텍처(Advanced Attention Architectures), 확장 가능한 사전 학습(Scalable Pretraining), 모델 적응(Model Adaptation), 차세대 생성형 인공지능 시스템(Next-Generation Generative AI Systems)을 학습하기 위한 핵심 기반을 확립한다.
