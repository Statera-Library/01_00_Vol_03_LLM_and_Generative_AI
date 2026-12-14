# 19. BERT and Encoder Models

## 19.00 Encoder Model Foundations

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

인코더 모델(Encoder Model)은 입력 데이터(Input Data)를 의미 있는 문맥적 표현(Contextual Representation)으로 변환하도록 설계된 신경망 아키텍처(Neural Network Architecture)의 기본적인 유형이다. 주로 후속 토큰(Token)을 예측하는 데 집중하는 자기회귀 생성 모델(Autoregressive Generative Model)과 달리, 인코더 모델은 입력 시퀀스(Input Sequence) 내부의 의미적, 구문적, 구조적 관계를 이해하는 데 중점을 둔다. 주요 목적은 후속 지능형 작업(Downstream Intelligent Task)을 지원하는 정보가 풍부한 내부 표현(Internal Representation)을 구축하는 것이다.

인코더 모델의 발전은 자연어 처리(Natural Language Processing) 분야에서 표현 학습(Representation Learning)이 진화해 온 과정을 반영한다. 전통적인 접근 방식은 수작업으로 설계된 특징(Handcrafted Feature), 통계적 언어 모델(Statistical Language Model), 정적 단어 임베딩(Static Word Embedding)에 의존하였다. 이러한 기술은 특정 언어적 특성을 포착할 수 있었지만, 문맥에 따라 달라지는 의미를 표현하는 데 한계가 있었다. 현대적인 신경망 인코더(Neural Encoder)는 주변 정보에 따라 동적으로 표현을 구축함으로써 이러한 한계를 해결한다.

트랜스포머 기반 인코더 모델(Transformer-based Encoder Model)의 근본적인 특징은 양방향 문맥 처리(Bidirectional Contextual Processing)이다. 인코더는 정보의 흐름을 이전 토큰으로 제한하는 대신, 일반적으로 각 토큰이 앞뒤에 위치한 토큰들과 상호작용할 수 있도록 한다. 이러한 능력을 통해 모델은 전체 입력 시퀀스에 걸친 문맥적 의존성(Contextual Dependency)을 포착하고, 모호한 표현(Ambiguous Expression), 문법적 구조(Grammatical Structure), 의미적 관계(Semantic Relationship)를 해석하는 능력을 향상시킨다.

트랜스포머 인코더(Transformer Encoder)는 많은 현대적 언어 이해 시스템(Language Understanding System)의 아키텍처 기반을 제공한다. 이는 다중 헤드 자기 어텐션(Multi-Head Self-Attention), 위치별 순방향 신경망(Position-wise Feedforward Neural Network), 잔차 연결(Residual Connection), 정규화 메커니즘(Normalization Mechanism)을 포함하는 여러 연산 계층(Computational Layer)이 적층된 구조로 구성된다. 이러한 구성 요소들은 안정적인 정보 전파(Information Propagation)를 유지하면서 초기 토큰 임베딩(Token Embedding)을 점진적으로 더욱 정교한 문맥적 표현으로 변환한다.

자기 어텐션(Self-Attention)은 인코더 모델이 입력 시퀀스의 구성 요소들 사이에서 어떤 요소들이 서로 가장 관련성이 높은지를 판단할 수 있도록 한다. 각 토큰 표현은 질의(Query), 키(Key), 값(Value) 벡터로 투영(Projection)되며, 이를 통해 토큰 쌍 사이의 어텐션 점수(Attention Score)를 계산한다. 계산된 가중 결합(Weighted Combination)은 시퀀스 전체의 문맥 정보를 통합하여 모델이 지역적 언어 패턴(Local Linguistic Pattern)과 장거리 의미적 의존성(Long-Range Semantic Dependency)을 모두 포착할 수 있도록 한다.

다중 헤드 어텐션(Multi-Head Attention)은 서로 다른 표현 부분 공간(Representation Subspace)에서 여러 어텐션 연산이 동시에 수행되도록 함으로써 이러한 메커니즘을 확장한다. 개별 어텐션 헤드(Attention Head)는 구문(Syntax), 의미적 유사성(Semantic Similarity), 개체 연관성(Entity Association), 위치적 의존성(Positional Dependency)과 관련된 상호 보완적 관계를 포착할 수 있다. 이러한 헤드들의 결합된 출력은 단일 어텐션 메커니즘보다 풍부한 문맥적 표현을 제공하지만, 각각의 헤드가 반드시 명확하게 식별 가능한 언어적 역할을 학습하는 것은 아니다.

입력 표현(Input Representation)은 인코더 아키텍처의 또 다른 핵심 구성 요소이다. 텍스트는 먼저 토큰화(Tokenization) 과정을 통해 토큰 또는 하위 단어 단위(Subword Unit)로 분할되며, 이후 각 토큰은 연속적인 임베딩 벡터(Continuous Embedding Vector)로 매핑(Mapping)된다. 자기 어텐션 자체는 토큰의 위치를 본질적으로 구분하지 못하므로, 시퀀스의 순서를 보존하기 위해 위치 정보(Positional Information)가 추가된다. 일부 아키텍처에서는 여러 입력 시퀀스를 구분하기 위해 세그먼트 임베딩(Segment Embedding)을 추가적으로 사용한다.

인코더 모델은 각 단어에 영구적으로 고정된 표현을 할당하는 대신 문맥화된 임베딩(Contextualized Embedding)을 생성한다. 따라서 서로 다른 문장에 등장하는 동일한 단어라도 주변 문맥에 따라 상당히 다른 내부 표현을 생성할 수 있다. 이러한 특성을 통해 인코더는 기존의 정적 단어 임베딩 방식보다 어휘적 모호성(Lexical Ambiguity), 문맥적 변화(Contextual Variation), 도메인 특화 용어(Domain-Specific Terminology)를 더욱 효과적으로 처리할 수 있다.

자기지도 학습(Self-Supervised Learning)은 많은 인코더 모델의 주요 학습 기반을 제공한다. 대규모의 수작업 주석 데이터셋(Manually Annotated Dataset)을 요구하는 대신, 자기지도 학습 목적 함수(Self-Supervised Learning Objective)는 대규모 비라벨링 텍스트(Unlabeled Text)로부터 지도 신호(Supervisory Signal)를 직접 도출한다. 인코더 모델은 누락된 정보를 복원하거나 의미 있는 관계를 구별하는 방법을 학습함으로써, 이후 특화된 작업에 적용할 수 있는 전이 가능한 언어적 표현(Transferable Linguistic Representation)을 획득한다.

마스크 언어 모델링(Masked Language Modeling, MLM)은 양방향 인코더 아키텍처와 관련된 대표적인 자기지도 학습 목적 함수이다. 선택된 입력 토큰을 마스킹(Masking)하거나 다른 방식으로 변경한 후, 모델은 사용 가능한 문맥을 활용하여 해당 토큰의 원래 정체성을 복원하도록 학습한다. 이러한 접근 방식은 인코더가 양방향 정보를 통합하고, 문법적 일관성(Grammatical Consistency)과 의미적 정합성(Semantic Coherence)을 포착하는 내부 표현을 개발하도록 유도한다.

일반적으로 BERT라고 알려진 트랜스포머 기반 양방향 인코더 표현(Bidirectional Encoder Representations from Transformers)은 현대적인 인코더 기반 언어 이해(Encoder-based Language Understanding)의 중요한 기반을 확립하였다. BERT는 대규모 자기지도 사전학습(Self-Supervised Pretraining)과 작업별 미세조정(Task-Specific Fine-Tuning)을 결합함으로써 다양한 자연어 처리 벤치마크(Natural Language Processing Benchmark)의 성능을 향상시킬 수 있음을 입증하였다. 이러한 성공은 개별 작업에 특화된 독립적인 학습 아키텍처에서 재사용 가능한 사전학습 언어 모델(Pretrained Language Model)로의 전환을 가속화하였다.

전이 학습(Transfer Learning)은 사전학습된 인코더 모델이 처음부터 전체 학습을 수행하지 않고도 다양한 후속 응용 분야(Downstream Application)를 지원할 수 있도록 한다. 분류(Classification), 토큰 라벨링(Token Labeling), 회귀(Regression), 추출형 질의응답(Extractive Question Answering)을 수행하기 위해 문맥적 표현에 작업별 예측 헤드(Task-Specific Prediction Head)를 연결할 수 있다. 연산 자원(Computational Resource)과 응용 요구사항(Application Requirement)에 따라 인코더의 매개변수(Parameter) 전체를 미세조정하거나, 일부만 갱신하거나, 동결된 특징 추출기(Frozen Feature Extractor)로 유지할 수 있다.

인코더의 출력(Encoder Output)은 서로 다른 세분화 수준(Granularity Level)에서 활용될 수 있다. 토큰 수준 표현(Token-Level Representation)은 개체명 인식(Named Entity Recognition, NER)과 같은 응용 분야를 지원하며, 시퀀스 수준 표현(Sequence-Level Representation)은 문서 분류(Document Classification)와 감성 분석(Sentiment Analysis)을 지원한다. 풀링 메커니즘(Pooling Mechanism)은 토큰 표현들을 고정 차원 벡터(Fixed-Dimensional Vector)로 집계하지만, 효과적인 의미적 유사성 측정(Semantic Similarity Measurement)을 위해서는 일반적으로 기존 언어 모델 사전학습을 넘어서는 적절한 학습 목적 함수가 필요하다.

현대적인 인코더 모델은 의미 기반 검색(Semantic Search), 정보 검색(Information Retrieval), 추천 시스템(Recommendation System), 검색 증강 생성(Retrieval-Augmented Generation, RAG)을 위한 중요한 기반 기술도 제공한다. 특화된 인코더(Specialized Encoder)는 질의(Query)와 문서(Document)를 비교 가능한 벡터 표현(Vector Representation)으로 변환하여 효율적인 유사도 기반 검색(Similarity-Based Retrieval)을 가능하게 한다. 이후 교차 인코더(Cross-Encoder)는 더욱 풍부한 문맥적 상호작용을 통해 질의와 문서 사이의 관계를 평가함으로써, 독립적으로 인코딩된 표현의 확장성(Scalability)을 보완할 수 있다.

이러한 장점에도 불구하고 인코더 아키텍처는 연산 복잡도(Computational Complexity), 최대 시퀀스 길이(Maximum Sequence Length), 학습 데이터 품질(Training Data Quality), 도메인 일반화(Domain Generalization)와 관련된 한계에 직면한다. 기존의 전체 자기 어텐션(Full Self-Attention)은 시퀀스 길이에 대해 이차적으로 증가하는 연산량과 어텐션 점수 저장 요구사항(Attention Score Storage Requirement)을 발생시킨다. 효율적인 어텐션 메커니즘(Efficient Attention Mechanism), 모델 압축(Model Compression), 아키텍처 최적화(Architecture Optimization)는 유용한 표현 능력을 유지하면서 이러한 비용을 감소시킬 수 있다.

인코더 모델의 지속적인 발전은 개선된 사전학습 전략(Pretraining Strategy), 매개변수 공유(Parameter Sharing), 문장 수준 표현 학습(Sentence-Level Representation Learning), 효율적인 배포 아키텍처(Deployment Architecture)를 포괄한다. RoBERTa, ALBERT, 문장 트랜스포머(Sentence Transformers)와 같은 모델들은 이러한 목표를 달성하기 위한 상호 보완적인 접근 방식을 보여준다. 이러한 발전은 인코더 모델을 현대 인공지능 생태계(Modern AI Ecosystem)의 필수 구성 요소로 확립하며, 언어 이해(Language Understanding), 지식 검색(Knowledge Retrieval), 표현 학습(Representation Learning), 생성형 지능(Generative Intelligence)을 서로 연결한다.

## 19.01 BERT Architecture

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

일반적으로 BERT라고 알려진 트랜스포머 기반 양방향 인코더 표현(Bidirectional Encoder Representations from Transformers)은 2018년 구글(Google) 연구진에 의해 소개된 사전학습 언어 모델 아키텍처(Pretrained Language Model Architecture)이다. 이는 심층 양방향 문맥 표현 학습(Deep Bidirectional Contextual Representation Learning)을 통해 자연어 이해(Natural Language Understanding, NLU)를 향상시키도록 설계되었다. 기존의 자기회귀 언어 모델(Autoregressive Language Model)과 달리, BERT는 이전 토큰과 이후 토큰의 정보를 모두 처리하여 언어적 문맥(Linguistic Context)을 종합적으로 해석할 수 있도록 한다.

BERT 아키텍처(BERT Architecture)는 완전한 인코더-디코더 구조(Encoder-Decoder Structure)를 포함하는 대신 트랜스포머 인코더 계층(Transformer Encoder Layer)만으로 구성된다. 각 인코더 계층은 양방향 자기 어텐션(Bidirectional Self-Attention)과 순방향 변환(Feedforward Transformation)을 통해 전체 입력 시퀀스(Input Sequence)를 처리한다. BERT는 여러 인코더 계층을 적층함으로써 어휘 정보(Lexical Information), 문법적 구조(Grammatical Structure), 의미적 관계(Semantic Relationship), 문맥적 의존성(Contextual Dependency)을 포착하는 계층적 표현(Hierarchical Representation)을 점진적으로 개발한다.

초기 BERT 아키텍처는 BERT Base와 BERT Large라는 두 가지 주요 구성(Configuration)으로 소개되었다. BERT Base는 12개의 트랜스포머 인코더 계층, 768차원의 은닉 차원(Hidden Dimension), 12개의 어텐션 헤드(Attention Head)로 구성되며, 약 1억 1천만 개의 매개변수(Parameter)를 포함한다. BERT Large는 24개의 인코더 계층, 1,024차원의 은닉 차원, 16개의 어텐션 헤드로 구성되며, 약 3억 4천만 개의 매개변수와 더욱 높은 표현 능력(Representational Capacity)을 제공한다.

BERT의 입력 처리(Input Processing)는 사전에 정의된 어휘 집합(Vocabulary)을 사용하여 텍스트를 단어 및 하위 단어 단위(Subword Unit)로 분해하는 워드피스 토큰화(WordPiece Tokenization)에서 시작된다. 하위 단어 토큰화(Subword Tokenization)는 모델이 익숙한 토큰 단위의 조합을 통해 희귀 단어(Uncommon Word), 형태론적 변형(Morphological Variation), 이전에 관찰되지 않은 표현을 나타낼 수 있도록 한다. 초기 영어 BERT 모델은 약 30,000개의 토큰으로 구성된 어휘 집합을 사용하여 언어적 포괄성(Linguistic Coverage)과 연산 효율성(Computational Efficiency) 사이의 균형을 유지한다.

BERT의 입력 표현(Input Representation)은 토큰 임베딩(Token Embedding), 위치 임베딩(Positional Embedding), 세그먼트 임베딩(Segment Embedding)을 원소별 덧셈(Element-wise Addition)을 통해 결합한다. 토큰 임베딩은 개별 어휘 요소를 표현하고, 위치 임베딩은 시퀀스 내부에서 각 토큰의 위치를 인코딩하며, 세그먼트 임베딩은 서로 다른 입력 문장을 구분한다. 이렇게 생성된 벡터는 정규화(Normalization)와 드롭아웃(Dropout)을 거친 후 첫 번째 트랜스포머 인코더 계층에 전달되는 초기 표현(Initial Representation)을 제공한다.

BERT는 구조화된 입력 처리(Structured Input Processing)와 후속 응용 분야(Downstream Application)를 지원하기 위해 특수 토큰(Special Token)을 포함한다. [CLS]로 표현되는 분류 토큰(Classification Token)은 입력 시퀀스의 시작 부분에 배치되며, [SEP]로 표현되는 구분 토큰(Separator Token)은 시퀀스의 경계를 식별한다. 추가적인 특수 토큰은 패딩(Padding), 마스킹(Masking), 미등록 어휘 요소(Unknown Vocabulary Element)를 지원한다. 이러한 특수 토큰을 통해 통합 아키텍처(Unified Architecture)는 개별 문장과 문장 쌍(Sentence Pair)을 모두 처리할 수 있다.

다중 헤드 자기 어텐션(Multi-Head Self-Attention)은 각 BERT 인코더 계층 내부의 핵심 연산 메커니즘(Computational Mechanism)을 구성한다. 입력 표현은 학습된 선형 투영(Learned Linear Projection)을 통해 질의(Query), 키(Key), 값(Value) 벡터로 변환된다. 스케일링된 내적 어텐션(Scaled Dot-Product Attention)은 토큰 사이의 문맥적 관계를 계산하며, 여러 어텐션 헤드는 서로 다른 표현 부분 공간(Representation Subspace)을 동시에 탐색한다. 각 헤드의 출력은 연결(Concatenation)된 후 원래의 은닉 차원으로 투영된다.

인과적 트랜스포머 아키텍처(Causal Transformer Architecture)와 달리, BERT는 일반적으로 입력 시퀀스 내부의 패딩되지 않은 모든 토큰(Non-Padding Token) 사이에서 어텐션 연산을 허용한다. 이러한 제한 없는 문맥적 상호작용(Contextual Interaction)을 통해 각 토큰은 양방향의 정보를 통합할 수 있다. 결과적으로 모호한 단어(Ambiguous Word)는 주변 표현에 따라 해석될 수 있으며, 순차적 정보 전파(Sequential Information Propagation)에만 의존하지 않고도 멀리 떨어진 언어적 요소 사이의 관계를 포착할 수 있다.

각 트랜스포머 인코더 계층은 모든 토큰의 문맥적 표현(Contextual Representation)을 독립적으로 변환하는 위치별 순방향 신경망(Position-wise Feedforward Neural Network)을 포함한다. 초기 BERT 아키텍처에서 이 신경망은 은닉 차원을 기존 크기의 4배로 확장한 후 다시 원래 크기로 투영한다. 일반적으로 GELU라고 알려진 가우시안 오차 선형 유닛(Gaussian Error Linear Unit)은 복잡한 특징 학습(Feature Learning)을 지원하는 비선형 변환 능력(Nonlinear Transformation Capability)을 제공한다.

잔차 연결(Residual Connection)과 계층 정규화(Layer Normalization)는 BERT의 학습 안정성(Training Stability)에 크게 기여한다. 잔차 연결은 하위 계층(SubLayer)의 입력을 해당 출력에 더함으로써 이전 연산 단계의 정보를 보존한다. 초기 BERT 구현(Implementation)은 이러한 잔차 덧셈(Residual Addition) 이후에 계층 정규화를 적용한다. 드롭아웃 정규화(Dropout Regularization)와 함께 이러한 메커니즘은 대규모 학습(Large-Scale Training) 과정에서 기울기 전파(Gradient Propagation)를 지원하고 과적합(Overfitting)을 감소시킨다.

초기 BERT의 사전학습(Pretraining)은 마스크 언어 모델링(Masked Language Modeling, MLM)과 다음 문장 예측(Next Sentence Prediction, NSP)을 결합한다. 마스크 언어 모델링은 모델이 양방향 문맥 정보를 활용하여 선택된 토큰을 복원하도록 유도하며, 다음 문장 예측은 연속적으로 등장하는 문장 쌍과 무작위로 연결된 문장을 구별하도록 학습시킨다. 이러한 학습 목적 함수(Training Objective)는 토큰 수준의 언어적 지식(Token-Level Linguistic Knowledge)과 문장 수준의 문맥적 관계(Sentence-Level Contextual Relationship)를 함께 획득할 수 있도록 지원한다.

BERT의 출력(Output)은 모든 입력 토큰에 대응하는 문맥화된 은닉 표현(Contextualized Hidden Representation)으로 구성된다. 각각의 표현은 모델의 은닉 크기(Hidden Size)와 동일한 차원을 가지며, 전체 인코더 계층을 거치면서 축적된 정보를 포함한다. 분류 토큰에 해당하는 최종 표현(Final Representation)은 시퀀스 수준 예측(Sequence-Level Prediction)을 위해 풀링 계층(Pooling Layer)을 통해 처리될 수 있으며, 개별 토큰 표현은 세밀한 언어 이해 작업(Fine-Grained Language Understanding Task)을 지원한다.

작업별 미세조정(Task-Specific Fine-Tuning)은 사전학습된 BERT 아키텍처를 다양한 자연어 처리(Natural Language Processing, NLP) 응용 분야에 적용할 수 있도록 한다. 분류 헤드(Classification Head)는 감성 분석(Sentiment Analysis)이나 문서 범주화(Document Categorization)를 위해 시퀀스 수준 표현을 처리할 수 있으며, 토큰 수준 예측 헤드(Token-Level Prediction Head)는 개체명 인식(Named Entity Recognition, NER)을 지원한다. 추출형 질의응답(Extractive Question Answering)은 특화된 출력 계층(Output Layer)을 사용하여 입력 텍스트 내부에서 정답 구간(Answer Span)의 시작 위치와 종료 위치를 추정한다.

초기 BERT 아키텍처는 학습된 절대 위치 임베딩(Learned Absolute Positional Embedding)을 통해 최대 512개의 토큰을 포함하는 입력 시퀀스를 지원한다. 기존의 자기 어텐션 메커니즘(Self-Attention Mechanism)은 어텐션 연산에서 시퀀스 길이에 대해 이차적으로 증가하는 연산 자원(Computational Resource)을 요구한다. 따라서 방대한 문서를 처리하기 위해서는 절단(Truncation), 분할(Segmentation), 계층적 집계(Hierarchical Aggregation) 또는 더욱 긴 문맥 윈도우(Contextual Window)를 수용하도록 설계된 아키텍처 수정(Architectural Modification)이 필요하다.

BERT의 모듈형 구조(Modular Structure)는 다양한 아키텍처 및 학습 방식의 개선을 촉진하였다. RoBERTa는 사전학습 방법론(Pretraining Methodology)을 수정하고, ALBERT는 매개변수 효율적인 임베딩 분해(Parameter-Efficient Embedding Factorization)와 계층 간 매개변수 공유(Cross-Layer Parameter Sharing)를 도입하며, DistilBERT는 지식 증류(Knowledge Distillation)를 통해 연산 요구사항(Computational Requirement)을 감소시킨다. 이러한 발전은 기본적인 인코더 아키텍처가 서로 다른 성능 및 효율성 목표(Performance and Efficiency Objective)에 맞추어 어떻게 조정될 수 있는지를 보여준다.

BERT는 현대적인 언어 이해(Language Understanding), 의미 기반 검색(Semantic Retrieval), 문서 지능(Document Intelligence), 기업용 인공지능 시스템(Enterprise AI System)을 위한 중요한 아키텍처 기반으로 자리 잡고 있다. 디코더 전용 대규모 언어 모델(Decoder-Only Large Language Model)이 많은 생성형 응용 분야(Generative Application)를 주도하고 있지만, BERT 기반 인코더(BERT-based Encoder)는 여전히 효율적인 문맥적 특징 추출(Contextual Feature Extraction)과 판별적 예측(Discriminative Prediction)을 제공한다. 이러한 아키텍처에 대한 이해는 특화된 인코더 모델(Specialized Encoder Model), 문장 임베딩(Sentence Embedding), 검색 중심 인공지능 인프라(Retrieval-Oriented AI Infrastructure)를 학습하기 위한 기술적 기반을 확립한다.

## 19.02 Masked Language Modeling

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

마스크 언어 모델링(Masked Language Modeling, MLM)은 입력 시퀀스(Input Sequence) 내부에서 의도적으로 가려진 요소를 복원함으로써 신경망 언어 모델(Neural Language Model)을 학습시키도록 설계된 자기지도 학습(Self-Supervised Learning) 방법론이다. 이전 정보를 기반으로 후속 토큰(Token)을 예측하는 자기회귀 언어 모델링(Autoregressive Language Modeling)과 달리, MLM은 모델이 양방향 문맥적 관계(Bidirectional Contextual Relationship)를 학습할 수 있도록 한다. 이러한 접근 방식은 BERT 및 관련 인코더 아키텍처(Encoder Architecture)의 근본적인 사전학습 메커니즘(Pretraining Mechanism)을 구성한다.

마스크 언어 모델링의 기본 원리는 입력 시퀀스의 일부를 선택적으로 손상시키고 모델이 원래의 정보를 복원하도록 요구하는 것이다. 원본 토큰(Original Token)이 이미 학습 말뭉치(Training Corpus) 내부에 존재하므로, 수작업 주석(Manual Annotation) 없이도 지도 신호(Supervisory Signal)를 자동으로 생성할 수 있다. 이러한 특성은 방대한 비정형 텍스트 데이터(Unstructured Textual Data)로부터 대규모 언어 표현 학습(Large-Scale Language Representation Learning)을 수행할 수 있도록 한다.

초기 BERT 구현(Implementation)에서는 사전학습 과정에서 입력 토큰의 약 15%를 예측 대상(Prediction Target)으로 선택한다. 선택된 토큰 중 80%는 특수 마스크 토큰(Specialized Mask Token)으로 대체되고, 10%는 어휘 집합(Vocabulary)에서 무작위로 선택된 토큰으로 대체되며, 나머지 10%는 변경하지 않고 유지된다. 이러한 손상 전략(Corruption Strategy)은 인위적인 마스킹 기호(Artificial Masking Symbol)에 대한 과도한 의존성을 감소시키고 강건한 문맥 표현 학습(Robust Contextual Representation Learning)을 촉진한다.

일반적으로 [MASK]로 표현되는 특수 마스크 토큰은 정보가 의도적으로 가려진 위치를 나타낸다. 트랜스포머 인코더(Transformer Encoder)는 수정된 시퀀스(Modified Sequence)를 처리하고 모든 토큰 위치에 대한 문맥화된 은닉 표현(Contextualized Hidden Representation)을 구축한다. 선택된 위치에서는 예측 헤드(Prediction Head)가 이러한 표현을 전체 어휘 집합에 대한 확률 분포(Probability Distribution)로 변환하여 모델이 원본 토큰의 정체성을 추정할 수 있도록 한다.

마스크 언어 모델링의 학습 목적 함수(Training Objective)는 일반적으로 선택된 예측 위치(Prediction Position)에 대해 계산되는 범주형 교차 엔트로피 손실(Categorical Cross-Entropy Loss)을 사용하여 정의된다. 모델은 잘못된 예측을 최소화하면서 각 원본 토큰에 할당되는 예측 확률(Predicted Probability)을 최대화하도록 학습한다. 역전파(Backpropagation)는 계산된 기울기(Gradient)를 인코더 아키텍처 전체에 전달하여 문맥 정보를 추출하고 통합하는 모델의 능력을 점진적으로 향상시킨다.

양방향 문맥 처리(Bidirectional Contextual Processing)는 MLM을 기존의 인과적 언어 모델링(Causal Language Modeling)과 구별하는 핵심적인 특징이다. 마스킹된 토큰(Masked Token)을 복원할 때 인코더는 대상 위치의 앞뒤에 나타나는 정보를 모두 활용할 수 있다. 이러한 제한 없는 문맥적 상호작용(Contextual Interaction)은 단방향 예측(Unidirectional Prediction)만으로 표현하기 어려운 문법적 의존성(Grammatical Dependency), 의미적 연관성(Semantic Association), 장거리 언어적 관계(Long-Range Linguistic Relationship)를 포착할 수 있도록 한다.

MLM의 효과는 부분적으로 사전학습 과정에서 접하게 되는 다양한 문맥 복원 문제(Contextual Reconstruction Problem)에서 비롯된다. 누락된 명사(Noun)를 복원하기 위해서는 의미적 지식(Semantic Knowledge)이 필요할 수 있으며, 동사(Verb)를 복원하기 위해서는 문법적 일치(Grammatical Agreement)나 문장 구조(Sentence Structure)에 대한 이해가 필요할 수 있다. 기술 용어(Technical Terminology)를 예측하기 위해서는 도메인 특화 문맥 이해(Domain-Specific Contextual Understanding)가 요구될 수 있다. 이러한 문제에 반복적으로 노출됨으로써 모델은 다양한 언어적 특성(Linguistic Property)을 인코딩하는 표현을 개발한다.

마스킹 전략(Masking Strategy)은 학습된 표현의 품질과 특성에 상당한 영향을 미친다. 정적 마스킹(Static Masking)은 데이터셋 전처리(Dataset Preprocessing) 과정에서 사전에 결정된 손상 패턴(Corruption Pattern)을 생성하는 반면, 동적 마스킹(Dynamic Masking)은 학습 샘플이 입력될 때 서로 다른 패턴을 생성한다. 동적 마스킹은 복원 작업(Reconstruction Task)의 다양성을 증가시키고 동일한 마스킹 시퀀스에 반복적으로 노출되는 현상을 감소시켜 일반화(Generalization)와 학습 효율성(Training Efficiency)을 향상시킬 수 있다.

전체 단어 마스킹(Whole Word Masking)은 특정 단어를 구성하는 모든 토큰을 선택함으로써 기존의 하위 단어 마스킹(Subword Masking)을 확장한다. 일반적인 하위 단어 마스킹에서는 대상 단어의 일부가 노출된 상태로 유지될 수 있으며, 이로 인해 모델은 표면적인 어휘 패턴(Superficial Lexical Pattern)을 통해 누락된 구성 요소를 복원할 수 있다. 단어 전체를 마스킹하는 방식은 주변의 의미적 정보(Semantic Information)와 구문적 정보(Syntactic Information)에 더욱 의존하도록 유도하지만, 그 효과는 토큰화(Tokenization) 방식과 언어적 특성(Language Characteristic)에 따라 달라진다.

구간 마스킹(Span Masking)은 개별 위치를 독립적으로 선택하는 대신 연속된 토큰 그룹(Consecutive Token Group)을 가리는 또 다른 확장 방식이다. 더욱 긴 텍스트 구간(Textual Span)을 복원하기 위해서는 모델이 광범위한 문맥적 관계를 통합하고 다중 토큰 표현(Multi-Token Expression)을 이해해야 한다. 이러한 접근 방식은 구(Phrase), 개체(Entity), 복잡한 언어적 구조(Complex Linguistic Structure)의 표현을 향상시킬 수 있으며, 특히 구간 수준 예측(Span-Level Prediction)을 위해 설계된 학습 목적 함수와 결합할 때 효과적일 수 있다.

마스킹 비율(Masking Ratio)은 복원 작업의 난이도를 결정하는 중요한 하이퍼파라미터(Hyperparameter)이다. 상대적으로 낮은 마스킹 비율은 풍부한 문맥 정보를 보존하지만, 시퀀스당 직접적인 예측 대상의 수가 감소한다. 지나치게 높은 마스킹 비율은 필수적인 문맥적 근거(Contextual Evidence)를 제거하고 복원 불확실성(Reconstruction Uncertainty)을 증가시킬 수 있다. 따라서 적절한 마스킹 비율은 모델 용량(Model Capacity), 학습 목적 함수, 시퀀스 특성(Sequence Characteristic), 연산 자원(Computational Resource)에 따라 달라진다.

기존 MLM의 대표적인 한계는 사전학습 조건(Pretraining Condition)과 후속 추론 조건(Downstream Inference Condition) 사이의 불일치(Discrepancy)이다. 인위적인 마스크 토큰은 사전학습 과정에서 빈번하게 등장하지만, 일반적인 분류(Classification), 검색(Retrieval), 정보 추출(Information Extraction)의 입력에서는 대부분 나타나지 않는다. 무작위 토큰 대체(Random Token Replacement)와 변경되지 않은 예측 대상(Unchanged Prediction Target)은 이러한 불일치를 부분적으로 완화하며, 대안적인 손상 목적 함수(Corruption Objective)와 판별 목적 함수(Discrimination Objective)는 이를 더욱 체계적으로 해결하고자 한다.

마스크 언어 모델링은 예측 대상의 활용 방식에서도 자기회귀 학습(Autoregressive Training)과 차이가 있다. 기존의 인과적 언어 모델(Causal Language Model)은 거의 모든 토큰 위치에서 지도 신호를 도출할 수 있지만, 표준 MLM은 선택된 일부 토큰에 대해서만 직접적인 예측 손실(Prediction Loss)을 계산한다. 그럼에도 불구하고 마스킹되지 않은 토큰(Unmasked Token)은 문맥적 상호작용을 통해 간접적으로 학습에 기여한다. 이러한 차이는 더욱 높은 샘플 효율성(Sample Efficiency)을 제공하는 인코더 사전학습 목적 함수(Encoder Pretraining Objective)에 관한 연구를 촉진한다.

여러 영향력 있는 인코더 모델은 MLM의 개선을 통해 언어 표현 학습(Language Representation Learning)을 어떻게 향상시킬 수 있는지를 보여준다. RoBERTa는 다음 문장 예측(Next Sentence Prediction, NSP)을 제거하면서 동적 마스킹, 더욱 방대한 학습 말뭉치, 개선된 최적화 전략(Optimization Strategy)을 도입한다. ALBERT는 마스킹된 토큰 복원(Masked Token Reconstruction)을 유지하면서 매개변수 효율적인 아키텍처 메커니즘(Parameter-Efficient Architectural Mechanism)과 문장 순서 예측(Sentence Order Prediction, SOP)을 도입한다. 이러한 발전은 다양한 사전학습 프레임워크(Pretraining Framework) 내부에서 MLM이 가지는 유연성(Flexibility)을 보여준다.

산업 응용 분야(Industrial Application)에서 도메인 적응형 마스크 언어 모델링(Domain-Adaptive Masked Language Modeling)은 사전학습된 인코더가 기술 문서(Technical Documentation), 제조 기록(Manufacturing Record), 과학 출판물(Scientific Publication), 유지보수 보고서(Maintenance Report), 기업 정보 저장소(Enterprise Information Repository)로부터 특화된 지식을 획득할 수 있도록 한다. 대표성 있는 도메인 특화 말뭉치(Domain-Specific Corpus)를 활용한 지속적 사전학습(Continued Pretraining)은 전문 용어와 언어적 관례(Linguistic Convention)에 대한 문맥적 해석 능력을 향상시킬 수 있다. 이후 미세조정(Fine-Tuning)을 통해 이러한 표현을 실제 운영 환경의 예측 작업(Operational Prediction Task)에 적응시킨다.

MLM 기반 인코더(MLM-based Encoder)의 평가는 마스킹된 토큰의 예측 정확도(Prediction Accuracy)나 복원 손실(Reconstruction Loss)을 측정하는 수준을 넘어선다. 효과적인 평가(Evaluation)는 후속 분류 성능(Downstream Classification Performance), 정보 추출 정확도(Information Extraction Accuracy), 의미 기반 검색 품질(Semantic Retrieval Quality), 도메인 일반화(Domain Generalization), 연산 효율성(Computational Efficiency)을 종합적으로 고려한다. 낮은 사전학습 손실(Pretraining Loss)이 반드시 우수한 응용 성능(Application Performance)을 보장하는 것은 아니므로, 실제 배포(Practical Deployment)를 위한 모델 선정 과정에서는 작업별 검증(Task-Specific Validation)이 필수적이다.

마스크 언어 모델링은 자기지도 학습, 양방향 문맥 처리, 전이 가능한 언어 표현(Transferable Language Representation)을 연결하는 근본적인 패러다임(Foundational Paradigm)으로 자리 잡고 있다. 대안적인 학습 목적 함수가 지속적으로 등장하고 있지만, 비라벨링 텍스트(Unlabeled Text)로부터 지도 정보를 도출할 수 있는 능력은 재사용 가능한 인코더 모델(Reusable Encoder Model)을 개발하는 데 중요한 가치를 제공한다. MLM에 대한 이해는 고도화된 BERT 변형 모델(Advanced BERT Variant), 특화된 언어 인코더(Specialized Language Encoder), 현대적인 의미 지능 시스템(Modern Semantic Intelligence System)을 학습하기 위한 기술적 기반을 확립한다.

## 19.03 RoBERTa and ALBERT

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

RoBERTa와 ALBERT는 BERT 기반 인코더 모델(BERT-based Encoder Model)의 발전 과정에서 등장한 두 가지 영향력 있는 모델이다. 두 아키텍처(Architecture)는 모두 양방향 문맥 표현 학습(Bidirectional Contextual Representation Learning)의 기본 원리를 유지하면서 기존 BERT 프레임워크(Framework)의 서로 다른 한계를 해결한다. RoBERTa는 개선된 사전학습 방법론(Pretraining Methodology)과 최적화 전략(Optimization Strategy)을 강조하는 반면, ALBERT는 매개변수 효율성(Parameter Efficiency), 아키텍처 확장성(Architectural Scalability), 연산 자원 활용(Computational Resource Utilization)에 중점을 둔다.

강건하게 최적화된 BERT 사전학습 접근 방식(Robustly Optimized BERT Pretraining Approach)의 약어인 RoBERTa는 2019년 페이스북 AI(Facebook AI) 연구진에 의해 소개되었다. RoBERTa의 개발은 기존 BERT 모델이 아키텍처의 잠재적 능력(Architectural Potential)에 비해 충분히 학습되지 않았다는 관찰에서 시작되었다. RoBERTa는 트랜스포머 인코더(Transformer Encoder)에 근본적인 구조 변경을 도입하는 대신, 더욱 효과적인 사전학습 구성(Pretraining Configuration)을 통해 상당한 성능 향상(Performance Improvement)을 달성할 수 있음을 입증하였다.

RoBERTa가 도입한 주요 개선 사항 중 하나는 학습 데이터(Training Data)의 규모와 다양성(Diversity)을 확대하는 것이다. 기존 BERT 모델은 약 16GB의 텍스트 데이터를 사용하여 사전학습을 수행한 반면, RoBERTa는 서적(Book), 백과사전 문서(Encyclopedic Article), 뉴스 출판물(News Publication), 웹 문서(Web Document)에서 수집한 약 160GB의 데이터를 활용하였다. 이렇게 확장된 말뭉치(Corpus)는 다양한 언어적 구조(Linguistic Structure), 의미적 관계(Semantic Relationship), 문맥적 패턴(Contextual Pattern), 도메인 특화 표현(Domain-Specific Expression)에 대한 학습 기회를 증가시켰다.

RoBERTa는 또한 기존 BERT 구현(Implementation)에서 주로 사용되었던 정적 마스킹 전략(Static Masking Strategy)을 동적 마스킹(Dynamic Masking)으로 대체한다. 사전에 결정된 마스킹 패턴(Masking Pattern)을 반복적으로 처리하는 대신, 학습 파이프라인(Training Pipeline)은 입력 시퀀스(Input Sequence)가 처리될 때 새로운 마스킹 구성(Masking Configuration)을 생성한다. 이러한 접근 방식은 문맥 복원 문제(Contextual Reconstruction Problem)의 다양성을 증가시키고, 인코더가 동일한 예측 대상(Prediction Target)을 반복적으로 학습하는 대신 더욱 일반화된 표현(Generalized Representation)을 개발하도록 유도한다.

RoBERTa의 또 다른 중요한 변경 사항은 다음 문장 예측(Next Sentence Prediction, NSP) 목적 함수를 제거한 것이다. 기존 BERT 프레임워크는 문장 쌍(Sentence Pair) 사이의 관계를 학습하기 위해 이러한 목적 함수를 포함하였지만, RoBERTa의 실험 결과는 개선된 학습 조건(Training Condition)에서 우수한 후속 작업 성능(Downstream Performance)을 달성하기 위해 반드시 필요한 것은 아니라는 점을 보여주었다. RoBERTa는 대신 더욱 긴 연속 텍스트 시퀀스(Contiguous Text Sequence)에 대한 마스크 언어 모델링(Masked Language Modeling, MLM)을 강조하여 토큰 복원(Token Reconstruction)을 통해 문맥적 관계가 형성되도록 한다.

RoBERTa는 더욱 큰 배치 크기(Batch Size), 더욱 긴 학습 기간(Training Duration), 개선된 학습률 스케줄(Learning Rate Schedule), 향상된 시퀀스 구성(Sequence Construction)을 통해 사전학습을 추가적으로 개선한다. 또한 약 50,000개의 토큰으로 구성된 어휘 집합(Vocabulary)을 사용하는 바이트 수준 바이트 쌍 인코딩(Byte-Level Byte Pair Encoding, BPE)을 채택한다. 이러한 변경 사항은 기반 트랜스포머 인코더 아키텍처가 대부분 동일하게 유지되더라도 학습 방법론(Training Methodology), 토큰화(Tokenization), 데이터 품질(Data Quality)이 모델 성능(Model Performance)에 상당한 영향을 미칠 수 있음을 보여준다.

경량 BERT(A Lite BERT)의 약어인 ALBERT는 2019년 구글 리서치(Google Research)와 시카고 도요타 기술 연구소(Toyota Technological Institute at Chicago)의 연구진에 의해 소개되었다. ALBERT의 주요 목적은 언어 이해 능력(Language Understanding Capability)을 유지하거나 향상시키면서 BERT의 매개변수 요구사항(Parameter Requirement)을 감소시키는 것이다. ALBERT는 표현 능력(Representational Capacity)을 불필요한 매개변수 중복(Parameter Duplication)으로부터 분리하는 아키텍처 수정(Architectural Modification)을 통해 모델 매개변수의 급격한 증가 문제를 해결한다.

분해형 임베딩 매개변수화(Factorized Embedding Parameterization)는 ALBERT의 근본적인 아키텍처 혁신(Architectural Innovation) 중 하나이다. 기존 BERT는 어휘 요소(Vocabulary Element)를 트랜스포머 은닉 표현(Transformer Hidden Representation)과 동일한 차원을 가지는 벡터로 직접 매핑(Mapping)한다. ALBERT는 어휘 요소를 더욱 작은 임베딩 공간(Embedding Space)으로 투영(Projection)한 후 더욱 큰 은닉 공간(Hidden Space)으로 변환함으로써 두 차원을 분리하고, 임베딩 매개변수(Embedding Parameter)의 수를 상당히 감소시킨다.

계층 간 매개변수 공유(Cross-Layer Parameter Sharing)는 ALBERT가 도입한 또 다른 주요 혁신이다. ALBERT는 모든 트랜스포머 인코더 계층(Transformer Encoder Layer)에 완전히 독립적인 매개변수를 할당하는 대신, 여러 계층에 걸쳐 매개변수를 재사용한다. 이러한 메커니즘(Mechanism)은 심층 순차 변환(Deep Sequential Transformation)을 유지하면서 모델 저장 공간 요구사항(Model Storage Requirement)을 크게 감소시킬 수 있다. 그러나 매개변수 공유는 연속되는 각 인코더 계층에서 수행되는 연산 작업(Computational Operation) 자체를 제거하지는 않는다.

ALBERT는 또한 다음 문장 예측(Next Sentence Prediction)의 대안으로 문장 순서 예측(Sentence Order Prediction, SOP)을 도입한다. 연속된 문장과 무작위로 선택된 문장을 구별하는 대신, 이러한 목적 함수는 모델이 동일한 문서에서 추출된 올바른 순서의 텍스트 세그먼트(Text Segment)와 순서가 뒤바뀐 세그먼트를 구별하도록 요구한다. 이러한 접근 방식은 인코더가 문서 주제(Document Topic)의 차이에 주로 의존하는 대신 담화 일관성(Discourse Coherence)과 문장 간 관계(Inter-Sentence Relationship)를 학습하도록 유도한다.

RoBERTa와 ALBERT 사이의 아키텍처 차이(Architectural Difference)는 언어 모델 개선(Language Model Improvement)을 위한 두 가지 상호 보완적인 접근 방식을 보여준다. RoBERTa는 더욱 광범위한 학습과 최적화된 학습 절차(Optimized Learning Procedure)를 통해 기존 모델 용량(Model Capacity)의 효과를 증가시키는 반면, ALBERT는 구조적 수정(Structural Modification)을 통해 매개변수 중복성(Parameter Redundancy)을 감소시킨다. 두 접근 방식은 독립적인 모델 매개변수의 수를 증가시키는 것이 언어 이해 성능(Language Understanding Performance)을 향상시키는 유일한 메커니즘이 아니라는 점을 보여준다.

그러나 ALBERT를 평가할 때는 매개변수 효율성(Parameter Efficiency)과 연산 효율성(Computational Efficiency)을 구분해야 한다. 매개변수 공유와 임베딩 분해(Embedding Factorization)는 학습 가능한 매개변수(Trainable Parameter)의 수를 상당히 감소시키지만, 추론 지연시간(Inference Latency)과 연산 복잡도(Computational Complexity)는 여전히 은닉 차원(Hidden Dimension), 인코더 깊이(Encoder Depth), 시퀀스 길이(Sequence Length), 어텐션 연산(Attention Operation)에 의존한다. 따라서 더욱 적은 매개변수 수(Parameter Count)가 반드시 비례적으로 빠른 추론이나 낮은 연산 비용(Computational Cost)을 의미하는 것은 아니다.

RoBERTa와 ALBERT는 모두 다양한 자연어 처리(Natural Language Processing, NLP) 응용 분야에서 전이 학습(Transfer Learning)을 지원한다. 사전학습된 문맥적 표현(Pretrained Contextual Representation)은 작업별 미세조정(Task-Specific Fine-Tuning)을 통해 감성 분석(Sentiment Analysis), 문서 분류(Document Classification), 개체명 인식(Named Entity Recognition, NER), 자연어 추론(Natural Language Inference, NLI), 추출형 질의응답(Extractive Question Answering)에 적용될 수 있다. 특화된 학습 목적 함수(Specialized Training Objective)는 이러한 인코더를 의미적 유사성 측정(Semantic Similarity Measurement), 정보 검색(Information Retrieval), 도메인 특화 표현 학습(Domain-Specific Representation Learning)에 추가적으로 적응시킬 수 있다.

산업용 인공지능 환경(Industrial AI Environment)에서 RoBERTa와 ALBERT 중 하나를 선택하기 위해서는 예측 정확도(Predictive Accuracy), 모델 저장 공간(Model Storage), 추론 지연시간, 하드웨어 가용성(Hardware Availability), 운영 요구사항(Operational Requirement)을 고려해야 한다. RoBERTa는 문맥 이해(Contextual Understanding)를 강조하는 응용 분야에 강력한 기반을 제공하는 반면, ALBERT는 매개변수 저장 공간(Parameter Storage)이 제한된 환경에서 아키텍처상의 장점을 제공한다. 실제 배포 적합성(Deployment Suitability)은 대표성 있는 작업 부하 테스트(Representative Workload Testing)와 응용 분야별 벤치마크(Application-Specific Benchmark)를 통해 검증되어야 한다.

RoBERTa와 ALBERT의 발전은 현대적인 인코더 시스템(Modern Encoder System)에서 데이터 규모(Data Scale), 최적화 품질(Optimization Quality), 아키텍처 설계(Architectural Design), 자원 효율성(Resource Efficiency) 사이의 균형을 유지하는 것이 중요하다는 점을 보여준다. 이들의 기여는 개별 벤치마크 성능 향상(Benchmark Performance Improvement)을 넘어 후속 언어 모델 개발(Language Model Development)에 재사용할 수 있는 원리를 확립하는 데까지 확장된다. 이러한 원리들은 특화된 문장 인코더(Specialized Sentence Encoder), 의미 기반 검색 인프라(Semantic Retrieval Infrastructure), 효율적인 실운영 지향 인공지능 시스템(Production-Oriented AI System)을 구축하기 위한 기술적 기반을 제공한다.

## 19.04 Sentence Transformers

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

문장 트랜스포머(Sentence Transformers)는 문장(Sentence), 단락(Paragraph), 문서(Document)의 의미적으로 유의미한 벡터 표현(Vector Representation)을 생성하도록 설계된 특화된 신경망 아키텍처(Neural Network Architecture) 계열이다. 주로 문맥화된 토큰 표현(Contextualized Token Representation)을 생성하는 기존 언어 인코더(Language Encoder)와 달리, 문장 트랜스포머는 텍스트 입력 간의 효율적인 의미 비교(Semantic Comparison), 정보 검색(Information Retrieval), 클러스터링(Clustering), 유사도 측정(Similarity Measurement)을 지원하는 고정 차원 임베딩(Fixed-Dimensional Embedding)에 중점을 둔다.

문장 트랜스포머의 개발은 대규모 의미 유사성 작업(Large-Scale Semantic Similarity Task)에 기존 BERT 모델을 적용할 때 발생하는 연산상의 한계에서 비롯되었다. 표준 BERT는 일반적으로 의미적 관계를 추정할 때 문장 쌍(Sentence Pair)을 함께 처리하며, 이로 인해 모든 후보 쌍(Candidate Pair)에 대해 별도의 추론 연산(Inference Operation)이 필요하다. 수백만 개의 잠재적 후보를 포함하는 방대한 문서 컬렉션(Document Collection)에서 질의를 비교할 경우 이러한 접근 방식은 연산 비용이 매우 커진다.

일반적으로 SBERT라고 불리는 Sentence-BERT는 이러한 한계를 해결하기 위해 2019년에 샴 네트워크(Siamese Network) 및 삼중항 네트워크(Triplet Network) 아키텍처를 활용하여 소개되었다. 모든 문장 쌍을 함께 처리하는 대신, SBERT는 개별 문장을 독립적으로 인코딩하여 공유 임베딩 공간(Shared Embedding Space) 내에 고정 차원 벡터를 생성한다. 이후 이러한 표현은 트랜스포머 인코더(Transformer Encoder)를 반복적으로 실행하지 않고도 수학적 유사도 함수(Mathematical Similarity Function)를 통해 비교할 수 있다.

문장 트랜스포머의 기본 아키텍처는 일반적으로 사전학습된 트랜스포머 인코더(Pretrained Transformer Encoder)와 풀링 메커니즘(Pooling Mechanism), 그리고 선택적인 투영 계층(Projection Layer) 또는 정규화 계층(Normalization Layer)을 결합한다. 인코더는 개별 입력 토큰에 대한 문맥화된 표현을 생성하고, 풀링 메커니즘은 이러한 표현을 집계하여 하나의 문장 수준 임베딩(Sentence-Level Embedding)으로 변환한다. 이러한 모듈형 아키텍처(Modular Architecture)는 다양한 백본 모델(Backbone Model), 임베딩 차원(Embedding Dimension), 응용 분야별 최적화 전략(Application-Specific Optimization Strategy)을 지원한다.

풀링(Pooling)은 가변 길이 토큰 시퀀스(Variable-Length Token Sequence)를 고정 차원의 문장 표현으로 변환하는 핵심 메커니즘이다. 일반적인 방식에는 평균 풀링(Mean Pooling), 최대 풀링(Maximum Pooling), 분류 토큰 풀링(Classification Token Pooling)이 포함된다. 평균 풀링은 패딩 위치(Padding Position)를 제외하고 유효한 토큰 표현의 평균을 계산한다. 이러한 방식의 효과는 기반 인코더, 학습 목적 함수(Training Objective), 입력 전체에 분포된 의미 정보(Semantic Information)의 특성에 따라 달라진다.

샴 네트워크 아키텍처(Siamese Network Architecture)는 일반적으로 동일한 매개변수를 공유하는 두 개의 인코더 분기(Encoder Branch)를 사용한다. 각 분기는 서로 다른 텍스트 입력을 독립적으로 처리하여 동일한 표현 공간(Representational Space)에 속하는 임베딩을 생성한다. 학습 과정에서는 의미적 라벨(Semantic Label)이나 관련성 정보(Relevance Information)에 따라 이러한 임베딩 사이의 관계를 최적화한다. 매개변수를 공유함으로써 두 입력이 일관된 표현 함수(Representation Function)를 통해 변환되도록 보장한다.

삼중항 네트워크 아키텍처(Triplet Network Architecture)는 기준 문장(Anchor Sentence), 의미적으로 관련된 긍정 문장(Positive Sentence), 관련성이 낮은 부정 문장(Negative Sentence)을 포함함으로써 이러한 학습 패러다임을 확장한다. 학습 목적 함수(Training Objective)는 지정된 마진(Margin)을 기준으로 기준 문장의 표현이 부정 문장보다 긍정 문장의 표현에 더 가깝게 위치하도록 유도한다. 이러한 접근 방식은 상대적인 의미 관계(Relative Semantic Relationship)에 따라 임베딩 공간(Embedding Space)의 구조를 개선한다.

대조 학습(Contrastive Learning)은 현대적인 문장 트랜스포머의 중요한 학습 기반을 제공한다. 긍정 예제(Positive Example)는 임베딩 공간 내에서 서로 가까운 위치에 배치되도록 학습하며, 부정 예제(Negative Example)는 서로 멀어지도록 학습한다. 다중 부정 예제 순위 손실(Multiple Negatives Ranking Loss)과 같은 학습 목적 함수는 학습 배치(Training Batch) 내의 다른 예제들을 부정 후보(Negative Candidate)로 활용하여 대규모 텍스트 쌍 데이터(Paired Textual Data)로부터 효율적인 표현 학습을 가능하게 한다.

문장 임베딩(Sentence Embedding)의 품질은 학습 데이터셋(Training Dataset)의 구성과 부정 예제(Negative Example)의 선택에 크게 영향을 받는다. 자연어 추론 데이터셋(Natural Language Inference Dataset), 패러프레이즈 컬렉션(Paraphrase Collection), 질의응답 쌍(Question-Answer Pair), 문서 관련성 평가(Document Relevance Judgment)는 유용한 지도 정보를 제공한다. 어려운 부정 예제 마이닝(Hard Negative Mining)은 의미적으로 유사하지만 실제 관련성은 없는 예제를 도입하여, 모델이 의미와 문맥적 관련성의 미묘한 차이를 구별하도록 유도한다.

문장 임베딩 사이의 의미적 유사성(Semantic Similarity)은 일반적으로 코사인 유사도(Cosine Similarity), 내적 유사도(Dot-Product Similarity), 유클리드 거리(Euclidean Distance)를 사용하여 평가한다. 코사인 유사도는 벡터의 크기와 독립적으로 벡터 사이의 각도 관계를 측정한다. 임베딩이 단위 길이(Unit Length)로 정규화되면 코사인 유사도는 내적과 동일해지므로 최적화된 수치 연산(Numerical Operation)과 벡터 인덱싱 메커니즘(Vector Indexing Mechanism)을 통해 효율적인 비교가 가능하다.

문장 트랜스포머는 현대적인 의미 기반 검색(Semantic Search) 및 검색 증강 생성(Retrieval-Augmented Generation, RAG) 시스템의 핵심 구성 요소를 제공한다. 문서는 밀집 벡터(Dense Vector)로 인코딩되어 벡터 데이터베이스(Vector Database)에 저장되며, 새롭게 입력되는 질의는 호환되는 인코딩 함수를 통해 변환된다. 근사 최근접 이웃 검색(Approximate Nearest Neighbor Search)은 관련 문서 표현을 효율적으로 식별하여, 검색 시스템이 정확한 키워드 일치를 넘어 의미적 관계를 발견할 수 있도록 한다.

바이 인코더(Bi-Encoder)와 크로스 인코더(Cross-Encoder) 아키텍처는 검색 파이프라인(Retrieval Pipeline)에서 상호 보완적인 기능을 제공한다. 바이 인코더는 질의와 문서의 임베딩을 독립적으로 생성하며, 사전 계산된 벡터를 통해 확장 가능한 후보 검색(Scalable Candidate Retrieval)을 지원한다. 크로스 인코더는 질의와 문서 쌍을 함께 처리하여 더욱 심층적인 문맥적 상호작용(Contextual Interaction)을 통해 관련성을 추정한다. 두 접근 방식을 결합하면 검색 효율성과 향상된 순위 정확도(Ranking Accuracy) 사이의 균형을 유지할 수 있다.

다국어 문장 트랜스포머(Multilingual Sentence Transformers)는 서로 다른 언어의 의미적 표현 학습(Semantic Representation Learning)을 확장하여, 의미가 동일한 표현들을 공유 임베딩 공간에 매핑한다. 병렬 말뭉치(Parallel Corpus), 다국어 지도 학습(Multilingual Supervision), 지식 증류(Knowledge Distillation)는 언어 간 의미 정렬(Cross-Lingual Semantic Alignment)을 지원한다. 이러한 기능은 모든 질의에 대해 명시적인 번역을 수행하지 않고도 다국어 정보 검색(Multilingual Information Retrieval), 국제 지식 관리(International Knowledge Management), 문서 비교(Document Comparison)를 가능하게 한다.

문장 트랜스포머의 평가는 기존 언어 모델링 정확도(Conventional Language Modeling Accuracy)를 넘어 응용 분야별 측정 지표(Application-Specific Measurement)를 요구한다. 의미적 텍스트 유사성(Semantic Textual Similarity) 작업은 예측된 유사도와 인간의 판단 사이의 상관관계를 평가하며, 검색 벤치마크(Retrieval Benchmark)는 Recall\\@K, 평균 역순위(Mean Reciprocal Rank, MRR), 정규화 할인 누적 이득(normalized Discounted Cumulative Gain, nDCG)과 같은 지표를 활용한다. 클러스터링 품질(Clustering Quality), 추론 지연시간(Inference Latency), 임베딩 차원(Embedding Dimensionality), 저장 공간 요구사항(Storage Requirement)도 배포 적합성(Deployment Suitability)에 영향을 미친다.

산업 환경(Industrial Environment)에서 문장 트랜스포머는 기술 문서 검색(Technical Document Retrieval), 유지보수 지식 관리(Maintenance Knowledge Management), 제조 사고 분류(Manufacturing Incident Classification), 중복 탐지(Duplicate Detection), 기업 정보 검색(Enterprise Information Discovery)을 지원한다. 도메인 적응형 미세조정(Domain-Adaptive Fine-Tuning)은 특화된 용어와 운영상 관계(Operational Relationship)의 표현 품질을 향상시킬 수 있다. 모델 압축(Model Compression), 양자화(Quantization), 배치 처리(Batch Processing), 임베딩 캐싱(Embedding Caching)은 서로 다른 컴퓨팅 환경(Heterogeneous Computing Environment)에서 효율적인 배포에 추가적으로 기여한다.

문장 트랜스포머는 문맥적 언어 이해(Contextual Language Understanding)와 확장 가능한 의미 지능(Scalable Semantic Intelligence)을 실용적으로 연결한다. 비정형 텍스트 정보(Unstructured Textual Information)를 서로 비교할 수 있는 수치 표현(Comparable Numerical Representation)으로 변환함으로써 효율적인 지식 구성(Knowledge Organization), 검색(Retrieval), 생성형 언어 모델(Generative Language Model)과의 통합을 가능하게 한다. 지속적인 발전은 표현 품질(Representation Quality), 다국어 일반화(Multilingual Generalization), 연산 효율성(Computational Efficiency), 특화된 운영 환경(Specialized Operational Environment)에 대한 신뢰성 있는 적응에 중점을 둔다.

## 19.05 Encoder Models in Production

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

실운영 환경(Production Environment)에서 인코더 모델(Encoder Model)은 비정형 정보(Unstructured Information)를 문맥적 표현(Contextual Representation)으로 변환하여 분류(Classification), 정보 추출(Information Extraction), 의미 기반 검색(Semantic Retrieval), 지능형 의사결정(Intelligent Decision-Making)을 지원하는 핵심 기능을 제공한다. 순차적 출력(Sequential Output)을 생성하는 생성형 언어 모델(Generative Language Model)과 달리, 인코더 모델은 주로 구조화된 예측(Structured Prediction)이나 수치적 표현(Numerical Representation)을 제공하므로 일관되고 효율적인 추론(Inference)이 요구되는 특화된 운영 작업 부하(Operational Workload)에 적합하다.

인코더 모델의 실운영 배포(Production Deployment)는 대상 응용 분야(Target Application)에 적합한 아키텍처(Architecture)를 선택하는 것에서 시작된다. BERT, RoBERTa, ALBERT, 문장 트랜스포머(Sentence Transformers)는 표현 품질(Representation Quality), 매개변수 효율성(Parameter Efficiency), 연산 요구사항(Computational Requirement)의 서로 다른 조합을 제공한다. 모델 선정(Model Selection) 과정에서는 예측 정확도(Predictive Accuracy), 추론 지연시간(Inference Latency), 메모리 사용량(Memory Consumption), 하드웨어 호환성(Hardware Compatibility), 입력 시퀀스 길이(Input Sequence Length), 예상 작업 부하 특성(Workload Characteristic)을 고려해야 한다.

실운영 인코더 파이프라인(Production Encoder Pipeline)은 일반적으로 입력 전처리(Input Preprocessing), 토큰화(Tokenization), 모델 추론(Model Inference), 출력 변환(Output Transformation), 응용 시스템 통합(Application Integration)을 포함한다. 입력 텍스트는 응용 분야의 요구사항에 따라 정규화(Normalization)되며, 배포된 모델과 연결된 토크나이저(Tokenizer)를 사용하여 토큰 시퀀스(Token Sequence)로 변환된다. 호환되지 않는 토큰화 방식이나 입력 형식(Input Formatting)은 예측 성능(Predictive Performance)을 크게 저하시킬 수 있으므로 학습 환경과 실운영 환경 사이의 전처리 일관성(Preprocessing Consistency)을 유지하는 것이 필수적이다.

도메인 적응(Domain Adaptation)은 특화된 산업 응용 분야(Industrial Application)에 인코더 모델을 적용하는 과정에서 중요한 역할을 수행한다. 범용 사전학습 모델(General-Purpose Pretrained Model)은 기술 용어(Technical Terminology), 운영 절차(Operational Procedure), 조직 특화 언어 패턴(Organization-Specific Linguistic Pattern)에 대한 충분한 이해가 부족할 수 있다. 마스크 언어 모델링(Masked Language Modeling, MLM)을 통한 지속적 사전학습(Continued Pretraining)과 대표성 있는 도메인 데이터셋(Domain Dataset)을 활용한 지도 미세조정(Supervised Fine-Tuning)은 문맥 이해(Contextual Understanding)와 작업별 예측 정확도(Task-Specific Prediction Accuracy)를 향상시킬 수 있다.

모델 최적화(Model Optimization)는 응답 시간(Response Time), 처리량(Throughput), 자원 소비(Resource Consumption)와 관련된 실운영 요구사항(Production Requirement)을 충족하기 위해 필수적이다. 지식 증류(Knowledge Distillation), 양자화(Quantization), 가지치기(Pruning), 연산자 융합(Operator Fusion)과 같은 기술은 허용 가능한 예측 성능을 유지하면서 배포 비용(Deployment Cost)을 감소시킬 수 있다. 과도한 모델 압축(Model Compression)은 문맥적 표현, 분류 정확도(Classification Accuracy), 의미 기반 검색 품질(Semantic Retrieval Quality)을 저하시킬 수 있으므로 대표성 있는 데이터셋을 활용하여 최적화 전략(Optimization Strategy)을 평가해야 한다.

양자화(Quantization)는 모델 매개변수(Model Parameter)와 일부 구현에서 중간 활성화 값(Intermediate Activation)을 표현하는 데 사용되는 수치 정밀도(Numerical Precision)를 감소시키는 기술이다. 인코더 모델은 하드웨어 기능(Hardware Capability)과 런타임 지원(Runtime Support)에 따라 FP16, BF16, INT8 또는 더욱 낮은 정밀도의 구성(Lower-Precision Configuration)으로 배포될 수 있다. 낮은 정밀도는 메모리 사용량을 감소시키고 추론을 가속화할 수 있지만, 신뢰성 있는 응용 성능(Application Performance)을 보장하기 위해서는 보정(Calibration)과 수치 정확도 검증(Numerical Accuracy Validation)이 여전히 필요하다.

지식 증류(Knowledge Distillation)는 소규모 인코더 모델이 더욱 큰 사전학습 또는 미세조정된 교사 모델(Teacher Model)로부터 능력을 획득할 수 있도록 한다. 학생 모델(Student Model)은 감소된 아키텍처 복잡도(Architectural Complexity)를 유지하면서 교사 모델의 예측 결과(Teacher Prediction), 중간 표현(Intermediate Representation), 어텐션 분포(Attention Distribution)로부터 학습한다. 이러한 접근 방식은 연산 자원(Computational Resource)이나 응답 시간이 제한되는 엣지 컴퓨팅 환경(Edge Computing Environment), 모바일 응용 분야(Mobile Application), 대량 추론 서비스(High-Volume Inference Service)에서 특히 높은 가치를 제공한다.

실운영 추론 프레임워크(Production Inference Framework)는 이기종 하드웨어 플랫폼(Heterogeneous Hardware Platform) 전반에서 인코더 아키텍처를 위한 최적화된 실행 환경(Optimized Execution Environment)을 제공한다. ONNX Runtime, TensorRT, OpenVINO와 같은 기술은 연산 그래프 최적화(Graph Optimization), 하드웨어 가속(Hardware Acceleration), 효율적인 수치 연산(Numerical Execution)을 지원한다. 학습된 모델을 배포 호환 형식(Deployment-Compatible Format)으로 변환하기 위해서는 연산자 호환성(Operator Compatibility), 동적 입력 형상(Dynamic Input Shape), 수치적 일관성(Numerical Consistency), 토크나이저 통합(Tokenizer Integration)에 대한 검증이 필요하다.

배치 처리(Batch Processing)는 단일 실행 연산(Single Execution Operation) 내에서 여러 입력 시퀀스를 처리할 수 있도록 함으로써 추론 처리량(Inference Throughput)을 향상시킨다. 동적 배치 처리(Dynamic Batching)는 설정 가능한 스케줄링 정책(Configurable Scheduling Policy)에 따라 입력 요청을 그룹화하며, 길이 기반 배치 처리(Length-Based Batching)는 불필요한 패딩 오버헤드(Padding Overhead)를 감소시킨다. 실운영 시스템(Production System)은 변화하는 작업 부하에서 예측 가능한 서비스 성능(Service Performance)을 유지하기 위해 배치 크기(Batch Size), 대기열 대기시간(Queue Waiting Time), 메모리 가용성(Memory Availability), 지연시간 요구사항(Latency Requirement) 사이의 균형을 유지해야 한다.

의미 기반 검색 시스템(Semantic Retrieval System)은 인코더 모델의 주요 실운영 응용 분야(Production Application) 중 하나이다. 특화된 문장 인코더(Specialized Sentence Encoder)는 문서와 입력 질의(Query)를 서로 호환되는 밀집 벡터 표현(Dense Vector Representation)으로 변환한다. 문서 임베딩(Document Embedding)은 일반적으로 사전에 생성되어 벡터 데이터베이스(Vector Database)에 저장되며, 질의 임베딩(Query Embedding)은 실시간(Real-Time)으로 생성된다. 근사 최근접 이웃 인덱싱(Approximate Nearest Neighbor Indexing)은 방대한 정보 저장소(Information Repository) 전반에서 효율적인 검색을 가능하게 한다.

실운영 검색 시스템(Production Retrieval System)이 발전함에 따라 임베딩 생애주기 관리(Embedding Lifecycle Management)의 중요성이 증가한다. 인코더 가중치(Encoder Weight), 토큰화 전략(Tokenization Strategy), 풀링 방식(Pooling Method), 임베딩 차원(Embedding Dimension)의 변경은 기존 문서 벡터(Document Vector)와 새롭게 생성된 질의 표현(Query Representation) 사이에 비호환성(Incompatibility)을 발생시킬 수 있다. 시스템 업그레이드(System Upgrade) 과정에서 검색 일관성(Retrieval Consistency)을 유지하기 위해서는 모델 버전 관리(Model Versioning), 통제된 재인덱싱(Controlled Reindexing), 임베딩 검증(Embedding Validation), 조율된 마이그레이션 절차(Coordinated Migration Procedure)가 필요하다.

실운영 모니터링(Production Monitoring)은 연산 성능(Computational Performance)과 모델 출력 품질(Model Output Quality)을 모두 다루어야 한다. 운영 지표(Operational Metric)에는 추론 지연시간, 요청 처리량(Request Throughput), 메모리 활용률(Memory Utilization), 가속기 활용률(Accelerator Utilization), 오류율(Error Rate), 서비스 가용성(Service Availability)이 포함된다. 모델 특화 모니터링(Model-Specific Monitoring)은 시간의 경과에 따른 잠재적 성능 저하(Performance Degradation)를 식별하기 위해 예측 신뢰도(Prediction Confidence), 입력 분포 변화(Input Distribution Change), 임베딩 분포 이동(Embedding Distribution Shift), 분류 성능(Classification Performance), 검색 관련성(Retrieval Relevance)을 추가적으로 평가한다.

인코더 모델이 기업의 기밀 정보(Confidential Enterprise Information)를 처리하는 경우 보안(Security)과 데이터 거버넌스(Data Governance)는 매우 중요하다. 입력 문서(Input Document), 생성된 임베딩(Generated Embedding), 추론 로그(Inference Log), 학습 데이터셋(Training Dataset)은 민감한 정보(Sensitive Information)를 포함하거나 기반 데이터의 특성(Underlying Data Characteristic)을 노출할 수 있다. 따라서 접근 제어(Access Control), 암호화(Encryption), 데이터 보존 정책(Data Retention Policy), 감사 메커니즘(Audit Mechanism)은 응용 프로그램 인터페이스(Application Interface)에만 적용되는 것이 아니라 전체 배포 아키텍처(Deployment Architecture)에 걸쳐 통합되어야 한다.

산업용 인코더 응용 분야(Industrial Encoder Application)는 제조 문서 분류(Manufacturing Document Classification), 유지보수 보고서 분석(Maintenance Report Analysis), 장비 고장 설명 검색(Equipment Fault Description Retrieval), 기술 지식 관리(Technical Knowledge Management), 자동화된 정보 추출(Automated Information Extraction)을 포괄한다. 인코더 모델은 운영 기록(Operational Record)을 후속 분석(Downstream Analytics)과 의사결정 지원 시스템(Decision-Support System)을 지원하는 구조화된 표현(Structured Representation)으로 변환할 수 있다. 그러나 안전 필수 의사결정(Safety-Critical Decision)에는 독립적인 검증(Independent Validation)과 적절한 엔지니어링 안전장치(Engineering Safeguard)가 필요하다.

생성형 인공지능 시스템(Generative AI System)과의 통합은 인코더 모델의 운영 가치(Operational Value)를 더욱 확장한다. 검색 증강 생성 아키텍처(Retrieval-Augmented Generation Architecture, RAG)에서 인코더는 관련 지식(Relevant Knowledge)을 식별하고, 교차 인코더(Cross-Encoder)는 후보 순위(Candidate Ranking)를 정교화하며, 생성 모델(Generative Model)은 검색된 정보(Retrieved Information)를 기반으로 응답을 구성한다. 이러한 역할 분리(Separation of Responsibilities)는 검색 정확도(Retrieval Accuracy), 생성 품질(Generation Quality), 연산 효율성(Computational Efficiency), 지식 갱신 절차(Knowledge Update Procedure)를 독립적으로 최적화할 수 있도록 한다.

신뢰성 있는 실운영 배포(Reliable Production Deployment)는 궁극적으로 모델 개발(Model Development), 최적화(Optimization), 인프라(Infrastructure), 평가(Evaluation), 운영 유지보수(Operational Maintenance)에 대한 조율된 관리를 요구한다. 자동화된 테스트(Automated Testing), 버전 관리된 산출물(Version-Controlled Artifact), 단계적 배포(Staged Deployment), 롤백 메커니즘(Rollback Mechanism), 지속적인 성능 검증(Continuous Performance Validation)은 지속 가능한 인코더 운영(Sustainable Encoder Operation)을 지원한다. 이러한 엔지니어링 실무(Engineering Practice)는 인코더 모델을 기업용 인공지능 인프라(Enterprise AI Infrastructure), 의미 지능 플랫폼(Semantic Intelligence Platform), 산업용 정보 처리 시스템(Industrial Information Processing System)의 신뢰성 있는 구성 요소로 확립한다.
