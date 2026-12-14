# 08. Pretraining

## 08.00 Data Collection

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터 수집(Data Collection)은 대규모 언어 모델(Large Language Model, LLM)과 생성형 인공지능(Generative AI) 시스템의 사전 학습(Pretraining)을 위한 기초 단계이다. 다양한 출처로부터 방대하고 다채로운 정보를 확보하여 모델이 언어 구조(Linguistic Structure), 의미적 관계(Semantic Relationship), 사실적 연관성(Factual Association), 추론 패턴(Reasoning Pattern)을 학습할 수 있는 지식 기반(Knowledge Base)을 구축하는 과정이다. 수집된 데이터의 품질, 다양성, 규모 및 분포는 사전 학습 모델(Pretrained Model)의 성능과 한계에 직접적인 영향을 미친다.

수동으로 주석이 지정된 데이터셋(Annotated Dataset)에 크게 의존하는 전통적인 지도 학습(Supervised Learning)과 달리, 현대적인 언어 모델의 사전 학습은 주로 자기 지도 학습(Self-Supervised Learning)을 통해 대규모 비라벨링 데이터(Unlabeled Data)를 활용한다. 학습 목표(Training Objective)는 수집된 정보로부터 자동으로 도출되므로 모든 학습 사례에 명시적인 인간 주석(Human Annotation)을 적용하지 않고도 모델을 학습시킬 수 있다. 이러한 접근 방식은 인간이 자연스럽게 생성한 방대한 콘텐츠 저장소를 활용할 수 있도록 한다.

웹 규모 데이터 수집(Web-Scale Data Collection)은 사전 학습 정보를 확보하기 위한 주요 접근 방식 중 하나이다. 자동화된 웹 크롤러(Web Crawler)는 웹사이트, 온라인 백과사전, 교육 플랫폼, 토론 포럼 및 디지털 출판물에서 공개적으로 접근할 수 있는 문서를 수집한다. 대규모 웹 아카이브(Web Archive)는 다양한 언어, 주제, 문체 및 문화적 관점을 포괄하는 방대한 텍스트 정보(Textual Information)를 제공한다.

도서, 학술 출판물(Academic Publication), 기술 문서(Technical Documentation) 및 과학 자료 저장소(Scientific Repository)는 구조화된 지식(Structured Knowledge)을 확보하기 위한 추가적인 출처를 제공한다. 이러한 자료에는 상세한 설명, 논리적 논증(Logical Argument), 전문 용어, 수학적 표현(Mathematical Expression) 및 체계적인 개념적 관계가 포함되는 경우가 많다. 이러한 자료를 포함하면 언어 모델이 복잡한 정보를 처리하고 과학, 공학, 교육 및 전문 분야에서 응답을 생성하는 능력을 강화할 수 있다.

소스 코드 저장소(Source Code Repository)는 사전 학습 데이터의 또 다른 중요한 범주를 구성한다. 프로그래밍 언어(Programming Language), 소프트웨어 문서, 구성 파일(Configuration File), 알고리즘 구현(Algorithm Implementation) 및 관련 기술 토론은 모델이 계산 구조(Computational Structure)와 형식 논리(Formal Logic)를 학습할 수 있도록 한다. 다양한 프로그래밍 자원의 수집은 코드 생성(Code Generation), 디버깅(Debugging), 소프트웨어 분석, 알고리즘 추론(Algorithmic Reasoning) 및 자동화된 소프트웨어 공학(Automated Software Engineering) 역량의 개발을 지원한다.

데이터 다양성(Data Diversity)은 범용 기반 모델(General-Purpose Foundation Model)을 개발하는 데 필수적이다. 특정 언어, 지리적 지역, 산업 또는 의사소통 방식에 편중된 데이터 수집은 제한적인 일반화 능력(Generalization Capability)을 가진 모델을 생성할 수 있다. 따라서 효과적인 수집 전략은 다양한 응용 환경에 대한 포괄 범위(Coverage)를 개선하기 위해 다국어 문서(Multilingual Document), 공식 출판물, 대화형 표현, 전문 지식 및 문화적으로 다양한 정보를 포함해야 한다.

다국어 데이터 수집(Multilingual Data Collection)은 불균등한 디지털 표현(Digital Representation)과 관련된 문제를 수반한다. 고자원 언어(High-Resource Language)는 일반적으로 방대한 온라인 문서를 보유하고 있지만, 저자원 언어(Low-Resource Language)는 접근 가능한 자료가 상대적으로 제한적일 수 있다. 지역 기관과의 협력 및 다국어 출판물 확보를 포함하는 의도적인 수집 전략은 언어적 포괄 범위(Linguistic Coverage)를 개선하고 표현 불균형(Representation Imbalance)을 완화할 수 있다.

인터넷에서 수집된 원시 데이터(Raw Data)에는 광고, 탐색 메뉴, 중복 문장, 손상된 문자, 자동 생성 콘텐츠 및 관련성이 낮은 자료가 포함되는 경우가 많다. 초기 데이터 선별(Data Screening)은 부적합한 문서가 후속 처리 단계에 유입되기 전에 이를 식별한다. 자동화된 분류기(Automated Classifier), 언어 식별 시스템(Language Identification System), 문서 파서(Document Parser) 및 통계적 품질 지표(Statistical Quality Indicator)는 잠재적으로 가치 있는 정보와 저품질 콘텐츠를 구분하는 데 도움을 준다.

데이터 중복성(Data Redundancy)은 동일하거나 거의 동일한 문서가 여러 웹사이트와 저장소에 존재할 수 있기 때문에 중요한 문제이다. 과도한 중복은 계산 요구사항(Computational Requirement)을 증가시키고 실질적인 학습 데이터 분포(Training Data Distribution)를 왜곡하며 암기(Memorization)를 촉진할 수 있다. 암호학적 해싱(Cryptographic Hashing), 유사도 추정(Similarity Estimation) 및 문서 지문 생성(Document Fingerprinting)을 활용한 중복 탐지(Duplicate Detection)는 데이터 수집 및 후속 말뭉치 준비 과정에서 중복 정보를 식별하는 데 도움을 준다.

데이터 출처 이력(Data Provenance)은 수집된 정보와 원본 출처 사이의 추적성(Traceability)을 확립한다. 데이터 수집 시스템은 출처 위치, 수집 날짜, 문서 식별자(Document Identifier), 라이선스 조건(Licensing Condition) 및 처리 이력(Processing History)을 설명하는 메타데이터(Metadata)를 보존해야 한다. 신뢰할 수 있는 데이터 출처 이력은 데이터셋 감사(Dataset Auditing), 재현성(Reproducibility), 지식재산권 관리(Intellectual Property Management) 및 특정 학습 자료와 관련된 문제성 모델 행동의 조사를 지원한다.

법적 및 윤리적 고려사항(Legal and Ethical Consideration)은 책임 있는 데이터 수집(Responsible Data Collection)의 필수적인 요소이다. 공개적인 접근 가능성이 반드시 정보를 제한 없이 복제하거나 모델 학습에 사용할 수 있는 권한을 의미하는 것은 아니다. 조직은 적용 가능한 저작권 규정(Copyright Regulation), 라이선스 계약(Licensing Agreement), 계약상 제한, 개인정보 보호 요구사항(Privacy Requirement) 및 수집 권한을 평가해야 한다. 정식 라이선스 데이터셋(Licensed Dataset)과 승인된 협력 관계는 책임 있는 정보 확보를 위한 추가적인 수단을 제공한다.

개인정보 보호(Privacy Protection)는 수집된 문서에 포함될 수 있는 민감한 정보(Sensitive Information)를 식별하고 관리하는 것을 요구한다. 개인 식별 정보(Personal Identifier), 기밀 기록(Confidential Record), 인증 자격 증명(Authentication Credential), 금융 정보 및 사적인 통신 내용이 학습 데이터셋에 포함되면 상당한 위험이 발생할 수 있다. 자동화된 탐지(Automated Detection), 민감 정보 삭제(Redaction), 제외 정책(Exclusion Policy) 및 접근 제어 메커니즘(Access Control Mechanism)은 무단 노출과 암기 가능성을 줄이는 데 도움을 준다.

합성 데이터 수집(Synthetic Data Collection)은 계산 시스템을 통해 생성된 콘텐츠를 포함함으로써 자연적으로 발생하는 정보를 보완한다. 기존 언어 모델, 시뮬레이션 환경(Simulation Environment), 수학적 생성기(Mathematical Generator) 및 프로그래밍 기반 템플릿(Programmatic Template)은 충분히 표현되지 않은 분야를 위한 전문적인 학습 사례를 생성할 수 있다. 그러나 생성된 콘텐츠에 반복적으로 의존하면 기존 오류, 편향(Bias) 및 분포적 한계(Distributional Limitation)가 증폭될 수 있으므로 합성 정보에 대한 신중한 검증(Validation)이 필요하다.

대규모 데이터 수집 인프라(Data Collection Infrastructure)는 분산 수집(Distributed Acquisition), 장애 허용성(Fault Tolerance), 확장 가능한 저장소(Scalable Storage) 및 효율적인 메타데이터 관리(Metadata Management)를 지원해야 한다. 병렬 크롤링 시스템(Parallel Crawling System), 비동기 처리(Asynchronous Processing), 객체 저장소(Object Storage) 및 분산 컴퓨팅 프레임워크(Distributed Computing Framework)는 조직이 방대한 데이터셋을 확보하고 관리할 수 있도록 한다. 수집 모니터링(Collection Monitoring)은 수집 처리량, 출처 가용성, 저장 공간 사용량, 실패율 및 유입 정보의 구성 변화를 추적한다.

데이터 오염(Data Contamination)은 평가 벤치마크(Evaluation Benchmark), 시험 문제 또는 참조 정답(Reference Answer)이 의도하지 않게 사전 학습 자료에 포함될 때 발생한다. 이러한 오염은 측정된 성능을 실제보다 높게 나타내고 암기(Memorization)와 실질적인 일반화(Genuine Generalization) 사이의 구분을 불명확하게 만들 수 있다. 출처 제외 정책(Source Exclusion Policy), 벤치마크 중복 탐지(Benchmark Overlap Detection), 시간적 분리(Temporal Separation) 및 독립적인 평가 데이터셋(Independent Evaluation Dataset)은 후속 모델 평가의 신뢰성을 유지하는 데 도움을 준다.

궁극적으로 데이터 수집은 일회성 정보 확보 활동이 아니라 지속적인 공학 및 거버넌스 프로세스(Engineering and Governance Process)로 다루어져야 한다. 출처 신뢰성(Source Reliability), 정보 최신성(Information Freshness), 도메인 포괄 범위(Domain Coverage), 라이선스 준수(Licensing Compliance) 및 수집 효율성(Collection Efficiency)은 체계적으로 평가되어야 한다. 잘 설계된 데이터 수집 아키텍처(Data Collection Architecture)는 토큰화(Tokenization), 말뭉치 구축(Corpus Construction), 스케일링 분석(Scaling Analysis) 및 재현 가능한 사전 학습 파이프라인(Pretraining Pipeline)의 기반을 확립함으로써 더욱 높은 성능과 신뢰성을 갖춘 생성형 인공지능 시스템의 개발을 가능하게 한다.

## 08.01 Tokenization

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

토큰화(Tokenization)는 대규모 언어 모델(Large Language Model, LLM)의 사전 학습(Pretraining)에서 원시 텍스트 정보(Raw Textual Information)를 토큰(Token)이라고 하는 이산적인 계산 단위(Discrete Computational Unit)로 변환하는 기본적인 전처리 작업(Preprocessing Operation)이다. 신경망(Neural Network)은 자연어(Natural Language)를 원래의 텍스트 형태로 직접 처리할 수 없다. 토큰화는 인간이 읽을 수 있는 정보와 수치적 표현(Numerical Representation) 사이의 인터페이스(Interface)를 구축하여 언어 모델이 순차적 정보(Sequential Information)를 처리하고 학습하며 생성할 수 있도록 한다.

토큰(Token)은 완전한 단어, 하위 단어(Subword), 개별 문자, 문장 부호 또는 바이트 시퀀스(Byte Sequence)에 해당할 수 있는 기본적인 정보 단위이다. 토큰의 정의는 선택된 토큰화 알고리즘(Tokenization Algorithm)과 어휘 사전 설계(Vocabulary Design)에 따라 달라진다. 효과적인 토큰화는 언어적 표현력(Linguistic Expressiveness), 계산 효율성(Computational Efficiency), 어휘 사전 크기(Vocabulary Size) 및 다양한 언어와 도메인에서 익숙하지 않은 표현을 나타낼 수 있는 능력 사이의 균형을 유지한다.

단어 수준 토큰화(Word-Level Tokenization)는 공백(Whitespace), 문장 부호(Punctuation) 및 언어적 경계(Linguistic Boundary)에 따라 텍스트 정보를 개별 단어로 분리한다. 이러한 접근 방식은 직관적인 의미적 표현(Semantic Representation)을 제공하지만, 다양한 단어 형태, 전문 용어 및 일반적이지 않은 표현을 수용하기 위해 방대한 어휘 사전(Vocabulary)이 필요하다. 사전에 정의된 어휘 사전에 존재하지 않는 단어는 어휘 사전 외 토큰(Out-of-Vocabulary Token)이 되며, 이는 모델의 일반화(Generalization)와 언어적 포괄 범위(Linguistic Coverage)를 제한할 수 있다.

문자 수준 토큰화(Character-Level Tokenization)는 텍스트를 개별 문자로 분해하여 어휘 사전 요구사항(Vocabulary Requirement)을 크게 줄이고 익숙하지 않은 단어의 표현 능력을 향상시킨다. 그러나 문자 기반 시퀀스(Character-Based Sequence)는 단어 기반 시퀀스(Word-Based Sequence)보다 상당히 길기 때문에 계산 요구사항(Computational Requirement)이 증가하고 의미적 관계(Semantic Relationship)를 학습하기가 더욱 어려워진다. 이러한 한계는 시퀀스 요소 사이의 관계를 처리하는 트랜스포머 아키텍처(Transformer Architecture)에서 특히 중요하다.

하위 단어 토큰화(Subword Tokenization)는 단어 수준 접근 방식과 문자 수준 접근 방식 사이의 실용적인 절충안을 제공한다. 빈번하게 등장하는 단어는 완전한 토큰으로 표현할 수 있으며, 일반적이지 않은 단어는 재사용 가능한 더 작은 구성요소로 분해된다. 이러한 메커니즘(Mechanism)은 과도하게 큰 어휘 사전을 요구하지 않으면서 익숙하지 않은 용어를 표현할 수 있도록 하며, 상대적으로 효율적인 시퀀스 길이(Sequence Length)를 유지하고 유용한 형태론적 관계(Morphological Relationship)를 보존한다.

바이트 쌍 인코딩(Byte Pair Encoding, BPE)은 빈번하게 등장하는 인접 기호(Adjacent Symbol)를 반복적으로 병합하여 어휘 사전을 구축하는 널리 사용되는 하위 단어 토큰화 알고리즘이다. 문자 또는 바이트(Byte)에서 시작하여 자주 등장하는 기호 쌍(Symbol Pair)을 식별하고 이를 결합하여 새로운 어휘 사전 항목(Vocabulary Entry)을 생성한다. 반복적인 병합(Iterative Merging)은 토크나이저 학습 데이터셋(Tokenizer Training Dataset)에 존재하는 통계적 패턴(Statistical Pattern)을 효율적으로 표현하는 재사용 가능한 하위 단어 단위를 점진적으로 구축한다.

워드피스(WordPiece)는 BERT와 같은 인코더 기반 언어 모델(Encoder-Based Language Model)에서 일반적으로 사용되는 또 다른 하위 단어 토큰화 방법이다. 워드피스는 단순히 등장 빈도(Occurrence Frequency)에 따라 기호 조합을 선택하는 대신, 어휘 사전 항목을 구축할 때 일반적으로 기호 사이의 통계적 연관성(Statistical Association)을 고려한다. 토큰화 과정에서 단어는 인식 가능한 하위 단어 구성요소로 분해되며, 일반적으로 최장 일치 전략(Longest-Match Strategy)을 활용하여 적절한 어휘 사전 요소를 식별한다.

유니그램 언어 모델(Unigram Language Model) 접근 방식은 후보 하위 단어 단위(Candidate Subword Unit)를 포함하는 확률적 어휘 사전(Probabilistic Vocabulary)을 구축하고, 학습 데이터의 가능도(Likelihood)에 대한 기여도를 기준으로 유용성이 낮은 항목을 점진적으로 제거한다. 센텐스피스(SentencePiece)는 언어별 단어 분할(Language-Specific Word Segmentation)을 요구하지 않고 원시 텍스트를 처리하면서 유니그램과 바이트 쌍 인코딩 토큰화를 모두 지원한다. 이러한 접근 방식은 다국어 환경(Multilingual Environment)과 명시적인 공백 경계가 없는 언어에서 특히 유용하다.

바이트 수준 토큰화(Byte-Level Tokenization)는 기반 바이트 시퀀스를 사용하여 텍스트 정보를 표현하며, 적절한 바이트 매핑(Byte Mapping)이 적용되면 임의의 유니코드 텍스트(Unicode Text)를 포괄할 수 있다. 바이트 수준 바이트 쌍 인코딩(Byte-Level BPE)은 이러한 광범위한 표현 범위(Representational Coverage)와 하위 단어 압축(Subword Compression)을 결합한다. 이러한 접근 방식은 미등록 토큰 메커니즘(Unknown-Token Mechanism)에 대한 의존성을 줄이고 다국어 콘텐츠, 프로그래밍 언어, 수학적 표현, 이모지(Emoji) 및 비정형적인 텍스트 구조를 지원한다.

어휘 사전 구축(Vocabulary Construction)은 언어 모델에서 사용할 수 있는 이산 기호(Discrete Symbol)의 집합을 결정한다. 각각의 어휘 사전 항목에는 모델의 임베딩 행렬(Embedding Matrix)에 대한 인덱스(Index)로 사용되는 고유한 수치 식별자(Numerical Identifier)가 할당된다. 더 큰 어휘 사전은 시퀀스 길이를 줄일 수 있지만 임베딩 매개변수(Embedding Parameter)와 출력 투영 비용(Output Projection Cost)을 증가시킨다. 더 작은 어휘 사전은 이러한 매개변수 요구사항을 줄이지만, 더 긴 시퀀스와 어텐션 관련 계산 오버헤드(Attention-Related Computational Overhead)를 발생시킬 수 있다.

텍스트 정규화(Text Normalization)는 이질적인 정보 출처(Heterogeneous Information Source) 사이의 일관성을 향상시키기 위해 토큰화 이전 또는 토큰화 과정에서 빈번하게 수행된다. 유니코드 정규화(Unicode Normalization), 공백 처리(Whitespace Handling), 대소문자 변환(Case Conversion) 및 문자 표준화(Character Standardization)는 불필요한 표현상의 변동성(Representational Variation)을 줄일 수 있다. 그러나 과도한 정규화는 프로그래밍 언어, 수학적 표기법(Mathematical Notation), 과학적 전문 용어 및 문화적으로 중요한 언어 표현에 존재하는 의미 있는 차이를 제거할 수 있다.

특수 토큰(Special Token)은 일반적인 언어적 콘텐츠를 넘어서는 구조적 정보(Structural Information)를 제공한다. 시퀀스 시작 토큰(Beginning-of-Sequence Token), 시퀀스 종료 토큰(End-of-Sequence Token), 패딩 토큰(Padding Token), 마스킹 토큰(Masking Token) 및 구분 토큰(Separator Token)은 다양한 모델 아키텍처와 학습 목표(Training Objective)를 지원한다. 추가적인 제어 토큰(Control Token)은 문서 경계(Document Boundary), 대화 역할(Conversational Role), 프로그래밍 구조 또는 다중 모달 정보(Multimodal Information)를 표현할 수 있다. 이러한 토큰의 정의는 사전 학습, 미세 조정(Fine-Tuning), 평가(Evaluation) 및 추론(Inference) 전반에서 일관되게 유지되어야 한다.

다국어 토큰화(Multilingual Tokenization)는 언어마다 문자 체계(Writing System), 형태론적 복잡성(Morphological Complexity) 및 학습 데이터셋 내의 통계적 표현(Statistical Representation)이 상당히 다르기 때문에 여러 가지 문제를 수반한다. 고자원 언어(High-Resource Language)에 편중된 어휘 사전은 저자원 언어(Low-Resource Language)를 과도하게 많은 토큰으로 분할할 수 있다. 균형 잡힌 토크나이저 학습(Balanced Tokenizer Training)과 언어별 단어당 토큰 수 분석(Language-Specific Fertility Analysis)은 표현 효율성(Representational Efficiency)을 향상시키고 계산 자원의 불균형을 줄이며 다국어 모델의 역량을 강화하는 데 도움을 준다.

토큰화 효율성(Tokenization Efficiency)은 사전 학습과 추론의 계산 경제성(Computational Economics)에 직접적인 영향을 미친다. 동일한 정보를 더 짧은 시퀀스로 생성하는 토크나이저(Tokenizer)는 어텐션 연산(Attention Computation), 메모리 소비량(Memory Consumption) 및 문맥 창 사용량(Context Window Utilization)을 줄일 수 있다. 단어당 토큰 수(Tokens per Word), 토큰당 바이트 수(Bytes per Token) 및 압축률(Compression Ratio)과 같은 측정 지표(Metric)는 유용한 평가 기준을 제공하지만, 평가 과정에서는 표현 품질(Representational Quality)과 다운스트림 모델 성능(Downstream Model Performance)도 함께 고려해야 한다.

텍스트 정보의 토큰화가 완료되면 토큰 식별자(Token Identifier)는 임베딩 계층(Embedding Layer)을 통해 연속적인 벡터 표현(Continuous Vector Representation)으로 매핑된다. 이러한 임베딩(Embedding)은 트랜스포머 아키텍처에서 처리되는 수치적 입력(Numerical Input)을 제공한다. 사전 학습 과정에서 임베딩 매개변수는 다른 모델 매개변수(Model Parameter)와 함께 공동으로 최적화되며, 이를 통해 초기의 이산적인 토큰 식별 정보는 학습 시퀀스에 반복적으로 노출되면서 문맥적 관계(Contextual Relationship), 구문적 관계(Syntactic Relationship) 및 의미적 관계(Semantic Relationship)를 획득한다.

토크나이저 설계(Tokenizer Design)는 가역성(Reversibility)과 정보 보존(Information Preservation)도 고려해야 한다. 역토큰화(Detokenization)는 인코딩(Encoding) 과정에서 적용된 정규화 규칙(Normalization Rule)에 따라 생성된 토큰 시퀀스로부터 인간이 읽을 수 있는 정보를 복원한다. 따라서 토크나이저 버전 관리(Tokenizer Versioning), 어휘 사전 일관성(Vocabulary Consistency) 및 재현 가능한 구성 관리(Reproducible Configuration Management)가 필수적이다. 호환되지 않는 토큰 식별자 또는 변경된 분할 규칙(Segmentation Rule)은 모델의 동작과 체크포인트 호환성(Checkpoint Compatibility)을 저해할 수 있기 때문이다.

궁극적으로 토큰화는 수집된 데이터와 신경망 기반 언어 모델 아키텍처(Neural Language Model Architecture)를 연결하는 표현 기반(Representational Foundation)을 확립한다. 잘 설계된 토크나이저는 어휘 사전 포괄 범위(Vocabulary Coverage), 시퀀스 압축(Sequence Compression), 다국어 공정성(Multilingual Fairness), 의미적 보존(Semantic Preservation) 및 계산 효율성(Computational Efficiency) 사이의 균형을 유지한다. 이러한 특성은 후속 말뭉치 구축(Corpus Construction), 스케일링 특성(Scaling Behavior), 사전 학습 요구사항(Pretraining Requirement) 및 생성형 인공지능(Generative AI) 시스템의 실질적인 효과성에 직접적인 영향을 미친다.

## 08.02 Corpus Construction

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

말뭉치 구축(Corpus Construction)은 수집된 정보를 대규모 언어 모델(Large Language Model, LLM)의 사전 학습(Pretraining)에 적합한 구조화되고 신뢰할 수 있으며 계산 효율적인 데이터셋(Dataset)으로 변환하는 과정이다. 데이터 수집(Data Collection)이 정보 확보에 집중하고 토큰화(Tokenization)가 텍스트를 이산적인 계산 단위(Discrete Computational Unit)로 변환하는 반면, 말뭉치 구축은 이러한 자원을 효과적인 표현 학습(Representation Learning)과 일반화(Generalization)를 지원하는 체계적인 학습 데이터셋으로 통합한다.

사전 학습 말뭉치(Pretraining Corpus)는 일반적으로 웹 아카이브(Web Archive), 도서, 학술 출판물(Academic Publication), 기술 문서(Technical Documentation), 소스 코드 저장소(Source Code Repository) 및 다국어 자원(Multilingual Resource)의 정보를 포함한다. 각각의 출처는 서로 다른 언어 구조(Linguistic Structure), 지식 도메인(Knowledge Domain) 및 의사소통 패턴(Communication Pattern)을 제공한다. 이질적인 정보 출처(Heterogeneous Information Source)를 결합하면 기반 모델(Foundation Model)이 제한적으로 전문화된 데이터셋만으로 학습된 모델보다 더욱 광범위한 역량을 개발할 수 있다.

문서 추출(Document Extraction)은 말뭉치 구축의 필수적인 단계를 구성한다. 원시 자료(Raw Material)는 의미 있는 콘텐츠와 보조 정보를 모두 포함하는 HTML, PDF, XML, JSON, 마크다운(Markdown) 및 기타 문서 형식(Document Format)으로 존재하는 경우가 많다. 자동화된 추출 시스템(Automated Extraction System)은 탐색 메뉴, 광고, 서식 관련 불필요한 요소(Formatting Artifact) 및 관련성이 없는 메타데이터(Metadata)를 제거하면서 관련 텍스트 요소를 식별한다. 정확한 추출은 문서 구조(Document Structure)와 의미적 관계(Semantic Relationship)를 보존한다.

데이터 정제(Data Cleaning)는 손상된 문자, 불완전한 문서, 반복적인 표현, 인코딩 불일치(Encoding Inconsistency) 및 관련성이 없는 콘텐츠를 제거하여 말뭉치 품질(Corpus Quality)을 향상시킨다. 자동화된 처리 파이프라인(Automated Processing Pipeline)은 문제가 있는 자료를 식별하기 위해 정규 표현식(Regular Expression), 통계적 휴리스틱(Statistical Heuristic), 언어 식별 모델(Language Identification Model) 및 기계 학습 분류기(Machine Learning Classifier)를 활용한다. 정제 정책(Cleaning Policy)은 잡음 감소(Noise Reduction)와 가치 있지만 비정형적인 정보의 보존 사이에서 균형을 유지해야 한다.

품질 필터링(Quality Filtering)은 개별 문서가 학습 말뭉치(Training Corpus)에 포함되기 위한 사전 정의된 요구사항을 충족하는지를 결정한다. 평가 기준(Evaluation Criteria)에는 언어적 일관성(Linguistic Coherence), 정보 밀도(Informational Density), 문서 완전성(Document Completeness), 출처 신뢰성(Source Reliability) 및 구조적 일관성(Structural Consistency)이 포함될 수 있다. 모델 기반 품질 분류기(Model-Based Quality Classifier)는 규칙 기반 필터링(Rule-Based Filtering)을 보완할 수 있지만, 과도한 필터링은 전문 지식과 충분히 표현되지 않은 언어적 표현을 의도하지 않게 제거할 수 있다.

중복 제거(Deduplication)는 여러 출처에서 동일하거나 상당히 유사한 문서를 식별하여 중복 정보(Redundant Information)를 줄인다. 정확 일치 중복 제거(Exact Deduplication)는 일반적으로 암호학적 해싱(Cryptographic Hashing)을 활용하며, 근사 중복 제거(Approximate Deduplication)는 최소 해싱(MinHash), 지역 민감 해싱(Locality-Sensitive Hashing, LSH) 및 유사도 추정(Similarity Estimation)과 같은 기술을 활용한다. 효과적인 중복 제거는 계산 효율성(Computational Efficiency)을 향상시키고 과도한 암기(Memorization)를 줄이며 반복 정보의 불균형적인 영향력을 제한한다.

말뭉치 구성(Corpus Composition)은 다양한 정보 출처, 언어, 지식 도메인 및 문서 범주의 상대적인 표현 비율(Relative Representation)을 결정한다. 일반적인 웹 콘텐츠(Web Content)에 편중된 말뭉치는 광범위한 언어적 포괄 범위(Linguistic Coverage)를 제공할 수 있지만 과학적 또는 기술적 깊이가 부족할 수 있다. 전략적인 데이터 혼합 설계(Data Mixture Design)는 범용 정보와 전문화된 자료 사이의 균형을 유지하여 모델이 다양한 응용 환경에서 상호 보완적인 역량(Complementary Capability)을 획득할 수 있도록 한다.

다국어 말뭉치 구축(Multilingual Corpus Construction)은 언어적 표현(Linguistic Representation)과 자원 가용성(Resource Availability)에 대한 신중한 관리를 요구한다. 고자원 언어(High-Resource Language)는 일반적으로 자연적으로 수집된 데이터셋의 대부분을 차지하는 반면, 저자원 언어(Low-Resource Language)는 상대적으로 충분히 표현되지 않는다. 언어 인식 기반 샘플링(Language-Aware Sampling), 표적 데이터 확보(Targeted Data Acquisition) 및 제어된 과다 표본 추출(Controlled Oversampling)은 다국어 포괄 범위(Multilingual Coverage)를 향상시킬 수 있지만, 제한된 자원의 과도한 반복은 암기와 과적합(Overfitting)을 증가시킬 수 있다.

도메인 균형 조정(Domain Balancing)은 일반 지식(General Knowledge)과 전문 정보(Specialized Information) 사이의 적절한 관계를 확립한다. 과학 출판물(Scientific Publication), 수학 문서(Mathematical Document), 프로그래밍 자원(Programming Resource), 법률 자료 및 산업 문서는 서로 다른 추론 패턴(Reasoning Pattern)과 전문 용어를 제공한다. 도메인별 샘플링 전략(Domain-Specific Sampling Strategy)은 개발자가 범용 기반 모델(General-Purpose Foundation Model)에 요구되는 일반화 특성을 유지하면서 목표 역량(Targeted Capability)을 강화할 수 있도록 한다.

데이터 오염 방지(Data Contamination Prevention)는 후보 학습 자료(Candidate Training Material)에서 벤치마크 문제(Benchmark Question), 참조 정답(Reference Answer) 및 시험 문서를 식별하여 모델 평가(Model Evaluation)의 타당성(Validity)을 보호한다. 정확 일치(Exact Matching), 근사 유사도 탐지(Approximate Similarity Detection) 및 시간 기반 필터링(Temporal Filtering)은 학습 데이터셋(Training Dataset)과 평가 데이터셋(Evaluation Dataset) 사이의 의도하지 않은 중복을 줄이는 데 도움을 준다. 독립적인 검증 말뭉치(Independent Validation Corpus)는 실질적인 일반화(Genuine Generalization)와 암기된 정보를 구분하기 위한 추가적인 메커니즘을 제공한다.

개인정보 보호(Privacy Protection)와 라이선스 준수(Licensing Compliance)는 말뭉치 구축 과정 전반에 통합되어야 한다. 민감한 개인정보(Sensitive Personal Information), 기밀 기록(Confidential Record), 인증 자격 증명(Authentication Credential) 및 적절한 사용 권한이 없는 자료는 체계적인 식별과 관리를 요구한다. 민감 정보 삭제(Redaction), 제외(Exclusion), 접근 제한(Access Restriction) 및 데이터 출처 추적(Provenance Tracking)은 법적, 운영적 및 정보 보안 위험(Information Security Risk)을 줄이면서 책임 있는 데이터셋 거버넌스(Dataset Governance)를 확립하는 데 도움을 준다.

문서 필터링(Document Filtering)과 정규화(Normalization)가 완료되면 토큰화는 준비된 말뭉치를 신경망 학습(Neural Network Training)에 적합한 수치적 토큰 시퀀스(Numerical Token Sequence)로 변환한다. 토큰화된 문서는 고정 길이 시퀀스(Fixed-Length Sequence)로 분할되거나 계산 자원 활용률(Computational Utilization)을 향상시키기 위해 시퀀스 패킹(Sequence Packing)을 통해 결합될 수 있다. 적절한 문서 경계 표시자(Document Boundary Marker)와 어텐션 마스킹 정책(Attention Masking Policy)은 관련성이 없는 문서 사이의 관계를 관리하고 의미 있는 문맥 정보(Contextual Information)를 보존하는 데 도움을 준다.

데이터 샘플링(Data Sampling)은 사전 학습 과정에서 서로 다른 말뭉치 구성요소(Corpus Component)가 제시되는 빈도와 순서를 결정한다. 균등 샘플링(Uniform Sampling)은 규모가 큰 정보 출처에 유리하게 작용할 수 있는 반면, 가중치 기반 샘플링(Weighted Sampling)은 가치가 높거나 충분히 표현되지 않은 도메인에 대한 노출을 증가시킬 수 있다. 교육과정 학습(Curriculum Learning)과 동적 데이터 혼합 전략(Dynamic Data Mixture Strategy)은 학습 단계별로 샘플링 분포(Sampling Distribution)를 조정하여 학습 효율성(Learning Efficiency)과 전문화된 모델 역량을 향상시킬 수 있다.

대규모 말뭉치 저장(Large-Scale Corpus Storage)은 효율적인 직렬화(Serialization), 데이터셋 샤딩(Dataset Sharding), 압축(Compression) 및 분산 접근 메커니즘(Distributed Access Mechanism)을 요구한다. 이진 토큰 표현(Binary Token Representation)과 인덱스 기반 데이터 형식(Indexed Data Format)은 저장 공간 요구사항(Storage Requirement)을 줄이고 학습 데이터 검색(Training Data Retrieval)을 가속화할 수 있다. 균형 잡힌 샤드 구축(Balanced Shard Construction), 결정론적 무작위화(Deterministic Randomization) 및 분산 데이터 로딩(Distributed Data Loading)은 컴퓨팅 장치 사이의 불필요한 중복을 방지하면서 일관된 학습 처리량(Training Throughput)을 유지하는 데 도움을 준다.

말뭉치 검증(Corpus Validation)은 구축된 데이터셋이 기술적, 통계적, 언어적 및 거버넌스 요구사항(Governance Requirement)을 충족하는지를 평가한다. 주요 지표(Indicator)에는 토큰 수(Token Count), 문서 길이 분포(Document Length Distribution), 언어별 비율(Language Proportion), 도메인 포괄 범위(Domain Coverage), 중복률(Duplication Rate) 및 품질 필터링 결과가 포함된다. 소규모 모델을 활용한 실험적 사전 학습(Experimental Pretraining)은 비용이 많이 소요되는 대규모 학습을 수행하기 전에 다양한 말뭉치 구성(Corpus Configuration)의 효과에 대한 추가적인 근거를 제공할 수 있다.

말뭉치 버전 관리(Corpus Versioning)는 데이터셋 매니페스트(Dataset Manifest), 출처 식별자(Source Identifier), 처리 구성(Processing Configuration), 토크나이저 버전(Tokenizer Version), 샘플링 가중치(Sampling Weight) 및 변환 이력(Transformation History)을 보존함으로써 재현성(Reproducibility)을 확립한다. 이러한 기록은 개발자가 성능 차이를 조사하고 학습 실험을 재현하며 점진적인 데이터셋 개선(Incremental Dataset Improvement)을 관리할 수 있도록 한다. 변경 불가능한 데이터셋 스냅샷(Immutable Dataset Snapshot)과 통제된 릴리스 절차(Controlled Release Procedure)는 모델 개발 수명주기(Model Development Lifecycle) 전반에 걸쳐 추적성(Traceability)을 강화한다.

궁극적으로 말뭉치 구축은 이질적인 정보를 대규모 언어 모델의 사전 학습을 위한 일관된 계산 기반(Computational Foundation)으로 변환한다. 그 효과는 데이터 품질(Data Quality), 다양성(Data Diversity), 표현 포괄 범위(Representational Coverage), 계산 효율성 및 책임 있는 거버넌스(Responsible Governance) 사이의 균형에 따라 결정된다. 신중하게 설계된 말뭉치는 후속 스케일링 법칙 분석(Scaling Law Analysis), 컴퓨팅 자원 추정(Compute Resource Estimation) 및 신뢰할 수 있는 사전 학습 파이프라인 실행(Pretraining Pipeline Execution)을 위한 기반을 제공한다.

## 08.03 Scaling Laws

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

스케일링 법칙(Scaling Law)은 대규모 언어 모델(Large Language Model, LLM)의 성능과 모델 매개변수(Model Parameter), 학습 데이터(Training Data), 계산 용량(Computational Capacity)을 포함하여 사전 학습(Pretraining)에 할당되는 기본 자원 사이의 경험적 관계(Empirical Relationship)를 설명한다. 이러한 관계는 자원이 증가함에 따라 언어 모델링 성능(Language Modeling Performance)이 어떻게 향상되는지를 이해하고, 실질적인 제약 조건(Practical Constraint)에서 효율적인 대규모 학습 전략(Large-Scale Training Strategy)을 설계하기 위한 정량적 기반(Quantitative Foundation)을 제공한다.

사전 학습 과정에서 언어 모델의 성능은 일반적으로 예측된 토큰 확률(Predicted Token Probability)과 관측된 목표 토큰(Observed Target Token) 사이의 차이를 측정하는 교차 엔트로피 손실(Cross-Entropy Loss)을 활용하여 평가된다. 모델 크기(Model Size), 데이터셋 크기(Dataset Size) 및 학습 연산량(Training Computation)이 증가함에 따라 검증 손실(Validation Loss)은 대체로 예측 가능한 수학적 관계(Mathematical Relationship)에 따라 감소한다. 이러한 패턴은 연구자가 소규모 실험 구성(Experimental Configuration)을 활용하여 더 큰 모델의 성능을 추정할 수 있도록 한다.

거듭제곱 법칙 관계(Power-Law Relationship)는 신경망 스케일링 법칙(Neural Scaling Law)의 핵심적인 수학적 기반(Mathematical Foundation)을 구성한다. 일반적인 수식은 검증 손실을 L(X) = L_inf + A × X\^(-α)로 표현하며, 여기서 X는 스케일링 변수(Scaling Variable), L_inf는 추정된 비가역적 최소 손실(Irreducible Loss), A는 적합 계수(Fitted Coefficient), α는 스케일링 지수(Scaling Exponent)를 나타낸다. 양의 스케일링 지수는 추가적인 자원이 모델 손실(Model Loss)을 점진적으로 감소시킨다는 것을 의미하지만, 한계 개선 효과(Marginal Improvement)는 일반적으로 감소한다.

모델 크기 스케일링(Model Size Scaling)은 학습 가능한 매개변수(Trainable Parameter)의 수와 언어 모델링 성능 사이의 관계를 분석한다. 매개변수 수(Parameter Count)의 증가는 일반적으로 신경망(Neural Network)의 표현 용량(Representational Capacity)을 확장하여 모델이 더욱 복잡한 통계적 관계(Statistical Relationship)와 지식 구조(Knowledge Structure)를 포착할 수 있도록 한다. 그러나 학습 데이터, 최적화 품질(Optimization Quality) 또는 계산 자원(Computational Resource)이 충분하지 않으면 추가적인 매개변수가 비례적인 성능 향상(Proportional Improvement)을 보장하지는 않는다.

데이터 스케일링(Data Scaling)은 학습 토큰(Training Token)의 수가 증가함에 따라 모델 성능이 어떻게 변화하는지를 설명한다. 더욱 크고 다양한 말뭉치(Corpus)는 언어 모델을 추가적인 언어 패턴(Linguistic Pattern), 사실적 연관성(Factual Association) 및 도메인별 정보(Domain-Specific Information)에 노출시킨다. 그러나 추가 학습 데이터의 효과는 데이터 품질(Data Quality), 다양성(Data Diversity), 중복성(Redundancy) 및 분포(Distribution)에 따라 달라진다. 동일한 정보에 반복적으로 노출되는 것은 실질적으로 유용한 정보와 비교하여 점차 감소하는 학습 효과를 제공할 수 있다.

계산 스케일링(Computational Scaling)은 모델 크기와 학습 데이터를 통합된 자원 프레임워크(Unified Resource Framework)로 결합한다. 일반적인 밀집형 트랜스포머 언어 모델(Dense Transformer Language Model)의 전체 사전 학습 연산량은 근사적으로 C = 6ND로 표현할 수 있으며, 여기서 N은 모델 매개변수의 수를 나타내고 D는 학습 토큰의 수를 나타낸다. 이러한 근사식(Approximation)은 아키텍처 및 구현상의 가정(Architectural and Implementation Assumption)을 전제로 순전파(Forward Propagation)와 역전파(Backward Propagation)에 관련된 부동소수점 연산량(Floating-Point Operations, FLOPs)을 추정한다.

초기 신경망 언어 모델 스케일링 연구(Neural Language Model Scaling Research), 특히 카플란 스케일링 법칙(Kaplan Scaling Law)은 모델 크기, 데이터셋 크기, 계산 자원 및 언어 모델링 손실(Language Modeling Loss) 사이에 예측 가능한 관계가 존재한다는 것을 입증하였다. 이러한 연구 결과는 점차 대규모화되는 트랜스포머 아키텍처(Transformer Architecture)의 개발을 촉진하였으며, 경험적 스케일링 분석(Empirical Scaling Analysis)을 기반 모델 연구(Foundation Model Research)와 계산 자원 계획(Computational Resource Planning)을 위한 중요한 방법론(Methodology)으로 확립하였다.

이후의 계산 최적 스케일링 연구(Compute-Optimal Scaling Research)는 일반적으로 친칠라 스케일링 법칙(Chinchilla Scaling Law)과 관련되며, 모델 매개변수와 학습 토큰 사이의 균형을 유지하는 중요성을 강조하였다. 실험 결과(Experimental Finding)는 많은 초기 대규모 언어 모델이 매개변수 수에 비해 불충분하게 학습(Undertraining)되었음을 나타냈다. 고정된 계산 예산(Fixed Computational Budget)에서 모델 크기만 증가시키는 대신 학습 데이터에 추가적인 자원을 할당하면 더욱 우수한 성능을 달성할 수 있다.

계산 최적 학습(Compute-Optimal Training)은 지정된 계산 예산 내에서 검증 손실을 최소화하는 모델 크기와 학습 데이터셋 크기의 조합을 식별하는 것을 목표로 한다. 일반적으로 사용되는 수식은 손실을 L(N,D) = E + A/N\^α + B/D\^β로 표현하며, 여기서 E는 추정된 비가역적 최소 손실(Irreducible Loss)을 나타내고 나머지 항은 유한한 모델 용량(Finite Model Capacity)과 학습 데이터에 관련된 한계를 설명한다. 적합 계수(Fitted Coefficient)는 자원 할당 의사결정(Resource Allocation Decision)을 위한 지침을 제공한다.

스케일링 법칙은 수확 체감의 원리(Principle of Diminishing Returns)도 보여준다. 모델의 규모가 증가하고 학습 데이터셋이 확장됨에 따라 동일한 절대적 검증 손실 감소(Absolute Reduction in Validation Loss)를 달성하기 위해서는 일반적으로 점점 더 많은 자원이 필요하다. 이러한 특성은 가속기 조달(Accelerator Procurement), 에너지 소비(Energy Consumption), 학습 기간(Training Duration), 인프라 투자(Infrastructure Investment) 및 기반 모델 개발의 지속 가능성(Sustainability)과 관련된 경제적 및 공학적 과제를 발생시킨다.

데이터 품질(Data Quality)은 기존의 매개변수 및 토큰 스케일링 관계만으로는 완전히 포착하기 어려운 추가적인 차원(Dimension)을 제공한다. 고품질의 다양하고 신중하게 선별된 학습 말뭉치(Curated Training Corpus)는 중복되거나 신뢰성이 낮은 정보를 포함하는 더 큰 데이터 집합과 비교하여 학습 효율성(Learning Efficiency)을 향상시킬 수 있다. 따라서 효과적인 데이터 스케일링은 단순한 토큰 수(Raw Token Count)뿐만 아니라 정보 가치(Informational Value), 도메인 구성(Domain Composition), 다국어 표현(Multilingual Representation) 및 데이터 오염 방지(Contamination Prevention)를 함께 고려해야 한다.

아키텍처 스케일링(Architectural Scaling)은 추가적인 매개변수와 계산 자원이 얼마나 효과적으로 성능 향상으로 이어지는지에 영향을 미친다. 밀집형 트랜스포머(Dense Transformer)는 각 순전파 과정에서 대부분의 매개변수를 활성화하는 반면, 전문가 혼합 아키텍처(Mixture-of-Experts Architecture, MoE)는 매개변수의 일부 집합을 선택적으로 활성화한다. 희소 어텐션(Sparse Attention), 매개변수 공유(Parameter Sharing) 및 대안적인 시퀀스 처리 메커니즘(Alternative Sequence Processing Mechanism)은 계산 요구사항(Computational Requirement)을 변화시킬 수 있으므로 신뢰할 수 있는 성능 추정을 위해 아키텍처별 스케일링 분석(Architecture-Specific Scaling Analysis)이 필요하다.

문맥 길이 스케일링(Context Length Scaling)은 기존의 전체 자기 어텐션(Full Self-Attention)이 시퀀스 길이(Sequence Length)에 대해 이차 계산 복잡도(Quadratic Computational Complexity)를 가지므로 추가적인 계산상의 고려사항을 발생시킨다. 문맥 창(Context Window)의 확장은 모델이 더 긴 문서와 더욱 광범위한 관계를 처리할 수 있도록 하지만, 메모리 요구사항(Memory Requirement)과 계산 요구사항도 증가시킨다. 효율적인 어텐션 구현(Efficient Attention Implementation)과 대안적 아키텍처(Alternative Architecture)는 이러한 비용을 줄일 수 있지만 모든 스케일링 한계를 반드시 제거하는 것은 아니다.

창발적 역량(Emergent Capability)은 언어 모델의 규모가 증가함에 따라 상당한 수준으로 향상되는 것으로 나타나는 행동 특성을 설명한다. 이러한 역량에는 소수 예제 학습(Few-Shot Learning), 수학적 추론(Mathematical Reasoning), 다국어 전이(Multilingual Transfer) 및 복잡한 명령 처리(Complex Instruction Processing)가 포함될 수 있다. 그러나 외견상 나타나는 창발 현상(Apparent Emergence)은 평가 지표(Evaluation Metric), 벤치마크 설계(Benchmark Design) 및 성능 임계값(Performance Threshold)에 따라 달라질 수 있다. 기반 예측 성능(Underlying Predictive Performance)의 점진적인 향상이 반드시 내재적 지능(Intrinsic Intelligence)의 급격한 변화를 의미하는 것은 아니다.

실질적인 스케일링 분석(Practical Scaling Analysis)은 다양한 모델 크기, 학습 토큰 예산(Training Token Budget) 및 계산 구성(Computational Configuration)을 포함하는 통제된 실험(Controlled Experiment)에 의존한다. 연구자는 관측된 검증 손실에 경험적 관계를 적합시키고 더 큰 자원 할당 조건에서 예상되는 성능을 외삽(Extrapolation)한다. 신뢰할 수 있는 예측(Reliable Prediction)을 위해서는 일관된 아키텍처(Consistent Architecture), 비교 가능한 데이터 분포(Comparable Data Distribution), 안정적인 최적화 절차(Stable Optimization Procedure) 및 실험적으로 관측된 범위를 벗어나는 불확실성(Uncertainty)에 대한 명시적인 고려가 필요하다.

추론 인식형 스케일링(Inference-Aware Scaling)은 배포된 언어 모델의 전체 수명주기 운영 비용(Lifetime Operational Cost)을 고려함으로써 자원 최적화(Resource Optimization)의 범위를 사전 학습 이후까지 확장한다. 상당히 많은 토큰으로 학습된 소규모 모델은 더 큰 계산 최적 모델(Compute-Optimal Model)과 비교하여 우수한 성능과 낮은 추론 비용(Inference Cost)을 제공할 수 있다. 따라서 운영 지향적 스케일링 전략(Production-Oriented Scaling Strategy)은 학습 비용(Training Expenditure), 추론 지연시간(Inference Latency), 메모리 요구사항, 배포 빈도(Deployment Frequency) 및 예상 서비스 수요(Expected Service Demand) 사이의 균형을 유지한다.

궁극적으로 스케일링 법칙은 기반 모델 개발(Foundation Model Development) 전반에서 모델 용량(Model Capacity), 말뭉치 크기(Corpus Size), 계산 자원 및 예상 성능(Expected Performance)을 조율하기 위한 경험적 공학 프레임워크(Empirical Engineering Framework)를 제공한다. 스케일링 법칙은 보편적인 물리 법칙(Universal Physical Law)이 아니며 사실적 정확성(Factual Accuracy), 추론 신뢰성(Reasoning Reliability) 또는 안전한 행동(Safe Behavior)을 보장할 수 없다. 그 실질적인 가치는 근거에 기반한 자원 할당(Informed Resource Allocation), 실험 계획(Experimental Planning), 계산 요구사항 추정(Compute Requirement Estimation) 및 효율적인 사전 학습 파이프라인 설계(Pretraining Pipeline Design)를 지원하는 데 있다.

## 08.04 Compute Requirements

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 언어 모델(Large Language Model, LLM)의 사전 학습(Pretraining)을 위한 계산 요구사항(Compute Requirement)은 수십억 또는 수조 개의 모델 매개변수(Model Parameter)를 최적화하는 데 필요한 처리 용량(Processing Capacity), 메모리 자원(Memory Resource), 저장소 인프라(Storage Infrastructure), 통신 대역폭(Communication Bandwidth) 및 에너지를 포괄한다. 정확한 자원 추정(Resource Estimation)은 학습 실현 가능성(Training Feasibility)을 판단하고 적절한 하드웨어 아키텍처(Hardware Architecture)를 선택하며, 계산 예산(Computational Budget)을 수립하고 확장 가능한 사전 학습 환경(Scalable Pretraining Environment)을 설계하는 데 필수적이다.

언어 모델 사전 학습의 전체 계산 작업량(Total Computational Workload)은 주로 모델 아키텍처(Model Architecture), 매개변수 수(Parameter Count), 학습 토큰 규모(Training Token Volume) 및 시퀀스 길이(Sequence Length)에 따라 결정된다. 일반적인 밀집형 트랜스포머 아키텍처(Dense Transformer Architecture)의 학습 연산량(Training Computation)은 근사적으로 C = 6ND로 표현할 수 있으며, 여기서 N은 모델 매개변수의 수를 나타내고 D는 처리된 학습 토큰의 수를 나타낸다. 이러한 근사식(Approximation)은 필요한 부동소수점 연산량(Floating-Point Operations, FLOPs)에 대한 초기 추정치를 제공한다.

그래픽 처리 장치(Graphics Processing Unit, GPU)와 텐서 처리 장치(Tensor Processing Unit, TPU)는 현대적인 언어 모델 사전 학습을 위한 주요 계산 가속기(Computational Accelerator)를 구성한다. 이러한 장치는 행렬 곱셈(Matrix Multiplication), 텐서 연산(Tensor Operation) 및 신경망 연산(Neural Network Computation)에 최적화된 광범위한 병렬 처리 능력(Parallel Processing Capability)을 제공한다. 가속기 선택(Accelerator Selection)은 산술 연산 처리량(Arithmetic Throughput), 메모리 용량(Memory Capacity), 메모리 대역폭(Memory Bandwidth), 상호 연결 성능(Interconnection Performance), 소프트웨어 호환성(Software Compatibility) 및 운영 비용(Operational Cost)에 따라 결정된다.

가속기 메모리 요구사항(Accelerator Memory Requirement)은 모델 매개변수의 저장 범위를 넘어선다. 사전 학습에는 기울기(Gradient), 최적화기 상태(Optimizer State), 중간 활성화 값(Intermediate Activation), 임시 계산 버퍼(Temporary Computational Buffer) 및 통신 연산(Communication Operation)을 위한 메모리도 필요하다. 아담(Adam)과 같은 최적화기(Optimizer)는 학습 가능한 각 매개변수에 대한 추가적인 통계 정보를 유지하므로 메모리 소비량(Memory Consumption)을 상당히 증가시킨다. 결과적으로 학습 메모리 요구사항(Training Memory Requirement)은 추론(Inference)에 필요한 메모리보다 수배 이상 커지는 경우가 많다.

혼합 정밀도 학습(Mixed-Precision Training)은 적절한 경우 FP16, BF16 및 FP8과 같은 수치 형식(Numerical Format)을 활용하여 계산 및 메모리 요구사항을 줄인다. 저정밀도 산술 연산(Lower-Precision Arithmetic)은 가속기가 메모리 대역폭 소비량(Memory Bandwidth Consumption)을 줄이면서 텐서 연산을 더욱 효율적으로 수행할 수 있도록 한다. 그러나 학습 과정에서 수렴 신뢰성(Convergence Reliability)을 유지하고 수치적 오류(Numerical Error)를 방지하기 위해 고정밀도 누적 연산(Higher-Precision Accumulation), 최적화기 상태 및 수치적 안정성 메커니즘(Numerical Stability Mechanism)이 여전히 필요할 수 있다.

데이터 병렬화(Data Parallelism)는 논리적으로 동일한 모델 복제본(Model Replica)을 유지하면서 학습 배치(Training Batch)를 여러 가속기에 분산한다. 각 가속기는 학습 사례의 부분집합(Subset)을 독립적으로 처리하고 지역 기울기(Local Gradient)를 계산하며, 이후 참여 장치 사이에서 기울기를 동기화한다. 데이터 병렬화는 학습 처리량(Training Throughput)을 증가시키지만, 기울기 동기화(Gradient Synchronization)는 통신 오버헤드(Communication Overhead)를 발생시키므로 가속기 수가 증가함에 따라 확장성(Scalability)을 제한할 수 있다.

텐서 병렬화(Tensor Parallelism)는 개별 신경망 연산과 매개변수 행렬(Parameter Matrix)을 여러 가속기에 걸쳐 분할한다. 이러한 접근 방식은 개별 계층(Individual Layer)의 메모리 요구량이 단일 장치의 메모리 용량을 초과하는 모델의 학습을 가능하게 한다. 효율적인 텐서 병렬화는 순전파(Forward Propagation)와 역전파(Backward Propagation) 과정에서 참여 가속기 사이에 중간 계산 결과(Intermediate Computational Result)를 빈번하게 교환해야 하므로 고대역폭(High Bandwidth) 및 저지연시간(Low Latency) 통신을 요구한다.

파이프라인 병렬화(Pipeline Parallelism)는 신경망 계층(Neural Network Layer)을 서로 다른 가속기에 분산된 순차적 계산 단계(Sequential Computational Stage)로 분할한다. 학습 마이크로배치(Training Microbatch)는 이러한 단계를 순차적으로 이동하며, 여러 장치가 모델의 서로 다른 부분을 동시에 실행할 수 있도록 한다. 효과적인 파이프라인 스케줄링(Pipeline Scheduling)은 각 단계의 계산 작업량, 활성화 메모리 요구사항(Activation Memory Requirement) 및 통신 비용(Communication Cost) 사이의 균형을 유지하면서 파이프라인 버블(Pipeline Bubble)이라고 하는 유휴 시간(Idle Period)을 최소화한다.

제로 중복 최적화기(Zero Redundancy Optimizer, ZeRO), 완전 샤딩 데이터 병렬화(Fully Sharded Data Parallelism, FSDP) 및 활성화 체크포인팅(Activation Checkpointing)과 같은 메모리 최적화 기술(Memory Optimization Technique)은 가속기 메모리를 더욱 효율적으로 활용할 수 있도록 한다. 매개변수, 기울기 및 최적화기 상태의 샤딩(Sharding)은 메모리 요구사항을 여러 장치에 분산한다. 반면 활성화 체크포인팅은 역전파 과정에서 선택된 중간 활성화 값을 재계산(Recomputation)함으로써 추가적인 계산 비용을 감수하는 대신 메모리 소비량을 감소시킨다.

통신 인프라(Communication Infrastructure)는 사전 학습이 여러 컴퓨팅 노드(Computing Node)로 확장됨에 따라 점점 더 중요해진다. NVLink, NVSwitch, 인피니밴드(InfiniBand) 및 원격 직접 메모리 접근(Remote Direct Memory Access, RDMA)과 같은 고속 상호 연결 기술(High-Speed Interconnect Technology)은 효율적인 집단 통신(Collective Communication)과 분산 동기화(Distributed Synchronization)를 지원한다. 불충분한 네트워크 대역폭(Network Bandwidth)이나 과도한 통신 지연시간(Communication Latency)은 가속기 활용률(Accelerator Utilization)을 감소시키고 전체 학습 기간(Total Training Duration)을 상당히 증가시킬 수 있다.

시퀀스 길이(Sequence Length)는 기존의 전체 자기 어텐션(Full Self-Attention)이 시퀀스 길이에 대해 이차 계산 복잡도(Quadratic Computational Complexity)를 나타내므로 계산 및 메모리 요구사항에 직접적인 영향을 미친다. 더 긴 학습 시퀀스(Training Sequence)는 확장된 문맥적 관계(Extended Contextual Relationship)에 대한 학습 기회를 증가시키지만 어텐션 관련 작업량(Attention-Related Workload)도 증가시킨다. 플래시 어텐션(FlashAttention)과 같은 메모리 효율적 어텐션 구현(Memory-Efficient Attention Implementation)은 전체 어텐션의 이차 산술 연산 복잡도를 제거하지 않으면서 메모리 트래픽(Memory Traffic)과 중간 저장 공간 요구사항(Intermediate Storage Requirement)을 줄인다.

저장소 인프라(Storage Infrastructure)는 토큰화된 학습 말뭉치(Tokenized Training Corpus), 데이터셋 메타데이터(Dataset Metadata), 모델 체크포인트(Model Checkpoint), 최적화기 상태 및 실험 기록(Experimental Record)을 수용해야 한다. 대규모 사전 학습 시스템은 고성능 병렬 파일 시스템(High-Performance Parallel File System), 분산 객체 저장소(Distributed Object Storage) 및 로컬 솔리드 스테이트 저장소(Local Solid-State Storage)를 빈번하게 활용한다. 효율적인 데이터 샤딩(Data Sharding), 비동기 로딩(Asynchronous Loading) 및 사전 인출(Prefetching)은 저장소 병목 현상(Storage Bottleneck)이 계산 작업을 중단시키고 가속기 활용률을 감소시키는 것을 방지하는 데 도움을 준다.

학습 기간(Training Duration)은 전체적으로 필요한 부동소수점 연산량을 가속기 클러스터(Accelerator Cluster)의 총 유효 계산 처리량(Aggregate Effective Computational Throughput)으로 나누어 추정할 수 있다. 유효 처리량(Effective Throughput)은 통신 오버헤드, 메모리 제약(Memory Limitation), 동기화 지연(Synchronization Delay) 및 소프트웨어 비효율성(Software Inefficiency)으로 인해 이론적 최대 성능(Theoretical Peak Performance)과 차이가 발생한다. 모델 부동소수점 연산 활용률(Model FLOPs Utilization, MFU)은 가용 계산 용량이 모델 학습을 얼마나 효율적으로 지원하는지를 평가하기 위한 유용한 지표(Indicator)를 제공한다.

에너지 소비량(Energy Consumption)과 운영 지출(Operational Expenditure)은 대규모 사전 학습에서 중요한 고려사항을 구성한다. 가속기 전력 소비량(Accelerator Power Consumption), 냉각 시스템(Cooling System), 네트워크 장비(Networking Equipment), 저장소 인프라 및 시설 운영 부대 비용(Facility Overhead)은 전체 에너지 요구사항(Total Energy Requirement)에 영향을 미친다. 따라서 계산 비용 추정(Computational Cost Estimation)은 하드웨어 구매 또는 임대 비용(Hardware Acquisition or Rental Expense), 전력 소비량(Electricity Consumption), 인프라 활용률(Infrastructure Utilization), 유지보수 요구사항(Maintenance Requirement) 및 예상 학습 기간(Expected Training Duration)을 포함해야 한다.

장애 허용성(Fault Tolerance)은 대규모 가속기 클러스터에서 장시간 학습을 수행할수록 하드웨어 장애(Hardware Failure), 통신 중단(Communication Interruption) 및 소프트웨어 불안정성(Software Instability)에 노출될 가능성이 증가하기 때문에 필수적이다. 주기적인 체크포인팅(Periodic Checkpointing)은 모델 매개변수, 최적화기 상태, 학습률 스케줄(Learning Rate Schedule) 및 데이터 로딩 진행 상태(Data Loading Progress)를 보존한다. 자동화된 복구 메커니즘(Automated Recovery Mechanism)과 분산 모니터링(Distributed Monitoring)은 중단 과정에서 손실되는 계산 자원을 줄이고 전체적인 학습 신뢰성(Training Reliability)을 향상시킨다.

계산 요구사항 계획(Compute Requirement Planning)은 경험적 스케일링 법칙(Empirical Scaling Law), 예비 벤치마킹(Preliminary Benchmarking), 메모리 프로파일링(Memory Profiling) 및 분산 성능 측정(Distributed Performance Measurement)을 포함해야 한다. 소규모 실험(Small-Scale Experiment)은 방대한 자원을 투입하기 전에 아키텍처 가정(Architectural Assumption)을 검증하고 달성 가능한 처리량(Achievable Throughput)을 추정하는 데 도움을 준다. 궁극적으로 효과적인 계산 자원 계획(Computational Planning)은 모델 성능과 실질적인 자원 제약(Resource Constraint) 사이의 균형을 유지하면서 확장 가능하고 경제적으로 지속 가능하며 재현 가능한 사전 학습 파이프라인(Pretraining Pipeline)을 구축하기 위한 기반을 확립한다.

## 08.05 Pretraining Pipelines

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

사전 학습 파이프라인(Pretraining Pipeline)은 대규모 언어 모델(Large Language Model, LLM)의 개발 과정에서 데이터 준비(Data Preparation), 모델 초기화(Model Initialization), 분산 연산(Distributed Computation), 최적화(Optimization), 평가(Evaluation) 및 체크포인트 관리(Checkpoint Management)를 조율하는 통합 공학 프레임워크(Integrated Engineering Framework)이다. 이는 방대한 학습 말뭉치(Training Corpus)와 계산 자원(Computational Resource)을 다양한 다운스트림 응용(Downstream Application)과 생성 작업(Generative Task)을 지원할 수 있는 사전 학습된 신경망 매개변수(Pretrained Neural Network Parameter)로 변환한다.

사전 학습 파이프라인의 설계는 모델 목표(Model Objective), 아키텍처 사양(Architectural Specification), 목표 역량(Target Capability) 및 계산 제약사항(Computational Constraint)을 정의하는 것에서 시작된다. 개발자는 예상 성능 요구사항(Expected Performance Requirement)에 따라 매개변수 수(Parameter Count), 트랜스포머 구성(Transformer Configuration), 문맥 길이(Context Length), 어휘 사전 크기(Vocabulary Size) 및 학습 토큰 예산(Training Token Budget)을 결정한다. 경험적 스케일링 법칙(Empirical Scaling Law)은 모델 용량(Model Capacity), 데이터셋 크기(Dataset Size) 및 가용 계산 자원 사이의 균형을 유지하기 위한 정량적 지침(Quantitative Guidance)을 제공한다.

데이터 준비(Data Preparation)는 데이터 수집(Data Collection), 문서 추출(Document Extraction), 품질 필터링(Quality Filtering), 중복 제거(Deduplication), 개인정보 보호(Privacy Protection) 및 말뭉치 구축(Corpus Construction)을 재현 가능한 처리 워크플로(Reproducible Processing Workflow)로 통합한다. 이질적인 출처(Heterogeneous Source)에서 확보한 원시 정보(Raw Information)는 자동화된 데이터 공학 작업(Automated Data Engineering Operation)을 통해 표준화된 학습 자료(Standardized Training Material)로 변환된다. 데이터셋 매니페스트(Dataset Manifest)와 출처 이력 기록(Provenance Record)은 원본 출처, 처리 구성(Processing Configuration) 및 말뭉치 버전(Corpus Version)에 관한 정보를 보존한다.

토큰화(Tokenization)는 사전에 정의된 토크나이저(Tokenizer)와 어휘 사전(Vocabulary)을 활용하여 준비된 텍스트 문서를 수치적 토큰 시퀀스(Numerical Token Sequence)로 변환한다. 토큰화된 문서는 이후 시퀀스 분할(Segmentation), 시퀀스 패킹(Sequence Packing) 및 문서 경계 관리(Document Boundary Management)를 통해 학습 시퀀스(Training Sequence)로 구성된다. 효율적인 시퀀스 구축(Sequence Construction)은 불필요한 패딩(Padding)을 최소화하고 관련 문맥적 관계(Contextual Relationship)를 보존하며 대규모 학습 과정에서 계산 자원 활용률(Computational Utilization)을 향상시킨다.

데이터셋 분배 메커니즘(Dataset Distribution Mechanism)은 확장 가능한 데이터 로딩 인프라(Scalable Data Loading Infrastructure)를 통해 준비된 학습 시퀀스를 계산 가속기(Computational Accelerator)에 전달한다. 데이터셋 샤딩(Dataset Sharding), 비동기 로딩(Asynchronous Loading), 사전 인출(Prefetching) 및 결정론적 무작위화(Deterministic Randomization)는 분산 작업자(Distributed Worker)가 학습 사례에 효율적으로 접근할 수 있도록 한다. 샘플링 정책(Sampling Policy)은 의도된 학습 데이터 분포(Training Data Distribution)를 유지하면서 다양한 언어, 지식 도메인(Knowledge Domain) 및 정보 출처에 대한 노출 빈도를 조절한다.

모델 초기화(Model Initialization)는 최적화가 시작되기 전에 신경망(Neural Network)의 초기 수치적 매개변수(Initial Numerical Parameter)를 설정한다. 적절한 가중치 초기화 전략(Weight Initialization Strategy)은 심층 트랜스포머 아키텍처(Deep Transformer Architecture) 전반에서 안정적인 활성화 분포(Activation Distribution)와 기울기 전파(Gradient Propagation)를 유지하는 데 도움을 준다. 초기화 구성(Initialization Configuration)은 초기 학습 불안정성(Early Training Instability)을 줄이기 위해 모델 깊이(Model Depth), 은닉 차원(Hidden Dimension), 정규화 메커니즘(Normalization Mechanism), 잔차 연결(Residual Connection) 및 수치 정밀도(Numerical Precision)를 고려해야 한다.

학습 목표(Training Objective)는 모델 매개변수를 최적화하는 데 사용되는 수학적 기준(Mathematical Criterion)을 정의한다. 자기회귀 언어 모델(Autoregressive Language Model)은 일반적으로 다음 토큰 예측(Next-Token Prediction)을 활용하며, 예측된 토큰 확률(Predicted Token Probability)과 관측된 목표 토큰(Observed Target Token) 사이의 교차 엔트로피 손실(Cross-Entropy Loss)을 계산한다. 인코더 기반 아키텍처(Encoder-Based Architecture)는 대신 마스킹 언어 모델링(Masked Language Modeling)을 활용할 수 있다. 이러한 자기 지도 학습 목표(Self-Supervised Objective)는 광범위한 수동 주석(Manual Annotation) 없이도 모델이 언어적 표현(Linguistic Representation)과 의미적 표현(Semantic Representation)을 획득할 수 있도록 한다.

최적화 과정(Optimization Process)은 순전파(Forward Propagation), 손실 계산(Loss Calculation), 역전파(Backward Propagation) 및 매개변수 갱신(Parameter Update)을 반복적으로 수행한다. AdamW와 같은 최적화기(Optimizer)는 학습 과정 전반에서 매개변수 조정(Parameter Adjustment)을 제어하기 위해 기울기 통계(Gradient Statistics)를 활용한다. 학습률 스케줄(Learning Rate Schedule), 준비 학습 구간(Warmup Period), 기울기 클리핑(Gradient Clipping), 가중치 감쇠(Weight Decay) 및 기울기 누적(Gradient Accumulation)은 수치적 안정성(Numerical Stability)을 유지하고 수렴 특성(Convergence Behavior)을 개선하며 방대한 학습 작업량 전반에서 효과적인 최적화를 지원한다.

분산 학습 인프라(Distributed Training Infrastructure)는 여러 가속기와 컴퓨팅 노드(Computing Node)에 걸쳐 계산 작업(Computational Operation)을 조율한다. 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism) 및 매개변수 샤딩(Parameter Sharding)은 모델 아키텍처와 하드웨어 제약사항(Hardware Constraint)에 따라 작업량을 분산한다. 하이브리드 병렬화 전략(Hybrid Parallelization Strategy)은 가속기 메모리 소비량(Accelerator Memory Consumption), 통신 오버헤드(Communication Overhead), 계산 처리량(Computational Throughput) 및 동기화 요구사항(Synchronization Requirement) 사이의 균형을 유지한다.

혼합 정밀도 학습(Mixed-Precision Training)과 메모리 최적화 메커니즘(Memory Optimization Mechanism)은 대규모 사전 학습의 효율성을 향상시킨다. BF16, FP16 및 FP8과 같은 수치 형식(Numerical Format)은 적절한 하드웨어의 지원을 받을 때 산술 연산 및 메모리 대역폭 요구사항(Memory Bandwidth Requirement)을 감소시킨다. 활성화 체크포인팅(Activation Checkpointing), 효율적인 어텐션 커널(Efficient Attention Kernel), 최적화기 상태 샤딩(Optimizer State Sharding) 및 최적화된 계산 라이브러리(Optimized Computational Library)는 허용 가능한 수치적 안정성을 유지하면서 자원 활용률(Resource Utilization)을 더욱 향상시킨다.

학습 오케스트레이션(Training Orchestration)은 분산 계산 자원의 할당(Allocation), 스케줄링(Scheduling), 실행(Execution) 및 조율(Coordination)을 관리한다. 클러스터 관리 시스템(Cluster Management System)과 분산 학습 프레임워크(Distributed Training Framework)는 작업자 초기화(Worker Initialization), 하드웨어 할당(Hardware Assignment), 통신 구성(Communication Configuration) 및 작업 실행(Workload Execution)을 자동화한다. 효과적인 오케스트레이션은 운영 복잡성(Operational Complexity)을 줄이고 이질적인 컴퓨팅 환경(Heterogeneous Computing Environment) 전반에서 일관된 실행을 지원한다.

지속적인 모니터링(Continuous Monitoring)은 사전 학습 과정 전반에서 모델 행동(Model Behavior)과 인프라 성능(Infrastructure Performance)에 대한 가시성(Visibility)을 제공한다. 학습 손실(Training Loss), 검증 손실(Validation Loss), 기울기 노름(Gradient Norm), 학습률(Learning Rate), 토큰 처리량(Token Throughput), 가속기 활용률(Accelerator Utilization), 메모리 소비량(Memory Consumption) 및 통신 지연시간(Communication Latency)은 중요한 운영 지표(Operational Indicator)를 구성한다. 자동화된 이상 탐지(Automated Anomaly Detection)는 수치적 불안정성(Numerical Instability), 예상하지 못한 손실 증가, 하드웨어 장애(Hardware Failure) 및 계산 효율성 저하를 식별하는 데 도움을 준다.

체크포인트 관리(Checkpoint Management)는 복구(Recovery), 재현성(Reproducibility) 및 후속 모델 개발(Subsequent Model Development)을 지원하기 위해 중간 학습 상태(Intermediate Training State)를 보존한다. 포괄적인 체크포인트(Comprehensive Checkpoint)는 모델 매개변수, 최적화기 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State), 난수 생성기 상태(Random Number Generator State) 및 데이터 로딩 진행 상태(Data Loading Progress)를 포함한다. 분산 체크포인팅(Distributed Checkpointing)과 비동기 저장 메커니즘(Asynchronous Storage Mechanism)은 예상하지 못한 학습 장애로부터의 복구를 가능하게 하면서 운영 중단(Operational Interruption)을 줄인다.

중간 평가(Intermediate Evaluation)는 독립적인 검증 데이터셋(Independent Validation Dataset)과 표준화된 벤치마크(Standardized Benchmark)를 활용하여 사전 학습의 특정 단계에서 모델 역량(Model Capability)을 측정한다. 평가에는 언어 모델링 성능(Language Modeling Performance), 지식 획득(Knowledge Acquisition), 수학적 추론(Mathematical Reasoning), 프로그래밍 역량(Programming Capability), 다국어 일반화(Multilingual Generalization) 및 문맥적 이해(Contextual Understanding)가 포함될 수 있다. 이러한 평가는 학습상의 결함(Training Deficiency)을 식별하고 자원 할당(Resource Allocation)의 방향을 설정하며 사전 학습을 지속하는 것이 여전히 유익한지를 판단하는 데 도움을 준다.

학습 안정성(Training Stability)과 장애 허용성(Fault Tolerance)은 운영 장애(Operational Failure)를 탐지하고 진단하며 복구하기 위한 체계적인 메커니즘(Systematic Mechanism)을 요구한다. 하드웨어 오작동(Hardware Malfunction), 통신 시간 초과(Communication Timeout), 손상된 데이터(Corrupted Data), 수치적 오버플로(Numerical Overflow) 및 예상하지 못한 손실 발산(Loss Divergence)은 대규모 학습을 중단시킬 수 있다. 자동화된 복구 절차(Automated Recovery Procedure), 체크포인트 복원(Checkpoint Restoration), 인프라 중복 구성(Infrastructure Redundancy) 및 통제된 구성 조정(Controlled Configuration Adjustment)은 계산 자원의 손실을 최소화하고 신뢰할 수 있는 실행(Reliable Execution)을 유지하는 데 도움을 준다.

사전 학습 파이프라인의 재현성(Pretraining Pipeline Reproducibility)은 포괄적인 버전 관리(Version Management)와 실험 문서화(Experimental Documentation)에 의존한다. 모델 구성(Model Configuration), 토크나이저 정의(Tokenizer Definition), 데이터셋 스냅샷(Dataset Snapshot), 소프트웨어 의존성(Software Dependency), 하드웨어 사양(Hardware Specification), 최적화 매개변수(Optimization Parameter) 및 난수 시드(Random Seed)는 체계적으로 기록되어야 한다. 재현성이 반드시 분산 환경(Distributed Environment) 전반에서 비트 단위로 동일한 결과(Bitwise-Identical Result)를 의미하는 것은 아니지만, 의미 있는 실험 비교(Experimental Comparison)와 기술 감사(Technical Auditing)를 가능하게 한다.

사전 학습이 완료되면 사전 학습 모델(Pretrained Model)은 후속 개발 단계(Subsequent Development Stage)에 진입하기 전에 최종 검증(Final Validation), 체크포인트 통합(Checkpoint Consolidation), 산출물 패키징(Artifact Packaging) 및 문서화(Documentation) 과정을 거친다. 성숙한 사전 학습 파이프라인(Mature Pretraining Pipeline)은 데이터 거버넌스(Data Governance), 계산 효율성(Computational Efficiency), 최적화 신뢰성(Optimization Reliability) 및 체계적인 평가(Systematic Evaluation)를 통합된 수명주기(Unified Lifecycle)로 결합한다. 이러한 파이프라인의 산출물은 미세 조정(Fine-Tuning), 명령어 튜닝(Instruction Tuning), 정렬(Alignment), 추론 최적화(Inference Optimization) 및 운영 환경 배포(Production Deployment)를 위한 기술적 기반(Technical Foundation)을 확립한다.
