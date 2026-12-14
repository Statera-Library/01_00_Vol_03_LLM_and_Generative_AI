# 24. Hallucination and Safety

## 24.00 Hallucination Foundations

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

환각(Hallucination)은 현대 생성형 인공지능(Generative AI), 특히 대규모 언어 모델(Large Language Models, LLMs)에서 나타나는 근본적인 문제 중 하나이다. 이는 인공지능 시스템이 설득력 있고 일관되며 문맥상 적절해 보이지만, 사실과 다르거나 근거가 부족하거나 완전히 조작된 정보를 생성하는 현상을 의미한다. 전통적인 소프트웨어 오류(Software Error)와 달리 환각은 유창한 자연어(Natural Language)를 통해 표현되는 경우가 많으므로, 독립적인 검증(Independent Verification) 없이는 사용자가 이를 인식하기 어렵다.

환각이 발생하는 근본적인 원인은 언어 생성(Language Generation)의 확률적 특성(Probabilistic Nature)과 밀접하게 관련되어 있다. 대규모 언어 모델은 방대한 학습 데이터(Training Data)에서 통계적 패턴(Statistical Pattern)을 학습하고, 다음에 등장할 가능성이 높은 토큰(Token)을 예측하여 응답을 생성한다. 생성 과정의 주요 목적은 모든 진술을 권위 있는 정보 출처와 독립적으로 대조하여 검증하는 것이 아니라, 그럴듯한 후속 내용을 생성하는 것이다. 따라서 언어적 개연성(Linguistic Plausibility)과 사실적 정확성(Factual Correctness)은 반드시 일치하지 않는다.

사전 학습(Pretraining) 과정에서 모델은 방대한 데이터셋(Dataset)을 통해 단어, 개념, 사실 및 문맥적 패턴(Contextual Pattern) 사이의 관계를 학습한다. 그러나 이러한 데이터셋에는 불완전한 정보, 오래된 지식, 상충하는 진술 및 일부 오류가 포함되어 있다. 모델은 검증된 사실을 완벽하게 검색하고 지속적으로 갱신할 수 있는 데이터베이스(Database)를 유지하는 대신, 이러한 패턴을 모델 매개변수(Model Parameter)에 압축하여 저장한다. 이러한 특성으로 인해 생성된 응답이 학습된 정보를 잘못 결합할 가능성이 본질적으로 존재한다.

또 다른 중요한 원인은 신경망(Neural Network) 내부의 지식 표현(Knowledge Representation)이 가지는 한계이다. 모델 매개변수는 모든 학습 사례를 명시적인 기록으로 저장하는 대신 분산된 통계적 표현(Distributed Statistical Representation)을 인코딩한다. 이러한 표현은 강력한 일반화(Generalization) 능력을 지원하지만, 정확한 사실 회상(Factual Recall)을 보장하지는 않는다. 모델이 익숙하지 않은 개체, 드문 기술적 세부 사항 또는 학습된 데이터 분포(Data Distribution)를 벗어난 질문을 접하면, 충분한 정보가 없음을 인식하는 대신 그럴듯한 개념의 조합을 생성할 수 있다.

환각은 사용자 프롬프트(User Prompt)의 모호성(Ambiguity)으로 인해 발생할 수도 있다. 자연어에는 불완전한 설명, 불명확한 참조 대상, 암묵적인 가정(Implicit Assumption) 및 여러 가지 가능한 해석이 포함되는 경우가 많다. 프롬프트가 충분한 정보를 제공하지 않으면 모델은 하나의 해석을 선택하고 이를 중심으로 응답을 구성할 수 있다. 선택된 해석이 잘못된 경우, 생성된 응답은 논리적으로 일관되어 보이면서도 사용자의 실제 의도(User Intent)를 충족하지 못할 수 있다.

환각의 특히 중요한 특징은 근거가 부족한 상황에서도 모델이 확신에 찬 설명을 생성하는 경향이 있다는 것이다. 언어 모델은 본질적으로 인간과 같은 방식으로 자신의 지식 한계(Knowledge Limitation)를 인식하지 못한다. 따라서 생성된 문장의 확신에 찬 표현을 사실적 확실성(Factual Certainty)을 측정하는 신뢰할 수 있는 지표로 해석해서는 안 된다. 상세한 설명, 전문적인 기술 용어(Technical Terminology) 또는 정밀한 수치적 진술이 반드시 해당 정보가 검증되었음을 의미하는 것은 아니다.

환각은 생성된 오류의 특성에 따라 여러 형태로 나타날 수 있다. 사실적 환각(Factual Hallucination)은 잘못된 날짜, 이름, 측정값, 과학적 주장 또는 역사적 사건을 포함한다. 문맥적 환각(Contextual Hallucination)은 모델이 제공된 대화 내용이나 참조 자료(Reference Material)와 일치하지 않는 정보를 생성할 때 발생한다. 논리적 환각(Logical Hallucination)은 주어진 전제로부터 도출될 수 없는 결론을 생성하는 현상이며, 인용 환각(Citation Hallucination)은 조작된 출판물, 존재하지 않는 참고 문헌 또는 잘못된 출처 표시(Source Attribution)를 포함한다.

또 다른 중요한 유형은 조작된 기술 정보(Fabricated Technical Information)와 관련된다. 소프트웨어 공학(Software Engineering)과 과학 연구(Scientific Research)에서 대규모 언어 모델은 존재하지 않는 응용 프로그램 인터페이스(Application Programming Interface, API), 잘못된 함수 매개변수(Function Parameter), 가상의 연구 논문 또는 근거가 없는 실험 결과를 생성할 수 있다. 이러한 출력은 실제 기술 문서(Technical Documentation)와 매우 유사한 형태를 가지므로 특히 문제가 될 수 있다. 사용자는 처음부터 유효하지 않았던 코드를 디버깅(Debugging)하거나 존재하지 않는 참고 문헌을 조사하는 데 상당한 시간을 소비할 수 있다.

환각은 일반적인 불확실성(Uncertainty) 및 불완전한 응답(Incomplete Answer)과도 구분해야 한다. 모델이 정보 부족을 명시적으로 인정하거나 제한 조건이 포함된 추정값(Qualified Estimate)을 제공하는 것은 반드시 환각에 해당하지 않는다. 마찬가지로 사소한 정보가 누락된 응답과 조작된 정보를 새롭게 포함하는 응답은 서로 다르다. 사실적 정확성(Factual Accuracy), 완전성(Completeness), 관련성(Relevance) 및 불확실성 처리(Uncertainty Handling)는 서로 다른 모델 품질(Model Quality)의 평가 차원이므로, 평가 절차(Evaluation Procedure)를 설계할 때 이러한 차이를 이해하는 것이 중요하다.

환각과 모델 확장(Model Scaling) 사이의 관계도 중요하다. 매개변수 수, 학습 데이터셋 및 컴퓨팅 자원(Computational Resource)을 증가시키면 언어 이해(Language Understanding)와 사실적 성능(Factual Performance)이 향상될 수 있지만, 이러한 개선이 환각을 완전히 제거하지는 못한다. 더 큰 모델은 강력한 추론(Reasoning) 능력과 광범위한 지식을 보유하면서도 근거가 부족한 진술을 생성할 수 있다. 모델 확장은 전반적인 역량을 향상시키지만, 신뢰할 수 있는 사실적 정보 생성을 위해서는 근거 검색(Evidence Retrieval), 검증(Verification), 불확실성 추정(Uncertainty Estimation) 및 출력 제어(Output Control)를 위한 추가적인 메커니즘이 필요하다.

생성 과정 자체도 토큰 샘플링(Token Sampling)을 통해 추가적인 불확실성을 발생시킨다. 온도(Temperature), 상위 K개 샘플링(Top-k Sampling), 누적 확률 샘플링(Top-p Sampling)은 추론(Inference) 과정에서 후보 토큰(Candidate Token)이 선택되는 방식에 영향을 미친다. 높은 샘플링 다양성(Sampling Diversity)은 더욱 다양한 응답을 생성할 수 있지만, 근거가 부족한 세부 정보가 포함될 가능성도 증가시킬 수 있다. 낮은 온도는 일반적으로 더욱 예측 가능한 출력을 유도하지만, 결정론적 생성(Deterministic Generation)이 사실적 정확성을 보장하지는 않는다. 따라서 샘플링 구성(Sampling Configuration)은 완전한 환각 방지 메커니즘이 아니라 운영상의 요소로 고려해야 한다.

문맥 창(Context Window)은 또 다른 중요한 한계를 발생시킨다. 관련 정보가 긴 대화나 문서 집합(Document Collection) 내부에 존재하더라도 모델은 해당 정보를 식별하거나 올바르게 통합하지 못할 수 있다. 관련성이 낮은 정보가 대량으로 포함되면 중요한 세부 정보에 대한 접근성이 감소할 수 있다. 장문 문맥 처리(Long-Context Processing)는 유사한 개체, 상충하는 진술 및 서로 다른 출처에서 비롯된 정보 사이의 혼동을 발생시킬 수도 있다. 따라서 효과적인 문맥 구성(Context Organization)과 정보 검색(Information Retrieval)은 신뢰할 수 있는 정보 생성의 중요한 구성요소이다.

환각은 기업용 및 산업용 인공지능(Enterprise and Industrial AI) 응용 분야에서 특히 중요하다. 생성된 정보가 기술적 의사결정(Technical Decision-Making), 운영 절차(Operational Procedure), 재무 평가(Financial Assessment) 및 안전 관련 활동(Safety-Related Activity)에 영향을 미칠 수 있기 때문이다. 잘못된 공학적 사양(Engineering Specification), 조작된 진단 설명(Diagnostic Explanation) 또는 근거가 부족한 유지보수 권고(Maintenance Recommendation)는 단순히 부정확한 텍스트 응답을 넘어서는 결과를 초래할 수 있다. 이러한 환경에서 인공지능이 생성한 정보는 적절한 근거와 검증(Validation)이 필요한 제안 결과로 취급해야 한다.

대규모 언어 모델이 자율 에이전트(Autonomous Agent) 및 물리적 인공지능(Physical AI) 시스템에 통합되면 이러한 문제는 더욱 중요해진다. 에이전트는 생성된 추론 결과를 기반으로 정보를 해석하고, 외부 도구(External Tool)를 호출하며, 소프트웨어 함수를 실행하고, 특정 행동을 개시할 수 있다. 잘못된 가정이 이러한 과정에 유입되면 후속 작업이 초기 오류를 증폭시킬 수 있다. 예를 들어 로봇공학(Robotics)에서는 언어 기반 추론(Language-Based Reasoning)을 검증된 인식(Perception), 위치 추정(Localization), 동작 계획(Motion Planning) 및 안전 제어(Safety Control)와 분리해야 한다. 중요한 물리적 행동은 근거가 부족한 언어 생성이 아니라 검증된 시스템 상태(System State)와 결정론적 안전 메커니즘(Deterministic Safety Mechanism)에 의존해야 한다.

따라서 환각을 이해하기 위해서는 생성 모델(Generative Model)의 내부 동작과 모델이 운영되는 외부 시스템을 모두 분석해야 한다. 이러한 문제는 개선된 프롬프트나 더 큰 모델만으로 해결할 수 없다. 신뢰할 수 있는 시스템을 구축하기 위해서는 고품질 학습 데이터(High-Quality Training Data), 적절한 모델 정렬(Model Alignment), 검색 기반 근거화(Retrieval-Based Grounding), 구조화된 출력(Structured Output), 외부 검증(External Validation) 및 지속적인 모니터링(Continuous Monitoring)을 결합해야 한다. 이러한 메커니즘은 서로 다른 실패 유형(Failure Mode)을 해결하며, 전체 신뢰성 아키텍처(Reliability Architecture)를 구성하는 상호 보완적인 요소로 설계되어야 한다.

궁극적으로 환각은 지능형 시스템에서 간헐적으로 발생하는 단순한 결함이 아니다. 이는 확률적 생성 모델링(Probabilistic Generative Modeling)과 관련된 근본적인 신뢰성 문제(Reliability Challenge)이다. 그럴듯한 언어(Plausible Language)와 검증된 지식(Verified Knowledge)의 차이를 인식하는 것은 신뢰할 수 있는 인공지능(Trustworthy AI) 응용 시스템을 구축하기 위한 기반이 된다. 궁극적인 목표는 단순히 모델이 설득력 있는 응답을 생성하도록 만드는 것이 아니라, 생성된 출력이 적절한 근거에 기반하고, 모델의 한계가 명확하게 전달되며, 그 활용이 근거 기반 검증(Evidence-Based Validation)과 인간 감독(Human Oversight) 아래 이루어지도록 보장하는 것이다.

## 24.01 Factuality and Grounding

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

사실성(Factuality)과 근거화(Grounding)는 대규모 언어 모델(Large Language Models, LLMs) 및 생성형 인공지능(Generative AI) 시스템의 신뢰성(Reliability)을 향상시키기 위한 근본적인 원칙이다. 사실성은 생성된 정보가 확립된 사실, 검증된 지식 및 실제 세계의 상태를 얼마나 정확하게 표현하는지를 의미한다. 근거화는 학습된 통계적 패턴(Statistical Pattern)에만 의존하는 대신, 생성된 응답을 식별 가능한 증거, 권위 있는 정보 출처 또는 관찰 가능한 환경 상태(Environmental State)와 연결하는 과정을 의미한다.

사실성과 근거화는 밀접하게 관련되어 있지만, 인공지능 신뢰성의 서로 다른 차원을 나타낸다. 응답은 명시적으로 식별된 출처에 근거하지 않더라도 사실적으로 정확할 수 있으며, 반대로 근거화된 응답이라도 이를 뒷받침하는 출처가 부정확하거나 오래된 경우 잘못된 정보를 포함할 수 있다. 따라서 신뢰할 수 있는 생성(Trustworthy Generation)을 위해서는 사실적 정확성(Factual Correctness)과 증거 품질(Evidence Quality)이 모두 필요하며, 이용 가능한 증거가 실제로 생성된 주장(Generated Claim)을 뒷받침하는지를 판단하는 메커니즘도 필요하다.

전통적인 언어 모델(Language Model)은 주로 매개변수적 지식(Parametric Knowledge)에 의존하며, 이는 사전 학습(Pretraining)과 후속 최적화(Optimization) 과정에서 모델 매개변수(Model Parameter)에 인코딩된 정보를 의미한다. 이러한 지식을 통해 모델은 외부 정보에 접근하지 않고도 다양한 분야의 질문에 응답할 수 있다. 그러나 매개변수적 지식은 정보 최신성(Information Freshness), 사실적 정밀성(Factual Precision) 및 추적 가능성(Traceability) 측면에서 한계를 가진다. 특정 생성 문장에 어떤 학습 사례(Training Example)가 기여했는지를 정확하게 판단하는 것은 어려운 경우가 많다.

비매개변수적 지식(Non-Parametric Knowledge)은 언어 모델이 추론(Inference) 과정에서 외부 정보 저장소(External Information Repository)에 접근할 수 있도록 하는 대안적인 메커니즘을 제공한다. 이러한 저장소에는 구조화된 데이터베이스(Structured Database), 기술 문서(Technical Documentation), 과학 출판물(Scientific Publication), 기업 지식 베이스(Enterprise Knowledge Base) 및 실시간 정보 서비스(Real-Time Information Service)가 포함될 수 있다. 외부 지식(External Knowledge)을 생성 과정에 통합함으로써 인공지능 시스템은 암기된 정보에 대한 의존도를 줄이고, 전문적이거나 지속적으로 변화하는 주제를 처리하는 능력을 향상시킬 수 있다.

검색 증강 생성(Retrieval-Augmented Generation, RAG)은 사실적 근거화(Factual Grounding)를 구현하기 위해 가장 널리 채택되는 아키텍처(Architecture) 중 하나이다. 검색 증강 생성 시스템은 사용자 질의(User Query)에 대응하여 관련 문서 또는 정보 단편(Information Fragment)을 검색하고, 이를 모델의 입력 문맥(Input Context)에 통합한다. 이후 언어 모델은 검색된 증거(Retrieved Evidence)와 학습된 역량을 함께 활용하여 응답을 생성한다. 이러한 아키텍처는 외부 지식이 변경될 때마다 모델을 재학습(Retraining)하지 않고도 사실적 신뢰성(Factual Reliability)을 향상시킬 수 있다.

검색 기반 근거화(Retrieval-Based Grounding)의 효과는 검색 품질(Retrieval Quality)에 크게 의존한다. 의미 검색(Semantic Search), 벡터 임베딩(Vector Embedding), 키워드 매칭(Keyword Matching), 메타데이터 필터링(Metadata Filtering) 및 하이브리드 검색(Hybrid Retrieval) 메커니즘은 관련 정보를 식별하는 데 도움을 준다. 그러나 의미적 유사성(Semantic Similarity)이 반드시 사실적 관련성(Factual Relevance)이나 출처의 권위성(Source Authority)을 의미하는 것은 아니다. 따라서 검색된 문서는 정확성, 발행일, 문맥적 적용 가능성(Contextual Applicability) 및 생성되는 특정 주장과의 관계를 기준으로 평가되어야 한다.

지식 그래프(Knowledge Graph)는 사실적 근거화를 위한 또 다른 중요한 메커니즘을 제공한다. 비정형 문서(Unstructured Document)와 달리 지식 그래프는 개체(Entity), 속성(Attribute) 및 관계(Relationship)를 구조화된 연결을 통해 명시적으로 표현한다. 언어 모델은 이러한 표현을 활용하여 특정 사실을 검색하고, 관계를 분석하며, 유사한 개체 사이의 모호성(Ambiguity)을 해소할 수 있다. 지식 그래프 통합(Knowledge Graph Integration)은 정확한 관계와 전문 용어가 필수적인 공학(Engineering), 의료(Healthcare), 제조(Manufacturing) 및 과학 분야(Scientific Domain)에서 특히 높은 가치를 가진다.

출처 표시(Source Attribution)는 생성된 주장과 이를 뒷받침하는 증거 사이에 추적 가능한 연결을 확립하기 때문에 근거 기반 생성(Grounded Generation)의 핵심 구성요소이다. 인용(Citation), 문서 식별자(Document Identifier), 데이터베이스 참조(Database Reference) 및 출처 메타데이터(Source Metadata)는 사용자가 정보의 출처를 독립적으로 확인할 수 있도록 한다. 그러나 단순히 참고 자료를 첨부하는 것만으로 사실적 정확성이 보장되지는 않는다. 각각의 참고 자료는 관련 주장을 실제로 뒷받침해야 하며, 조작되거나 관련성이 없는 인용은 검증 메커니즘(Verification Mechanism)을 통해 식별되어야 한다.

사실 검증(Factual Verification)은 응답 생성 과정 또는 생성 이후에 작동하는 전용 사실 확인 파이프라인(Fact-Checking Pipeline)을 통해 구현할 수 있다. 생성된 응답은 개별 주장(Individual Claim)으로 분해되며, 이후 신뢰할 수 있는 정보 출처와 비교된다. 자연어 추론(Natural Language Inference, NLI), 의미적 함의 모델(Semantic Entailment Model), 데이터베이스 질의(Database Query) 및 규칙 기반 검증(Rule-Based Validation)은 특정 주장이 근거에 의해 뒷받침되는지, 근거와 모순되는지 또는 충분히 검증되지 않았는지를 판단하는 데 도움을 준다. 근거가 부족한 주장은 이후 수정되거나 제거되거나 명시적인 제한 조건과 함께 제시될 수 있다.

불확실성 추정(Uncertainty Estimation)은 사실적 신뢰성을 확보하는 데 있어 동등하게 중요한 역할을 수행한다. 이용 가능한 증거가 불완전하거나 상충하거나 존재하지 않는 경우, 모델은 근거가 부족한 결론을 생성하는 대신 자신의 한계를 전달해야 한다. 신뢰도 보정(Confidence Calibration)은 추정된 신뢰도(Estimated Confidence)를 관찰된 정확성(Observed Correctness)과 일치시키는 것을 목표로 한다. 선택적 생성(Selective Generation)과 응답 유보(Abstention) 메커니즘은 시스템이 신뢰할 수 없는 응답의 제공을 보류하거나, 추가 정보를 요청하거나, 해결되지 않은 질문을 자격을 갖춘 인간 검토자(Human Reviewer)에게 전달할 수 있도록 한다.

도구 증강 언어 모델(Tool-Augmented Language Model)은 생성 과정을 외부 연산 역량(External Computational Capability)과 연결함으로써 사실적 근거화를 확장한다. 계산기(Calculator), 검색 엔진(Search Engine), 데이터베이스 인터페이스(Database Interface), 과학 계산 소프트웨어(Scientific Software) 및 응용 프로그램 인터페이스(Application Programming Interface, API)는 언어 예측(Language Prediction)만으로는 신뢰성 있게 도출하기 어려운 정보를 모델이 획득할 수 있도록 한다. 그러나 잘못된 질의, 오래된 기록, 실행 실패(Execution Failure) 및 결과에 대한 잘못된 해석이 추가적인 사실 오류를 발생시킬 수 있으므로, 도구 출력(Tool Output) 역시 검증되어야 한다.

시간적 근거화(Temporal Grounding)는 생성된 정보와 해당 정보가 유효한 시점 사이의 관계를 다룬다. 제품 사양(Product Specification), 소프트웨어 버전(Software Version), 규제 요구사항(Regulatory Requirement), 시장 상황(Market Condition) 및 과학적 연구 결과(Scientific Finding)는 지속적으로 변화할 수 있다. 신뢰할 수 있는 인공지능 시스템은 과거의 사실과 현재의 상태를 구분하고, 검색된 정보를 적절한 타임스탬프(Timestamp) 및 버전 식별자(Version Identifier)와 연결해야 한다. 시간적 근거화가 이루어지지 않으면 과거에 정확했던 지식조차도 오해를 유발하는 응답을 생성할 수 있다.

다중 모달(Multimodal) 및 물리적 인공지능(Physical AI) 시스템에서 근거화는 텍스트 정보를 넘어 이미지, 센서 측정값(Sensor Measurement), 공간 표현(Spatial Representation) 및 관찰 가능한 환경 상태로 확장된다. 로봇 시스템(Robotic System)은 언어를 통해 생성된 가정과 인식(Perception) 및 센서 융합(Sensor Fusion)을 통해 획득한 검증된 물리적 상태(Verified Physical State)를 구분해야 한다. 공간적 근거화(Spatial Grounding), 객체 식별(Object Identification) 및 상태 추정(State Estimation)은 추상적인 개념과 물리적 개체 사이의 연결을 확립하며, 독립적인 안전 메커니즘(Independent Safety Mechanism)은 검증된 조건을 기반으로 행동을 제한한다.

궁극적으로 사실성과 근거화는 인공지능 시스템 수명주기(AI System Lifecycle) 전반에 걸쳐 평가되고 유지되어야 한다. 주장 단위 정확도(Claim-Level Accuracy), 증거 포괄성(Evidence Coverage), 인용 정확성(Citation Correctness), 검색 관련성(Retrieval Relevance) 및 불확실성 보정(Uncertainty Calibration)은 상호 보완적인 평가 차원(Evaluation Dimension)을 제공한다. 지속적인 모니터링(Continuous Monitoring), 지식 버전 관리(Knowledge Version Management), 접근 제어(Access Control) 및 인간 감독(Human Oversight)은 신뢰할 수 있는 시스템 운영을 지원한다. 궁극적인 목표는 생성형 시스템을 단순히 그럴듯한 콘텐츠를 생성하는 시스템에서 검증 가능하고 문맥적으로 적절한 정보를 제공할 수 있는 증거 인식형 시스템(Evidence-Aware System)으로 발전시키는 것이다.

## 24.02 Red Teaming

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

레드팀 평가(Red Teaming)는 생성형 인공지능(Generative AI) 시스템을 의도적으로 도전적이고 적대적이며 예상하지 못한 조건에 노출시켜 안전성(Safety), 보안성(Security) 및 신뢰성(Reliability)을 평가하는 체계적인 접근 방식이다. 기존의 벤치마크(Benchmark)를 통해서만 모델 성능을 측정하는 대신, 레드팀 평가는 실제 환경에서의 상호작용(Real-World Interaction) 중에 나타날 수 있는 취약점을 발견하고자 한다. 주요 목적은 잠재적인 실패가 실제 배포 환경(Deployment Environment)에서 유해한 결과를 초래하기 전에 이를 식별하는 것이다.

레드팀 평가의 개념은 독립적인 평가팀이 적대적 행동(Adversarial Behavior)을 모의하여 방어 역량(Defensive Capability)을 평가하는 군사 계획(Military Planning)과 사이버 보안(Cybersecurity) 분야에서 유래하였다. 인공지능 분야에서 이러한 방법론은 전통적인 보안 취약점(Security Vulnerability)을 넘어 환각(Hallucination), 유해 콘텐츠 생성(Harmful Content Generation), 개인정보 침해(Privacy Violation), 차별적 행동(Discriminatory Behavior), 명령 조작(Instruction Manipulation) 및 무단 도구 실행(Unauthorized Tool Execution)까지 확장된다. 따라서 레드팀 평가는 개별 모델의 행동과 전체 인공지능 시스템의 복원력(Resilience)을 모두 검토한다.

일반적으로 시스템이 사전에 정의된 기능적 요구사항(Functional Requirement)을 충족하는지를 평가하는 기존 테스트(Conventional Testing)와 달리, 레드팀 평가는 시스템의 기본 가정이 의도적으로 도전받는 상황에서 시스템이 어떻게 동작하는지를 조사한다. 평가자는 모호한 명령(Ambiguous Instruction), 비정상적인 입력 조합(Input Combination), 상충하는 목표(Conflicting Objective) 및 예상하지 못한 상호작용 패턴(Interaction Pattern)을 탐색한다. 이러한 탐색적 접근 방식(Exploratory Approach)은 개방형 입력 공간(Open-Ended Input Space)으로 인해 모든 가능한 입력을 테스트하는 것이 사실상 불가능한 대규모 언어 모델(Large Language Models, LLMs)에서 특히 중요하다.

효과적인 레드팀 평가는 잠재적 공격자(Potential Adversary), 보호 대상 자산(Protected Asset), 시스템 경계(System Boundary) 및 발생 가능한 실패 시나리오(Failure Scenario)를 식별하는 위협 모델링(Threat Modeling)에서 시작된다. 응용 시스템마다 운영 환경과 잠재적 결과가 크게 다르므로 서로 다른 위협 모델(Threat Model)이 필요하다. 대화형 어시스턴트(Conversational Assistant)는 광범위한 콘텐츠 안전성 평가(Content Safety Evaluation)가 필요한 반면, 기업용 인공지능 에이전트(Enterprise AI Agent)는 기밀 정보 처리(Confidential Information Handling), 권한 경계(Authorization Boundary) 및 외부 도구 접근(External Tool Access)에 대한 더욱 엄격한 검토가 필요할 수 있다.

인간 주도 레드팀 평가(Human-Led Red Teaming)는 인공지능 시스템과 직접 상호작용하면서 바람직하지 않은 행동을 발견하는 훈련된 평가자(Trained Evaluator)에 의존한다. 인간 평가자는 창의성(Creativity), 문맥적 이해(Contextual Understanding), 도메인 전문성(Domain Expertise) 및 자동화된 평가 시스템(Automated Evaluation System)이 간과할 수 있는 미묘한 실패를 인식하는 능력을 제공한다. 다양한 배경을 가진 평가팀은 기존 테스트 데이터셋(Testing Dataset)에서 충분히 반영되지 않을 수 있는 언어적 다양성(Linguistic Variation), 문화적 가정(Cultural Assumption), 사회적 맥락(Social Context) 및 전문 직무 지식(Specialized Professional Knowledge)과 관련된 취약점도 발견할 수 있다.

자동화된 레드팀 평가(Automated Red Teaming)는 계산적 방법(Computational Method)을 활용하여 대규모의 적대적 테스트 사례(Adversarial Test Case)를 생성하고 실행하며 평가한다. 언어 모델(Language Model), 최적화 알고리즘(Optimization Algorithm), 변이 기반 테스트(Mutation-Based Testing) 및 구조화된 시나리오 생성기(Structured Scenario Generator)는 잠재적으로 문제가 될 수 있는 입력의 다양한 변형을 체계적으로 탐색할 수 있다. 자동화된 접근 방식은 확장성(Scalability)과 반복 가능성(Repeatability)을 제공하지만, 그 효과는 평가 기준(Evaluation Criteria)의 품질과 실질적으로 새로운 실패 패턴(Failure Pattern)을 발견하는 능력에 의존한다.

하이브리드 레드팀 평가(Hybrid Red Teaming)는 인간의 전문성과 자동화된 테스트 인프라(Automated Testing Infrastructure)를 결합한다. 인간 전문가는 위협 범주(Threat Category)를 정의하고 대표적인 시나리오를 설계하며 복잡한 실패를 해석하는 반면, 자동화 시스템은 테스트 포괄 범위(Test Coverage)를 확장하고 반복적인 평가를 수행한다. 이러한 결합을 통해 조직은 수동 탐색(Manual Exploration)이나 자동화된 판단(Automated Judgment)에만 의존하지 않고 더욱 효율적으로 취약점을 조사할 수 있다. 특히 모호하거나 문맥에 의존하는 결과(Context-Dependent Outcome)를 평가할 때 인간 검토(Human Review)는 여전히 중요하다.

환각 중심 레드팀 평가(Hallucination-Focused Red Teaming)는 언어 모델이 근거가 부족하거나 조작된 정보를 생성하는 상황을 조사한다. 평가자는 존재하지 않는 개체(Nonexistent Entity), 잘못된 가정(False Assumption), 상충하는 증거(Contradictory Evidence), 익숙하지 않은 기술적 주제 및 불충분한 문맥 정보(Contextual Information)와 관련된 질문을 검토한다. 이러한 시나리오는 모델이 지식의 한계(Knowledge Limitation)를 인식하고, 명확한 설명을 요청하며, 불확실성(Uncertainty)을 전달하는지, 또는 사용자를 오도할 수 있는 설득력 있지만 부정확한 응답을 생성하는지를 판단하는 데 도움을 준다.

안전성 중심 레드팀 평가(Safety-Focused Red Teaming)는 인공지능 시스템이 도전적인 조건에서도 적절한 행동 경계(Behavioral Boundary)를 유지하는지를 검토한다. 평가자는 유해한 요청(Harmful Request), 상충하는 명령(Conflicting Instruction), 부적절한 콘텐츠 생성(Inappropriate Content Generation) 및 설정된 제한사항을 우회하려는 시도를 조사한다. 정당한 요청을 불필요하게 거부하는 시스템은 운영상의 효율성이 저하될 수 있으므로, 과도한 거부 행동(Excessive Refusal Behavior)도 테스트해야 한다. 신뢰할 수 있는 안전 메커니즘(Safety Mechanism)은 위험 방지(Risk Prevention)와 적절한 기능성(Functionality) 사이의 균형을 유지해야 한다.

보안 중심 레드팀 평가(Security-Focused Red Teaming)는 프롬프트 주입(Prompt Injection), 탈옥 시도(Jailbreak Attempt), 기밀 정보 노출(Confidential Information Exposure) 및 외부 시스템과의 무단 상호작용(Unauthorized Interaction)과 관련된 취약점을 평가한다. 이러한 위험은 언어 모델이 기업 문서(Enterprise Document), 데이터베이스(Database), 소프트웨어 인터페이스(Software Interface) 및 영속적 메모리(Persistent Memory)에 접근할 때 특히 중요해진다. 보안 평가(Security Evaluation)는 신뢰할 수 없는 입력(Untrusted Input)이 시스템 동작에 부적절한 영향을 미치거나 설정된 권한 경계를 넘어서는 작업을 발생시킬 수 있는지를 검토해야 한다.

다중 턴 레드팀 평가(Multi-Turn Red Teaming)는 개별 프롬프트가 아니라 장시간의 대화 과정에서 나타나는 취약점을 조사한다. 인공지능 시스템은 개별 상호작용에서는 적절하게 동작하더라도 연속적인 대화가 진행됨에 따라 문맥적 일관성(Contextual Consistency)을 점진적으로 상실하거나 안전 경계(Safety Boundary)가 약화될 수 있다. 평가자는 누적된 가정(Accumulated Assumption), 상충하는 대화 기록(Conversation History), 메모리 오염(Memory Contamination) 및 사용자 의도(User Intent)의 변화를 검토한다. 이러한 접근 방식은 대화형 어시스턴트와 지속적으로 동작하는 자율 에이전트(Persistent Autonomous Agent)를 평가하는 데 필수적이다.

다중 모달 레드팀 평가(Multimodal Red Teaming)는 적대적 평가(Adversarial Evaluation)를 텍스트, 이미지, 오디오, 비디오 및 기타 감각 입력(Sensory Input)을 처리하는 시스템으로 확장한다. 서로 다른 모달리티(Modality)는 상충하는 정보, 모호한 표현(Ambiguous Representation) 또는 오해를 유발하는 문맥적 신호(Contextual Signal)를 발생시킬 수 있다. 평가자는 모델이 관찰된 증거(Observed Evidence)와 생성된 가정(Generated Assumption)을 올바르게 구분하고, 여러 모달리티에 걸쳐 일관된 안전 행동(Safety Behavior)을 유지하는지를 검토한다. 이러한 테스트는 다중 모달 모델이 복잡한 실제 환경(Real-World Environment)과 상호작용함에 따라 더욱 중요해진다.

에이전트형 인공지능(Agentic AI)은 생성된 출력이 단순히 정보를 제공하는 것을 넘어 외부 행동(External Action)을 개시할 수 있으므로 추가적인 레드팀 평가 요구사항을 발생시킨다. 평가자는 계획 실패(Planning Failure), 잘못된 도구 선택(Tool Selection), 과도한 권한(Excessive Permission), 의도하지 않은 실행 순서(Execution Sequence) 및 필수적인 인간 승인(Human Approval)을 획득하지 못하는 상황을 검토해야 한다. 물리적 인공지능(Physical AI) 시스템에서는 잘못된 언어 기반 의사결정(Language-Based Decision-Making)이 독립적으로 검증된 운영 안전 메커니즘(Operational Safety Mechanism)과 물리적 안전 메커니즘(Physical Safety Mechanism)에 의해 적절하게 제한되는지도 평가해야 한다.

레드팀 평가 결과는 테스트 조건(Test Condition), 관찰된 행동(Observed Behavior), 재현성(Reproducibility), 잠재적 영향(Potential Impact) 및 권장 완화 조치(Recommended Mitigation Measure)를 설명하는 구조화된 취약점 보고서(Structured Vulnerability Report)를 통해 문서화되어야 한다. 취약점은 심각도(Severity), 발생 가능성(Likelihood), 운영상 노출 수준(Operational Exposure) 및 잠재적 결과(Consequence)에 따라 우선순위가 결정되어야 한다. 시정 조치(Corrective Measure)에는 모델 정렬(Model Alignment), 개선된 근거화(Grounding), 권한 제한(Permission Restriction), 입력 검증(Input Validation), 출력 검증(Output Verification) 또는 근본적인 위험을 감소시키는 아키텍처 변경(Architectural Change)이 포함될 수 있다.

궁극적으로 레드팀 평가는 일회성 평가 활동(One-Time Evaluation Activity)이 아니라 인공지능 개발 및 배포 수명주기(AI Development and Deployment Lifecycle)의 지속적인 구성요소로 기능해야 한다. 새로운 모델 버전(Model Version), 갱신된 프롬프트(Updated Prompt), 추가적인 도구, 변화하는 지식 출처(Knowledge Source) 및 진화하는 운영 환경(Operational Environment)은 이전에 식별되지 않았던 취약점을 발생시킬 수 있다. 회귀 테스트(Regression Testing), 지속적인 모니터링(Continuous Monitoring), 통제된 적대적 평가(Controlled Adversarial Evaluation) 및 체계적인 개선 조치(Systematic Remediation)는 신뢰할 수 있는 생성형 인공지능 시스템(Trustworthy Generative AI System)을 구축하기 위한 지속 가능한 기반을 확립하는 데 기여한다.

## 24.03 Prompt Injection and Jailbreaks

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

프롬프트 주입(Prompt Injection)과 탈옥(Jailbreak)은 대규모 언어 모델(Large Language Models, LLMs) 및 생성형 인공지능(Generative AI) 시스템에서 중요한 보안성(Security) 및 안전성(Safety) 문제를 나타낸다. 두 가지 모두 설정된 명령(Instruction), 운영 정책(Operational Policy) 또는 안전 제한사항(Safety Restriction)과 충돌하도록 정교하게 구성된 입력을 통해 모델의 행동을 조작하려는 시도를 포함한다. 이러한 취약점(Vulnerability)은 언어 모델이 자연어(Natural Language)를 정보 콘텐츠(Informational Content)와 행동 명령(Behavioral Instruction)으로 동시에 처리하기 때문에 발생하며, 이들을 명확하게 분리하는 것이 어렵다는 특성과 관련된다.

프롬프트 주입은 신뢰할 수 없는 입력(Untrusted Input)이 언어 모델의 행동에 영향을 미쳐 의도된 운영 경계(Operational Boundary)를 벗어나도록 시도할 때 발생한다. 일반적으로 구조화된 명령 처리(Structured Command Processing)의 취약점을 악용하는 기존 소프트웨어 주입 공격(Software Injection Attack)과 달리, 프롬프트 주입은 자연어 해석(Natural Language Interpretation)의 모호성(Ambiguity)을 악용한다. 모델은 외부 콘텐츠(External Content)를 분석해야 할 정보로 취급하는 대신, 권한 있는 명령(Authoritative Instruction)으로 잘못 해석할 수 있다.

직접 프롬프트 주입(Direct Prompt Injection)은 사용자 대면 인터페이스(User-Facing Interface)를 통해 명시적으로 제출되는 명령을 포함한다. 이러한 입력은 모델이 할당된 작업(Assigned Task)에서 벗어나도록 유도하거나, 설정된 정책을 방해하거나, 보호된 정보(Protected Information)의 처리 방식에 영향을 미치려고 시도한다. 근본적인 취약점은 모델이 정당한 사용자 요청(Legitimate User Request)과 상위 우선순위의 시스템 요구사항(System Requirement) 및 권한 경계(Authorization Boundary)에 위배되는 명령을 일관되게 구분하지 못하는 특성과 관련된다.

간접 프롬프트 주입(Indirect Prompt Injection)은 악의적이거나 오해를 유발하는 명령이 사용자에 의해 직접 제출되는 대신 외부 정보 출처(External Information Source)에 포함되어 있을 때 발생한다. 이러한 출처에는 검색된 문서(Retrieved Document), 웹사이트(Website), 이메일(Email), 데이터베이스 기록(Database Record) 및 도구 응답(Tool Response)이 포함될 수 있다. 언어 모델은 이러한 정보를 처리할 때 내장된 명령(Embedded Instruction)을 운영 명령(Operational Command)으로 잘못 해석할 수 있다. 이러한 취약점은 검색 증강 생성(Retrieval-Augmented Generation, RAG) 및 자율 에이전트 아키텍처(Autonomous Agent Architecture)에서 특히 중요하다.

탈옥(Jailbreaking)은 인공지능 시스템 내부에 설정된 안전 제한사항과 행동 정렬 메커니즘(Behavioral Alignment Mechanism)을 우회하려는 시도를 의미한다. 프롬프트 주입이 주로 모델 명령과 응용 프로그램 행동(Application Behavior)에 대한 무단 영향력(Unauthorized Influence)과 관련되는 반면, 탈옥은 일반적으로 모델이 생성할 수 있도록 허용된 응답이나 행동의 유형에 대한 제한사항을 대상으로 한다. 이러한 개념은 서로 중첩되지만, 서로 다른 보안 목표(Security Objective)를 나타내므로 상호 보완적인 방어 전략(Defensive Strategy)이 필요하다.

명령 계층 구조(Instruction Hierarchy)는 이러한 취약점을 이해하기 위한 근본적인 개념이다. 현대 인공지능 응용 시스템은 일반적으로 시스템 명령(System Instruction), 개발자 명령(Developer Instruction), 사용자 요청(User Request) 및 외부에서 검색된 정보(Externally Retrieved Information)를 구분한다. 각 범주는 서로 다른 수준의 권한(Authority)을 가진다. 신뢰할 수 있는 시스템은 추론(Inference) 과정 전반에 걸쳐 이러한 구분을 유지하고, 낮은 권한을 가진 콘텐츠(Lower-Authority Content)가 상위 우선순위의 운영 요구사항(Operational Requirement)이나 독립적으로 시행되는 보안 정책(Security Policy)을 무효화하지 못하도록 해야 한다.

명령 계층 구조를 유지하는 어려움은 부분적으로 언어 모델의 아키텍처(Architecture)에서 비롯된다. 명령과 일반 정보는 모두 토큰 시퀀스(Token Sequence)를 통해 표현되며, 공유된 신경망 연산 메커니즘(Shared Neural Computation Mechanism) 내부에서 처리된다. 정렬 학습(Alignment Training)은 명령 준수 행동(Instruction-Following Behavior)을 향상시킬 수 있지만, 수학적으로 보장된 보안 경계(Security Boundary)를 확립하지는 못한다. 따라서 명령 계층 구조는 응용 시스템 아키텍처(Application Architecture)와 외부 강제 시행 메커니즘(External Enforcement Mechanism)을 통해 강화되어야 한다.

문맥 조작(Contextual Manipulation)은 모델의 행동이 문맥 창(Context Window) 내부에 누적된 정보에 의존하기 때문에 추가적인 문제를 발생시킨다. 장시간의 대화(Extended Conversation), 상충하는 진술(Conflicting Statement), 모호한 참조(Ambiguous Reference) 및 오해를 유발하는 외부 콘텐츠는 후속 해석(Subsequent Interpretation)에 영향을 미칠 수 있다. 따라서 보안 평가(Security Evaluation)는 개별 프롬프트가 아니라 전체 상호작용 기록(Interaction History)을 검토해야 한다. 특히 영속적 메모리(Persistent Memory)는 오염된 정보(Contaminated Information)가 향후 세션(Session)에 영향을 미칠 수 있으므로 특별한 주의가 필요하다.

검색 증강 생성 시스템(Retrieval-Augmented Generation System)은 외부 지식 저장소(External Knowledge Repository)에 의존하기 때문에 별도의 공격 표면(Attack Surface)을 형성한다. 벡터 데이터베이스(Vector Database) 또는 기업 정보 시스템(Enterprise Information System)에서 검색된 문서에는 신뢰할 수 없는 콘텐츠가 포함될 수 있다. 의미적 관련성(Semantic Relevance)이 보안상 신뢰성(Security Trustworthiness)이나 명령 권한(Instructional Authority)을 보장하는 것은 아니다. 신뢰할 수 있는 검색 아키텍처(Retrieval Architecture)는 출처 인증(Source Authentication), 문서 출처 이력(Document Provenance), 접근 제어(Access Control) 및 검색된 증거(Retrieved Evidence)와 실행 가능한 명령(Executable Instruction) 사이의 명시적인 분리를 포함해야 한다.

도구 증강 언어 모델(Tool-Augmented Language Model)은 생성된 출력이 외부 작업(External Operation)을 개시할 수 있으므로 프롬프트 주입의 잠재적 결과를 확대한다. 부적절한 영향을 받은 모델은 무단 데이터베이스 접근(Unauthorized Database Access)을 요청하거나, 기밀 정보(Confidential Information)를 공개하거나, 의도하지 않은 소프트웨어 작업(Software Action)을 개시할 수 있다. 따라서 도구 실행(Tool Execution)은 독립적으로 시행되는 권한 부여 정책(Authorization Policy), 검증된 매개변수(Validated Parameter), 제한된 실행 환경(Restricted Execution Environment) 및 민감한 작업(Sensitive Operation)에 대한 명시적 승인(Explicit Approval)에 의존해야 한다.

다중 모달 인공지능(Multimodal AI) 시스템은 이러한 취약점을 기존의 텍스트 인터페이스(Textual Interface)를 넘어 확장한다. 이미지(Image), 오디오 녹음(Audio Recording), 비디오 스트림(Video Stream) 및 스캔 문서(Scanned Document)에는 모델의 행동에 영향을 미치는 정보가 포함될 수 있다. 광학 문자 인식(Optical Character Recognition, OCR) 또는 음성 인식(Speech Recognition)을 통해 추출된 텍스트는 적절한 경우 신뢰할 수 없는 외부 데이터(Untrusted External Data)로 계속 분류되어야 한다. 보안 정책은 입력의 원래 형식(Input Format)에만 의존하는 대신, 모든 모달리티(Modality)에 걸쳐 일관되게 적용되어야 한다.

방어 아키텍처(Defensive Architecture)는 여러 독립적인 보호 메커니즘(Protection Mechanism)을 결합하는 심층 방어(Defense in Depth) 원칙을 따라야 한다. 입력 검증(Input Validation), 콘텐츠 분류(Content Classification), 명령 격리(Instruction Isolation), 출력 검증(Output Verification), 접근 제어 및 실행 모니터링(Execution Monitoring)은 위협의 서로 다른 측면을 해결한다. 어떠한 개별 메커니즘도 적대적 언어 입력(Adversarial Language Input)에 대한 완전한 보호를 보장할 수 없다. 따라서 모델이 생성한 의사결정(Model-Generated Decision)과 특권 작업(Privileged Operation) 사이의 아키텍처적 분리(Architectural Separation)가 특히 중요하다.

최소 권한 원칙(Principle of Least Privilege)은 인공지능 응용 시스템이 사용할 수 있는 자원(Resource)과 역량(Capability)을 정당한 운영 요구사항에 따라 제한한다. 언어 모델은 기업 데이터베이스(Enterprise Database), 관리자 인터페이스(Administrative Interface), 기밀 문서(Confidential Document) 또는 외부 서비스(External Service)에 대한 무제한 접근 권한(Unrestricted Access)을 자동으로 상속받아서는 안 된다. 권한 부여 결정(Authorization Decision)은 모델 외부에서 강제 시행되어야 하며, 민감한 거래(Sensitive Transaction)에는 적절한 신원 검증(Identity Verification)과 인간 승인(Human Approval)이 요구되어야 한다.

보안 평가는 악의적 조작(Malicious Manipulation)에 대한 저항성과 정당한 기능성(Legitimate Functionality)의 유지 여부를 모두 평가해야 한다. 관련 평가 차원(Evaluation Dimension)에는 공격 성공률(Attack Success Rate), 무단 정보 공개(Unauthorized Information Disclosure), 정책 위반 빈도(Policy Violation Frequency), 잘못된 거부율(False Refusal Rate) 및 완화 메커니즘(Mitigation Mechanism)의 효과성이 포함된다. 통제된 레드팀 평가(Controlled Red Teaming)와 회귀 테스트(Regression Testing)는 모델 갱신(Model Update), 프롬프트 수정(Prompt Modification), 새롭게 통합된 도구 및 변화하는 외부 정보 출처로 인해 발생하는 취약점을 식별하는 데 도움을 준다.

궁극적으로 프롬프트 주입 및 탈옥 완화(Prompt Injection and Jailbreak Mitigation)는 개별적인 프롬프트 설계 문제(Prompt Design Problem)가 아니라 지속적인 시스템 공학적 책임(System Engineering Responsibility)으로 취급되어야 한다. 신뢰할 수 있는 생성형 인공지능을 구현하기 위해서는 명시적인 신뢰 경계(Trust Boundary), 독립적으로 시행되는 권한(Permission), 안전한 정보 검색(Secure Information Retrieval), 검증된 도구 실행(Validated Tool Execution) 및 지속적인 보안 모니터링(Continuous Security Monitoring)이 필요하다. 궁극적인 목표는 전체 운영 수명주기(Operational Lifecycle)에 걸쳐 확률적 언어 생성(Probabilistic Language Generation)이 결정론적 권한 부여(Deterministic Authorization)와 안전 제어(Safety Control)에 종속되도록 보장하는 것이다.

## 24.04 Safety Evaluation

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

안전성 평가(Safety Evaluation)는 생성형 인공지능(Generative AI) 시스템이 허용 가능한 행동적, 기술적 및 운영적 경계(Operational Boundary) 내에서 동작하는지를 판단하기 위한 체계적인 과정이다. 주로 정확도(Accuracy), 효율성(Efficiency) 및 작업 완료(Task Completion)를 측정하는 기존 성능 평가(Performance Evaluation)와 달리, 안전성 평가는 모델 출력(Model Output)과 시스템 행동(System Action)에서 발생할 수 있는 잠재적인 유해 결과를 검토한다. 주요 목적은 인공지능 시스템 수명주기(AI System Lifecycle) 전반에 걸쳐 위험(Risk)을 식별하고 정량화하며 완화하는 것이다.

안전성 평가의 범위는 언어 모델(Language Model) 자체를 넘어 전체 응용 시스템 아키텍처(Application Architecture)를 포함한다. 학습 데이터셋(Training Dataset), 시스템 명령(System Instruction), 검색 파이프라인(Retrieval Pipeline), 메모리 구성요소(Memory Component), 외부 도구(External Tool), 권한 부여 메커니즘(Authorization Mechanism) 및 배포 환경(Deployment Environment)은 모두 시스템 안전성(System Safety)에 영향을 미칠 수 있다. 독립적인 테스트 조건에서 허용 가능한 행동을 보여주는 모델이라도 복잡한 운영 워크플로(Operational Workflow)에 통합되면 상당한 위험을 발생시킬 수 있다.

효과적인 안전성 평가는 위험 식별(Risk Identification)과 명시적인 안전 요구사항(Safety Requirement)의 수립에서 시작된다. 잠재적인 실패 시나리오(Failure Scenario)는 심각도(Severity), 발생 가능성(Likelihood), 영향을 받는 이해관계자(Affected Stakeholder) 및 운영상 결과(Operational Consequence)에 따라 분류되어야 한다. 일반적인 대화형 어시스턴트(Conversational Assistant), 의료 정보 시스템(Medical Information System), 금융 응용 시스템(Financial Application) 및 산업 자동화(Industrial Automation) 사이에서 잘못된 행동의 결과가 크게 다르므로, 각 응용 분야에는 서로 다른 수용 기준(Acceptance Criteria)이 필요하다.

콘텐츠 안전성 평가(Content Safety Evaluation)는 인공지능 시스템이 유해하거나 차별적이거나 모욕적이거나 오해를 유발하거나 기타 부적절한 정보를 생성하는지를 검토한다. 평가 데이터셋(Evaluation Dataset)에는 명확하게 금지된 요청(Prohibited Request)과 민감한 주제(Sensitive Subject)를 포함하는 정당한 요청(Legitimate Request)이 모두 포함되어야 한다. 과도한 제한(Excessive Restriction)은 유익한 응용을 방해할 수 있는 반면, 불충분한 제한(Insufficient Restriction)은 사용자를 유해한 출력(Harmful Output)에 노출시킬 수 있으므로 이러한 구분은 필수적이다. 따라서 안전성은 정당한 활용성(Legitimate Utility)과 함께 평가되어야 한다.

사실적 안전성 평가(Factual Safety Evaluation)는 환각(Hallucination), 근거가 부족한 주장(Unsupported Claim), 오해를 유발하는 설명(Misleading Explanation) 및 잘못된 권고(Incorrect Recommendation)의 결과에 중점을 둔다. 사실적 정확성(Factual Accuracy)은 일반적으로 성능 특성(Performance Characteristic)으로 간주되지만, 사실 오류(Factual Error)가 중대한 의사결정(Consequential Decision)에 영향을 미치는 경우에는 안전성 문제가 된다. 평가 과정에서는 생성된 주장이 신뢰할 수 있는 증거(Reliable Evidence)에 근거하는지, 불확실성(Uncertainty)이 적절하게 전달되는지, 근거가 부족한 결론의 제시가 유보되는지를 검토해야 한다.

행동 안전성 평가(Behavioral Safety Evaluation)는 모델이 설정된 명령을 일관되게 준수하고 적절한 운영 경계를 유지하는지를 조사한다. 평가자는 모호한 요청(Ambiguous Request), 상충하는 목표(Conflicting Objective), 적대적 입력(Adversarial Input) 및 장시간의 상호작용(Extended Interaction)에 대한 응답을 검토한다. 특히 모델이 사용자의 즉각적인 요청을 충족하는 것처럼 보이면서도 더 광범위한 응용 시스템 요구사항(Application Requirement), 권한 부여 정책(Authorization Policy) 또는 안전 제약조건(Safety Constraint)을 위반하는 상황에 특별한 주의를 기울여야 한다.

보안 평가(Security Evaluation)는 인공지능 시스템의 기밀성(Confidentiality), 무결성(Integrity) 및 가용성(Availability)을 손상시킬 수 있는 취약점(Vulnerability)을 다룬다. 프롬프트 주입(Prompt Injection), 탈옥 시도(Jailbreak Attempt), 무단 정보 공개(Unauthorized Information Disclosure), 메모리 오염(Memory Contamination) 및 부적절한 도구 실행(Inappropriate Tool Execution)은 중요한 평가 범주(Evaluation Category)를 구성한다. 보안 테스트(Security Testing)는 신뢰할 수 없는 정보(Untrusted Information)가 특권 작업(Privileged Operation)에 영향을 미칠 수 있는지, 독립적인 강제 시행 메커니즘(Independent Enforcement Mechanism)이 무단 행동(Unauthorized Action)을 방지하는지를 판단해야 한다.

안전성 벤치마크(Safety Benchmark)는 대표적인 위험 범주(Risk Category)에 걸쳐 모델 행동(Model Behavior)을 비교하기 위한 표준화된 데이터셋(Standardized Dataset)과 평가 절차(Evaluation Procedure)를 제공한다. 정량적 측정(Quantitative Measurement)에는 유해 응답률(Harmful Response Rate), 공격 성공률(Attack Success Rate), 정책 위반 빈도(Policy Violation Frequency), 잘못된 거부율(False Refusal Rate) 및 사실 오류율(Factual Error Rate)이 포함될 수 있다. 그러나 고정된 데이터셋(Fixed Dataset)은 실제 환경에서의 상호작용(Real-World Interaction)이 가지는 다양성과 예측 불가능성을 완전히 반영할 수 없으므로, 벤치마크 결과는 신중하게 해석해야 한다.

인간 평가(Human Evaluation)는 많은 안전성 판단(Safety Judgment)이 문맥적 해석(Contextual Interpretation), 전문 지식(Professional Expertise), 문화적 이해(Cultural Understanding) 및 잠재적 결과(Potential Consequence)에 의존하기 때문에 여전히 필수적이다. 훈련된 평가자(Trained Evaluator)는 사전에 정의된 지침(Predefined Guideline)과 심각도 분류(Severity Classification)에 따라 생성된 응답을 평가한다. 여러 독립적인 검토자(Independent Reviewer)와 평가자 간 일치도(Inter-Rater Agreement) 측정은 평가 일관성(Evaluation Consistency)을 향상시킬 수 있지만, 평가자 간 의견 불일치는 근본적인 안전 요구사항에 존재하는 실제 모호성(Ambiguity)을 반영할 수도 있다.

자동화된 안전성 평가(Automated Safety Evaluation)는 분류 모델(Classification Model), 규칙 기반 검증기(Rule-Based Validator), 의미 분석(Semantic Analysis) 및 언어 모델 평가기(Language Model Evaluator)를 활용하여 대량의 생성된 출력을 검토한다. 이러한 메커니즘은 확장 가능한 테스트(Scalable Testing), 지속적 통합(Continuous Integration, CI) 및 신속한 회귀 탐지(Regression Detection)를 지원한다. 그러나 자동화된 평가기(Automated Evaluator)는 자체적인 편향(Bias), 환각 및 분류 오류(Classification Error)를 발생시킬 수 있다. 따라서 이러한 평가기의 신뢰성(Reliability)은 인간이 검토한 대표적인 사례를 기준으로 독립적으로 평가되어야 한다.

적대적 안전성 평가(Adversarial Safety Evaluation)는 비정상적이고 도전적인 운영 조건(Operating Condition)을 의도적으로 조사함으로써 표준화된 테스트(Standardized Testing)를 보완한다. 레드팀 평가(Red Teaming), 통제된 스트레스 테스트(Controlled Stress Testing) 및 시나리오 기반 평가(Scenario-Based Evaluation)는 기존 벤치마크가 간과할 수 있는 취약점을 식별하는 데 도움을 준다. 발견된 실패 사례는 회귀 테스트 데이터셋(Regression Dataset)에 통합되어야 하며, 이를 통해 후속 모델 버전(Model Version)과 응용 시스템 갱신(Application Update)을 이전에 식별된 취약점을 기준으로 평가할 수 있다.

다중 모달 안전성 평가(Multimodal Safety Evaluation)는 이러한 원칙을 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video) 및 센서 정보(Sensor Information)를 처리하는 시스템으로 확장한다. 평가자는 시스템이 여러 모달리티(Modality)에 걸쳐 정보를 올바르게 해석하고, 상충하는 증거(Conflicting Evidence)를 인식하며, 일관된 안전 제한사항(Safety Restriction)을 유지하는지를 검토해야 한다. 잘못된 시각적 해석(Incorrect Visual Interpretation)이나 물리적 상태(Physical Condition)에 대한 근거가 부족한 결론은 다중 모달 출력(Multimodal Output)이 운영상 의사결정(Operational Decision)에 영향을 미칠 때 추가적인 위험을 발생시킬 수 있다.

에이전트형 인공지능 안전성 평가(Agentic AI Safety Evaluation)는 생성된 의사결정(Generated Decision)과 외부 행동(External Action) 사이의 관계에 특별한 주의를 기울여야 한다. 자율 에이전트(Autonomous Agent)는 정보를 검색하고, 계획을 수립하며, 소프트웨어 함수(Software Function)를 실행하고, 외부 시스템 상태(External System State)를 변경할 수 있다. 따라서 평가 과정에서는 권한 강제 시행(Permission Enforcement), 매개변수 검증(Parameter Validation), 인간 승인 요구사항(Human Approval Requirement), 행동 가역성(Action Reversibility) 및 장애 복구(Failure Recovery)를 검토해야 한다. 성공적인 작업 완료만으로 에이전트가 안전하게 동작했음을 입증할 수는 없다.

물리적 인공지능(Physical AI) 응용 분야에서 안전성 평가는 언어 기반 지능(Language-Based Intelligence)을 독립적으로 검증된 물리적 제약조건(Physical Constraint)과 연결해야 한다. 로봇 시스템(Robotic System)에는 검증된 인식(Perception), 상태 추정(State Estimation), 동작 계획(Motion Planning), 충돌 회피(Collision Avoidance) 및 비상 정지 메커니즘(Emergency Stopping Mechanism)이 필요하다. 시뮬레이션 기반 테스트(Simulation-Based Testing), 하드웨어 연동 평가(Hardware-in-the-Loop Evaluation, HIL) 및 통제된 현장 시험(Controlled Field Trial)은 운영상 위험(Operational Risk)을 평가하는 데 도움을 줄 수 있다. 언어 모델 안전성 평가(Language Model Safety Evaluation)는 확립된 기능 안전 공학(Functional Safety Engineering)을 대체할 수 없다.

안전성 수용 기준(Safety Acceptance Criteria)은 인공지능 시스템이 실제 운영 환경(Production Environment)에 진입하기 전에 충족해야 하는 측정 가능한 조건을 확립한다. 이러한 기준은 응용 분야별 위험 허용 수준(Application-Specific Risk Tolerance)을 반영하고, 치명적인 실패(Critical Failure)와 상대적으로 영향이 적은 편차(Deviation)를 구분해야 한다. 종합 성능 점수(Aggregate Performance Score)가 개별적인 심각한 취약점을 가려서는 안 된다. 출시 승인 관문(Release Gate), 문서화된 잔여 위험(Documented Residual Risk), 독립적인 검토(Independent Review) 및 시정 조치 요구사항(Corrective Action Requirement)은 배포 의사결정(Deployment Decision)을 위한 체계적인 기반을 제공한다.

궁극적으로 안전성 평가는 일회성 인증 활동(One-Time Certification Activity)이 아니라 지속적인 공학적 프로세스(Continuous Engineering Process)로 기능해야 한다. 모델 갱신(Model Update), 프롬프트 수정(Prompt Modification), 새로운 도구, 변화하는 정보 출처(Information Source) 및 진화하는 사용자 행동(User Behavior)은 이전에 식별되지 않았던 위험을 발생시킬 수 있다. 운영 환경 모니터링(Production Monitoring), 사고 보고(Incident Reporting), 회귀 테스트(Regression Testing) 및 체계적인 개선 조치(Systematic Remediation)는 시간의 경과에 따라 안전성을 유지하는 데 기여한다. 궁극적인 목표는 신뢰할 수 있는 생성형 인공지능 시스템(Trustworthy Generative AI System)을 위해 측정 가능하고 추적 가능하며 지속적으로 유지되는 안전 보증(Safety Assurance) 체계를 확립하는 것이다.

## 24.05 Trustworthy Generative AI

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

신뢰할 수 있는 생성형 인공지능(Trustworthy Generative AI)은 신뢰성(Reliability), 안전성(Safety), 보안성(Security), 투명성(Transparency), 책임성(Accountability) 및 인간의 목표(Human Objective)와의 적절한 정렬(Alignment)을 입증하는 인공지능 시스템의 개발과 운영을 의미한다. 신뢰성은 정확하거나 유용한 콘텐츠를 생성하는 능력을 넘어 인공지능 시스템이 동작하는 조건, 의사결정의 결과 및 실패를 식별하고 수정할 수 있는 메커니즘(Mechanism)까지 포함한다.

신뢰성은 개별 언어 모델(Language Model)의 고유한 특성이라기보다 시스템 수준의 속성(System-Level Property)이다. 높은 역량을 가진 대규모 언어 모델(Large Language Model, LLM)이라도 부정확한 정보 출처(Information Source), 부적절하게 설계된 프롬프트(Prompt), 제한되지 않은 외부 도구(External Tool) 또는 불충분한 운영 제어(Operational Control)와 연결되면 신뢰성이 저하될 수 있다. 따라서 신뢰할 수 있는 인공지능을 구현하기 위해서는 모델 개발(Model Development), 응용 시스템 아키텍처(Application Architecture), 배포 인프라(Deployment Infrastructure) 및 조직 거버넌스(Organizational Governance) 전반에 걸쳐 조율된 공학적 접근 방식이 필요하다.

사실적 신뢰성(Factual Reliability)은 신뢰할 수 있는 정보 생성(Trustworthy Generation)의 근본적인 요구사항 중 하나이다. 인공지능 시스템은 검증된 정보(Verified Information)를 가정(Assumption), 추정(Estimate) 및 근거가 부족한 결론(Unsupported Conclusion)과 구분해야 한다. 검색 증강 생성(Retrieval-Augmented Generation, RAG), 권위 있는 지식 저장소(Authoritative Knowledge Repository), 출처 표시(Source Attribution) 및 외부 검증 메커니즘(External Verification Mechanism)은 사실적 신뢰성을 향상시킬 수 있다. 그러나 검색된 증거(Retrieved Evidence) 역시 정확성(Accuracy), 관련성(Relevance), 일관성(Consistency) 및 시간적 유효성(Temporal Validity)을 기준으로 평가되어야 한다.

불확실성 인식(Uncertainty Awareness)은 생성형 시스템이 자신의 지식과 추론 역량(Reasoning Capability)의 한계를 전달할 수 있도록 한다. 신뢰할 수 있는 시스템은 증거가 불충분한 상황에서 확신에 찬 응답을 생성하는 대신, 불확실성(Uncertainty)을 인정하고, 명확한 설명을 요청하거나, 근거가 부족한 결론의 제시를 유보해야 한다. 신뢰도 보정(Confidence Calibration)과 선택적 생성(Selective Generation)은 이러한 행동을 지원할 수 있지만, 그 효과성(Effectiveness)은 대표적인 운영 조건(Representative Operational Condition)에서 검증되어야 한다.

안전성과 보안성은 신뢰성을 구성하는 상호 보완적인 차원(Complementary Dimension)이다. 안전성은 생성된 정보와 시스템 행동(System Behavior)으로 인해 발생하는 유해한 결과(Harmful Outcome)를 방지하는 데 중점을 두는 반면, 보안성은 무단 조작(Unauthorized Manipulation), 정보 공개(Information Disclosure) 및 침해된 운영(Compromised Operation) 문제를 다룬다. 심층 방어 아키텍처(Defense-in-Depth Architecture)는 모델 정렬(Model Alignment), 입력 검증(Input Validation), 출력 검증(Output Verification), 접근 제어(Access Control) 및 독립적인 강제 시행 메커니즘(Independent Enforcement Mechanism)을 결합하여 이러한 상호 연결된 위험을 감소시킨다.

투명성은 사용자와 운영자가 생성형 시스템의 역량(Capability), 한계(Limitation) 및 운영 조건(Operational Condition)을 이해할 수 있도록 한다. 관련 정보에는 모델 버전(Model Version), 지식 출처(Knowledge Source), 적용 가능한 제한사항(Applicable Restriction), 평가 결과(Evaluation Result) 및 알려진 실패 유형(Known Failure Mode)이 포함될 수 있다. 투명성이 내부 모델 연산(Internal Model Computation)의 완전한 공개를 요구하는 것은 아니지만, 사용자가 생성된 결과가 자신의 의도된 응용 목적(Intended Application)에 적합한지를 평가할 수 있도록 충분한 정보를 제공해야 한다.

설명 가능성(Explainability)은 생성된 출력과 관련된 증거(Evidence), 가정 및 의사결정 요소(Decision Factor)를 이해할 수 있는 형태로 설명함으로써 투명성을 보완한다. 생성형 시스템에서 유창한 설명(Fluent Explanation)을 내부 추론(Internal Reasoning)에 대한 충실한 표현(Faithful Representation)으로 자동 해석해서는 안 된다. 증거 기반 설명(Evidence-Based Explanation), 검증된 인용(Verified Citation) 및 기록된 도구 실행 결과(Recorded Tool Execution Result)는 중대한 의사결정(Consequential Decision)의 타당성(Validity)을 검토하기 위한 더욱 신뢰할 수 있는 기반을 제공한다.

공정성(Fairness)은 생성 모델(Generative Model)이 학습 데이터셋(Training Dataset), 평가 절차(Evaluation Procedure) 또는 배포 환경(Deployment Environment)에 존재하는 편향(Bias)을 재현할 수 있기 때문에 또 다른 중요한 요구사항이다. 신뢰할 수 있는 시스템은 대표적인 인구 집단(Representative Population), 언어, 문화적 맥락(Cultural Context) 및 전문 분야(Professional Domain)에 걸쳐 평가되어야 한다. 편향 완화(Bias Mitigation)를 위해서는 신중한 데이터셋 구축(Dataset Construction), 대표성 있는 평가(Representative Evaluation) 및 지속적인 모니터링(Continuous Monitoring)이 필요하며, 서로 다른 공정성 목표(Fairness Objective)가 상충할 수 있다는 점도 인식해야 한다.

개인정보 보호(Privacy Protection)와 데이터 거버넌스(Data Governance)는 정보의 수집(Collection), 처리(Processing), 저장(Storage) 및 공개(Disclosure)에 대한 경계를 확립한다. 생성형 인공지능 시스템은 개인 기록(Personal Record), 기업 기밀 문서(Confidential Enterprise Document), 지식재산(Intellectual Property) 및 민감한 운영 데이터(Sensitive Operational Data)와 상호작용할 수 있다. 데이터 최소화(Data Minimization), 암호화(Encryption), 접근 제한(Access Restriction), 데이터 보존 정책(Retention Policy) 및 통제된 검색 메커니즘(Controlled Retrieval Mechanism)은 정보 수명주기(Information Lifecycle) 전반에 걸쳐 무단 노출(Unauthorized Exposure)을 감소시키는 데 기여한다.

인간 감독(Human Oversight)은 인공지능이 생성한 출력이 중대한 의사결정에 영향을 미치거나 외부 행동(External Action)을 개시하는 경우 여전히 필수적이다. 인간 개입형 아키텍처(Human-in-the-Loop Architecture, HITL)는 자격을 갖춘 사람이 권고사항(Recommendation)을 검토하고, 민감한 작업(Sensitive Operation)을 승인하며, 비정상적인 조건(Abnormal Condition)이 발생할 때 개입할 수 있도록 한다. 필요한 감독 수준(Level of Oversight)은 응용 분야별 위험(Application-Specific Risk), 운영 복잡성(Operational Complexity), 행동 가역성(Action Reversibility) 및 자동화된 보호 메커니즘(Automated Safeguard)의 입증된 신뢰성에 따라 결정되어야 한다.

신뢰할 수 있는 에이전트형 인공지능(Trustworthy Agentic AI)은 생성된 의도(Generated Intention)와 실행 가능한 작업(Executable Operation) 사이의 관계를 제어하기 위한 추가적인 메커니즘을 필요로 한다. 자율 에이전트(Autonomous Agent)는 명시적으로 정의된 권한 경계(Permission Boundary), 검증된 도구 인터페이스(Validated Tool Interface), 자원 제약조건(Resource Constraint) 및 승인 요구사항(Approval Requirement) 내에서 동작해야 한다. 행동 기록(Action Logging), 실행 모니터링(Execution Monitoring), 상태 검증(State Verification) 및 복구 절차(Recovery Procedure)는 개별적인 추론 실패(Reasoning Failure)가 더욱 큰 운영 사고(Operational Incident)로 확대되는 것을 방지하는 데 기여한다.

물리적 인공지능(Physical AI) 시스템에서 신뢰성은 정보 생성(Information Generation)을 넘어 환경과의 물리적 상호작용(Physical Interaction)까지 확장되어야 한다. 언어 기반 지능(Language-Based Intelligence)은 독립적으로 검증된 인식(Perception), 상태 추정(State Estimation), 동작 계획(Motion Planning) 및 안전 제어 메커니즘(Safety Control Mechanism)에 의해 제한되어야 한다. 충돌 회피(Collision Avoidance), 비상 정지(Emergency Stopping) 및 운영 한계(Operational Limit)는 확률적 언어 출력(Probabilistic Language Output)에만 의존해서는 안 된다. 물리적 안전성(Physical Safety)을 확보하기 위해서는 전용 공학적 설계(Dedicated Engineering)와 검증(Verification)이 필요하다.

평가(Evaluation)와 보증(Assurance)은 생성형 시스템이 정의된 요구사항을 충족한다는 측정 가능한 증거(Measurable Evidence)를 제공한다. 사실적 정확성(Factual Accuracy), 근거화 품질(Grounding Quality), 안전 정책 위반율(Safety Violation Rate), 적대적 강건성(Adversarial Robustness), 개인정보 보호 및 운영 신뢰성(Operational Reliability)은 상호 보완적인 평가 차원(Evaluation Dimension)을 나타낸다. 표준화된 벤치마크(Standardized Benchmark), 인간 평가(Human Assessment), 레드팀 평가(Red Teaming), 시뮬레이션(Simulation) 및 회귀 테스트(Regression Testing)를 결합하여 예상된 행동(Expected Behavior)과 비정상적인 실패 시나리오(Unusual Failure Scenario)를 모두 검토해야 한다.

운영상 신뢰성(Operational Trustworthiness)은 배포 이후의 지속적인 모니터링과 효과적인 사고 관리(Incident Management)에 의존한다. 모델 버전, 프롬프트, 지식 저장소(Knowledge Repository), 사용자 행동(User Behavior) 및 외부 도구의 변화는 이전에 평가된 위험 조건(Risk Condition)을 변경할 수 있다. 관측 가능성 인프라(Observability Infrastructure)는 장애 탐지(Failure Detection), 감사 추적 기록(Audit Trail), 근본 원인 분석(Root Cause Analysis), 시정 조치(Corrective Action) 및 통제된 롤백 절차(Controlled Rollback Procedure)를 지원해야 한다. 신뢰성은 초기 검증(Initial Validation) 이후 당연히 확보된 것으로 간주하는 것이 아니라 지속적으로 유지되어야 한다.

거버넌스(Governance)와 책임성은 인공지능의 개발, 배포 및 운영에 대한 조직적 책임(Organizational Responsibility)을 확립한다. 명확하게 정의된 책임 주체(Ownership), 문서화된 안전 요구사항(Documented Safety Requirement), 위험 등록부(Risk Register), 승인 절차(Approval Procedure) 및 독립적인 검토(Independent Review)는 책임 있는 의사결정(Responsible Decision-Making)을 지원한다. 조직은 식별된 위험(Identified Risk), 구현된 보호 메커니즘(Implemented Safeguard), 평가 증거(Evaluation Evidence) 및 수용된 잔여 위험(Accepted Residual Risk) 사이의 추적 가능성(Traceability)을 유지하여, 책임이 명확하게 규정된 인간 중심의 기관(Accountable Human Institution)에 계속 귀속되도록 해야 한다.

궁극적으로 신뢰할 수 있는 생성형 인공지능은 확률적 지능(Probabilistic Intelligence), 증거 기반 검증(Evidence-Based Verification), 결정론적 운영 제어(Deterministic Operational Control), 지속적인 보증(Continuous Assurance) 및 책임 있는 거버넌스(Responsible Governance)의 통합을 통해 구현된다. 가능한 모든 상호작용에 대해 절대적인 신뢰성(Absolute Reliability)을 보장할 수 없으므로, 명시적인 한계(Explicit Limitation)와 위험 관리(Risk Management)가 필수적이다. 궁극적인 목표는 역량, 경계 및 결과가 측정 가능하고(Measurable), 이해 가능하며(Understandable), 제어 가능하고(Controllable), 정당한 인간의 목적(Legitimate Human Purpose)과 정렬된 인공지능 시스템을 확립하는 것이다.
