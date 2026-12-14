# 22. LLM Inference Optimization

## 22.00 Inference Foundations

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 언어 모델(Large Language Model, LLM) 추론(Inference)은 학습된 언어 모델을 사용하여 응답 생성, 텍스트 완성, 추론 수행 및 언어 기반 작업을 실행하는 과정이다. 반복적인 최적화(Optimization)를 통해 모델 매개변수를 조정하는 학습(Training)과 달리, 추론은 고정된 모델 가중치(Model Weights)를 사용하여 입력 토큰(Input Token)을 처리하고 후속 토큰을 예측한다. 생성형 인공지능(Generative AI)이 실제 응용 분야로 확대되면서 추론 효율성(Inference Efficiency)은 응답 속도, 연산 비용, 메모리 소비량 및 시스템 확장성(Scalability)에 직접적인 영향을 미치는 핵심 엔지니어링 과제가 되었다.

LLM 추론의 기본 동작은 자기회귀 생성(Autoregressive Generation)으로, 모델이 이전에 처리된 토큰을 기반으로 다음 토큰을 예측하는 방식이다. 입력 프롬프트(Input Prompt)는 먼저 토큰으로 변환된 후 트랜스포머 아키텍처(Transformer Architecture)를 통과한다. 각 계층은 어텐션(Attention)과 순방향 신경망(Feed-Forward Network) 연산을 수행하여 다음 토큰 예측(Next-Token Prediction)에 사용되는 표현을 생성한다. 선택된 토큰은 시퀀스(Sequence)에 추가되며, 종료 조건(Stopping Condition)에 도달할 때까지 이러한 과정이 반복된다. 이러한 순차적 생성 과정은 고유한 연산 요구사항을 발생시킨다.

LLM 추론은 일반적으로 사전 채우기(Prefill)와 디코딩(Decode)이라는 두 가지 주요 연산 단계로 구성된다. 사전 채우기 단계에서는 모델이 전체 입력 프롬프트를 처리하고 모든 입력 토큰에 대한 어텐션 표현(Attention Representation)을 계산한다. 이 단계는 토큰 간 병렬 연산(Parallel Computation)의 이점을 활용할 수 있으며, 긴 프롬프트에서는 많은 연산량을 요구한다. 디코딩 단계에서는 이전에 계산된 정보를 활용하여 불필요한 반복 연산을 방지하면서 출력 토큰을 하나씩 생성한다. 이러한 두 단계의 서로 다른 특성은 추론 최적화 전략(Inference Optimization Strategy)에 큰 영향을 미친다.

추론 시스템(Inference System)의 성능은 여러 가지 중요한 지표를 통해 평가된다. 첫 번째 토큰 생성 시간(Time to First Token, TTFT)은 요청을 수신한 시점부터 첫 번째 생성 토큰을 출력하기까지의 지연 시간을 측정한다. 출력 토큰당 시간(Time Per Output Token, TPOT)은 후속 토큰을 생성하는 데 필요한 평균 시간 간격을 측정한다. 처리량(Throughput)은 일정 시간 동안 처리하거나 생성한 토큰의 수를 나타내며, 지연 시간(Latency)은 하나의 요청을 완료하는 데 필요한 전체 시간을 의미한다. 이러한 지표는 응답성(Responsiveness)과 연산 효율성(Computational Efficiency)을 서로 다른 관점에서 평가할 수 있도록 한다.

메모리 용량(Memory Capacity)은 LLM 추론의 또 다른 근본적인 제약 조건이다. 모델 가중치는 메모리에 적재되어야 하며, 중간 활성화 값(Intermediate Activation), 어텐션 상태(Attention State), 임시 연산 버퍼(Temporary Computation Buffer)에도 추가적인 저장 공간이 필요하다. 자기회귀 생성 과정에서 시스템은 후속 어텐션 연산을 지원하기 위해 이전 토큰의 정보도 유지해야 한다. 대규모 모델과 긴 문맥 창(Context Window)을 사용하는 경우 충분한 연산 능력을 확보하더라도 메모리 소비량이 성능을 제한하는 요인이 될 수 있다. 따라서 효율적인 메모리 관리(Memory Management)는 실제 배포(Deployment)에 필수적이다.

키-값 캐시(Key-Value Cache, KV Cache)는 자기회귀 생성 과정에서 반복적인 어텐션 연산을 줄이기 위한 중요한 메커니즘이다. 추론 엔진(Inference Engine)은 이전에 처리된 모든 토큰의 키(Key)와 값(Value) 표현을 반복적으로 계산하는 대신 해당 표현을 저장하고 후속 토큰을 생성할 때 재사용한다. 이를 통해 중복 연산(Redundant Computation)을 감소시키고 디코딩 효율성(Decoding Efficiency)을 향상시킬 수 있다. 그러나 KV 캐시의 메모리 소비량은 시퀀스 길이(Sequence Length), 배치 크기(Batch Size), 모델 깊이(Model Depth), 어텐션 차원(Attention Dimension)에 따라 증가하므로 캐시 관리(Cache Management)는 중요한 최적화 문제가 된다.

연산과 메모리 대역폭(Memory Bandwidth) 사이의 관계는 LLM 추론의 성능 특성을 결정하는 주요 요소이다. 사전 채우기 단계에서는 대규모 행렬 연산(Matrix Operation)을 통해 GPU 연산 자원을 효율적으로 활용할 수 있는 경우가 많다. 디코딩 단계에서는 상대적으로 적은 양의 새로운 데이터를 생성하면서 모델 가중치와 캐시된 어텐션 정보에 반복적으로 접근한다. 따라서 디코딩은 순수한 연산 성능 제한(Compute-Bound)보다 메모리 대역폭 제한(Memory-Bandwidth-Bound)의 영향을 받을 수 있다. 이러한 차이를 이해하면 적절한 하드웨어를 선택하고 실행 전략을 최적화하며 성능 병목 현상(Performance Bottleneck)을 식별할 수 있다.

모델 양자화(Model Quantization)는 추론 효율성을 향상시키기 위한 또 다른 접근 방식이다. 양자화는 모델 가중치를 표현하는 수치 정밀도(Numerical Precision)를 낮추며, 일부 구현에서는 활성화 값과 중간 연산 값의 정밀도도 감소시킨다. 모든 매개변수를 고정밀 부동소수점 형식(Floating-Point Format)으로 저장하는 대신 추론 시스템은 FP8, INT8 또는 INT4와 같은 저정밀도 표현(Low-Precision Representation)을 사용할 수 있다. 이를 통해 메모리 요구량을 줄이고 호환되는 하드웨어에서 연산 효율성을 향상시킬 수 있다. 그러나 양자화 기법은 허용 가능한 모델 정확도(Model Accuracy)와 생성 품질(Generation Quality)을 유지해야 한다.

추론 최적화는 요청이 어떻게 스케줄링(Scheduling)되고 실행되는지에 따라서도 달라진다. 여러 사용자가 동시에 프롬프트를 제출할 때 각 요청을 독립적으로 처리하면 사용 가능한 GPU 자원이 낭비될 수 있다. 배치 처리(Batching)는 여러 요청을 하나의 공유 실행 작업 부하(Workload)로 결합하여 하드웨어 활용률(Hardware Utilization)과 전체 처리량을 향상시킨다. 그러나 각 요청은 서로 다른 프롬프트 길이와 생성 요구사항을 가질 수 있다. 따라서 효율적인 배치 처리 전략은 가변 시퀀스 길이(Variable Sequence Length), 메모리 할당(Memory Allocation), 스케줄링 우선순위 및 활성 요청의 변화하는 연산 요구량을 관리해야 한다.

현대적인 추론 엔진은 연속 배치 처리(Continuous Batching)와 페이징 기반 메모리 관리(Paged Memory Management) 같은 기술도 활용한다. 연속 배치 처리는 고정된 전체 배치의 실행이 완료될 때까지 기다리는 대신 새로운 요청이 활성 실행 그룹에 진입하고 완료된 요청은 해당 그룹에서 제거될 수 있도록 한다. 페이징 어텐션(Paged Attention)은 KV 캐시 저장 공간을 관리 가능한 메모리 블록(Memory Block)으로 구성하여 메모리 단편화(Memory Fragmentation)를 감소시키고 메모리 활용률(Memory Utilization)을 향상시킨다. 이러한 기술은 예측 가능한 자원 소비량과 효율적인 GPU 실행을 유지하면서 더 많은 동시 사용자(Concurrent User)를 지원할 수 있도록 한다.

추측 디코딩(Speculative Decoding)은 생성 지연 시간(Generation Latency)을 감소시키기 위한 또 다른 방법이다. 상대적으로 작은 초안 모델(Draft Model)이 여러 개의 후보 토큰(Candidate Token)을 제안하면, 이후 더 큰 대상 모델(Target Model)이 이를 평가한다. 제안된 토큰이 승인되면 대상 모델의 순차적 디코딩 단계 수를 줄이면서 여러 토큰을 생성할 수 있다. 검증 절차(Verification Procedure)가 올바르게 구현되면 대상 모델은 요구되는 출력 확률 분포(Output Distribution)를 유지한다. 추측 디코딩의 효과는 초안 모델과 대상 모델 사이의 일치도, 검증 오버헤드(Verification Overhead), 생성 작업 부하의 특성에 따라 달라진다.

하드웨어 아키텍처(Hardware Architecture)는 추론 성능을 결정하는 데 중요한 역할을 수행한다. GPU는 대규모 트랜스포머 모델에 적합한 병렬 연산 능력과 고대역폭 메모리(High-Bandwidth Memory)를 제공하며, 특수 목적 인공지능 가속기(AI Accelerator)는 특정 수치 형식과 작업 부하에 대해 추가적인 효율성을 제공할 수 있다. 메모리 용량, 메모리 대역폭, 상호 연결 성능(Interconnect Performance), 최적화된 연산 커널(Optimized Kernel)의 가용성은 모두 달성 가능한 처리량과 지연 시간에 영향을 미친다. 또한 단일 장치의 메모리에 모델을 효율적으로 적재하기 어려운 경우 분산 추론(Distributed Inference)을 통해 여러 가속기에 모델 실행을 분할할 수 있다.

추론 아키텍처(Inference Architecture)의 선택은 대상 응용 분야와 운영 요구사항(Operational Requirement)에 따라 달라진다. 대화형 인공지능 비서(Interactive AI Assistant)는 낮은 지연 시간과 빠른 첫 번째 토큰 생성을 우선시하는 반면, 대규모 콘텐츠 생성 서비스는 전체 처리량(Aggregate Throughput)과 생성 토큰당 비용(Cost per Generated Token)을 우선시할 수 있다. 기업용 응용 시스템은 동시성(Concurrency), 신뢰성(Reliability), 데이터 프라이버시(Data Privacy), 예측 가능한 서비스 가용성(Service Availability)도 고려해야 한다. 엣지 배포(Edge Deployment)는 전력 소비량, 물리적 메모리, 냉각 및 하드웨어 가용성에 관한 추가적인 제약을 발생시킨다. 따라서 추론 최적화는 전체 배포 환경(Deployment Environment) 내에서 평가되어야 한다.

궁극적으로 LLM 추론은 단일 모델 수준의 최적화 문제가 아니라 시스템 수준의 엔지니어링(System-Level Engineering) 분야이다. 모델 아키텍처, 수치 정밀도, 어텐션 구현(Attention Implementation), 메모리 관리, 요청 스케줄링(Request Scheduling), GPU 활용률(GPU Utilization), 서빙 인프라(Serving Infrastructure)는 상호작용하여 실제 시스템 성능을 결정한다. 하나의 구성요소를 개선하면 다른 영역에서 새로운 제약이 발생할 수 있으므로 대표적인 작업 부하를 대상으로 체계적인 성능 측정(Systematic Performance Measurement)이 필요하다. 이후 절에서는 KV 캐시 최적화(KV Cache Optimization), 양자화 추론(Quantized Inference), 추측 디코딩(Speculative Decoding), 배치 처리와 처리량(Batching and Throughput), 저지연 LLM 서빙(Low-Latency LLM Serving)을 통해 이러한 기술적 과제를 살펴본다.

## 22.01 KV Cache Optimization

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

키-값 캐시(Key-Value Cache, KV Cache) 최적화(Optimization)는 대규모 언어 모델(Large Language Model, LLM) 추론(Inference)의 연산 효율성을 향상시키기 위한 핵심 기술이다. 자기회귀 생성(Autoregressive Generation) 과정에서 트랜스포머 모델(Transformer Model)은 이전에 처리된 토큰에 대한 어텐션 연산(Attention Operation)을 반복적으로 수행한다. 캐싱(Caching)을 사용하지 않으면 모델은 모든 디코딩 단계(Decoding Step)에서 이전 토큰의 키(Key)와 값(Value) 표현을 다시 계산해야 하므로 상당한 연산 중복(Computational Redundancy)이 발생하고 추론 지연 시간(Inference Latency)이 증가한다.

KV 캐시는 트랜스포머 모델의 어텐션 계층(Attention Layer)에서 생성되는 중간 키 및 값 텐서(Intermediate Key and Value Tensor)를 저장하는 방식으로 동작한다. 새로운 토큰이 생성되면 모델은 해당 토큰의 질의(Query), 키(Key), 값(Value) 표현을 계산하는 동시에 캐시에 저장된 이전 키와 값을 불러온다. 이러한 메커니즘은 해당 키 및 값 투영 연산(Key and Value Projection Operation)을 반복하지 않고도 이전 문맥(Historical Context)에 대한 어텐션을 수행할 수 있도록 하여 순차적 생성(Sequential Generation)에 필요한 연산 요구량을 크게 감소시킨다.

사전 채우기 단계(Prefill Phase)에서 추론 엔진(Inference Engine)은 입력 프롬프트(Input Prompt)를 처리하고 모든 어텐션 계층에 대한 초기 KV 캐시(Initial KV Cache)를 구성한다. 이후 디코딩 단계(Decoding Phase)에서는 새롭게 생성된 키 및 값 텐서가 기존 캐시에 추가된다. 생성 과정이 지속됨에 따라 캐시는 시퀀스 길이(Sequence Length)에 비례하여 점진적으로 증가한다. 이러한 접근 방식은 중복 연산을 감소시키지만 메모리 요구량(Memory Requirement)을 증가시키므로 전체 추론 수명주기(Inference Lifecycle)에 걸쳐 세심한 관리가 필요하다.

일반적인 KV 캐시의 메모리 소비량(Memory Consumption)은 트랜스포머 계층의 수, 키-값 어텐션 헤드(Key-Value Attention Head)의 수, 어텐션 헤드 차원(Attention Head Dimension), 시퀀스 길이, 배치 크기(Batch Size), 수치 정밀도(Numerical Precision)에 따라 결정된다. 확장된 문맥 창(Extended Context Window)을 사용하는 대규모 모델은 단일 요청에 대해서도 수 기가바이트(Gigabyte)의 캐시 메모리를 요구할 수 있다. 여러 요청이 동시에 처리되면 누적 메모리 소비량이 증가하여 추론 서버(Inference Server)가 지원할 수 있는 시퀀스의 수가 크게 감소할 수 있다.

전통적인 KV 캐시 구현 방식은 사전에 정의된 최대 시퀀스 길이(Maximum Sequence Length)를 기반으로 연속적인 메모리 영역(Contiguous Memory Region)을 할당하는 경우가 많다. 이러한 접근 방식은 메모리 주소 지정(Memory Addressing)을 단순화하지만 실제 시퀀스가 할당된 용량보다 짧을 경우 상당한 메모리 낭비(Memory Waste)를 발생시킬 수 있다. 동적으로 변화하는 시퀀스 길이는 메모리 단편화(Memory Fragmentation)를 유발하여 사용 가능한 메모리의 효율적인 재사용을 방해할 수도 있다. 이러한 한계는 이질적인 작업 부하(Heterogeneous Workload)를 처리하는 운영 환경(Production Environment)에서 특히 중요해진다.

페이징 어텐션(PagedAttention)은 운영체제(Operating System)의 가상 메모리 관리(Virtual Memory Management)에서 영감을 얻어 KV 캐시 저장 공간을 고정 크기의 메모리 블록(Fixed-Size Memory Block)으로 구성함으로써 이러한 문제를 해결한다. 각 시퀀스가 연속적인 물리적 메모리 영역(Physical Memory Region)을 점유하도록 요구하는 대신, 추론 엔진은 논리적 토큰 블록(Logical Token Block)과 물리적 메모리 블록(Physical Memory Block) 사이의 매핑(Mapping)을 유지한다. 시퀀스가 증가함에 따라 메모리 블록을 동적으로 할당하고 요청이 완료되면 해제할 수 있으므로 메모리 활용률(Memory Utilization)을 향상시키고 단편화를 감소시킨다.

접두사 캐싱(Prefix Caching)은 동일한 토큰 접두사(Token Prefix)에 대해 이전에 계산된 KV 캐시 항목을 여러 요청에서 재사용할 수 있도록 함으로써 추가적인 최적화를 제공한다. 대화형 인공지능 비서(Conversational AI Assistant), 검색 증강 생성(Retrieval-Augmented Generation, RAG) 시스템, 기업용 서비스(Enterprise Service)와 같은 응용 분야에서는 공통 시스템 명령(System Instruction)이나 반복적인 문맥 정보(Contextual Information)를 빈번하게 처리한다. 호환되는 캐시 접두사를 재사용하면 불필요한 사전 채우기 연산을 제거하고 첫 번째 토큰 생성 시간(Time to First Token, TTFT)을 단축하며 전체 추론 처리량(Inference Throughput)을 향상시킬 수 있다.

KV 캐시 양자화(KV Cache Quantization)는 캐시된 키 및 값 텐서를 낮은 수치 정밀도로 저장함으로써 메모리 소비량을 감소시키는 기술이다. 일반적인 구현에서는 FP16 또는 BF16 표현을 사용하는 경우가 많지만, 최적화된 시스템에서는 FP8, INT8 또는 더 낮은 비트 형식(Lower-Bit Format)을 사용할 수 있다. 양자화 캐싱(Quantized Caching)은 사용 가능한 GPU 메모리가 지원할 수 있는 동시 시퀀스(Concurrent Sequence)의 수를 크게 증가시킬 수 있다. 그러나 어텐션 정확도(Attention Accuracy), 문맥 이해(Contextual Understanding), 생성 품질(Generation Quality)을 유지하기 위해서는 양자화 오차(Quantization Error)를 적절하게 제어해야 한다.

어텐션 아키텍처(Attention Architecture) 역시 KV 캐시 효율성에 영향을 미친다. 다중 헤드 어텐션(Multi-Head Attention, MHA)은 개별 어텐션 헤드마다 독립적인 키 및 값 표현을 유지하므로 상대적으로 높은 메모리 요구량을 발생시킨다. 다중 질의 어텐션(Multi-Query Attention, MQA)은 여러 질의 헤드(Query Head)가 하나의 키-값 헤드(Key-Value Head)를 공유하도록 하며, 그룹화 질의 어텐션(Grouped-Query Attention, GQA)은 질의 헤드를 여러 그룹으로 구성하여 키-값 표현을 공유하도록 한다. 이러한 아키텍처적 접근 방식은 어텐션 기능을 제거하지 않으면서 캐시 크기와 메모리 대역폭(Memory Bandwidth) 요구량을 감소시킨다.

장문 문맥 추론(Long-Context Inference)은 기존의 전체 어텐션(Full Attention) 방식에서 KV 캐시 저장 공간이 시퀀스 길이에 비례하여 선형적으로 증가하기 때문에 추가적인 기술적 과제를 발생시킨다. 슬라이딩 윈도우 어텐션(Sliding Window Attention)은 어텐션 연산을 사전에 정의된 최근 토큰 범위로 제한하며, 모델 아키텍처가 이를 지원하는 경우 캐시 메모리 요구량을 감소시킨다. 다른 접근 방식에서는 중요한 과거 토큰을 선택적으로 유지하거나 오래된 표현을 압축(Compression)한다. 이러한 기술은 메모리 효율성(Memory Efficiency)과 장거리 의존성(Long-Range Dependency)에 필요한 정보 보존 사이의 균형을 유지해야 한다.

KV 캐시 오프로딩(KV Cache Offloading)은 선택된 캐시 데이터를 GPU 메모리에서 CPU 메모리 또는 다른 저장 계층(Storage Tier)으로 전송함으로써 실질적으로 사용 가능한 메모리 용량을 확장한다. 이러한 계층적 메모리 관리(Hierarchical Memory Management) 전략은 추론 시스템이 사용 가능한 가속기 메모리(Accelerator Memory)의 용량을 초과하는 작업 부하를 지원할 수 있도록 한다. 그러나 캐시된 텐서를 전송하는 과정에서는 통신 오버헤드(Communication Overhead)와 추가적인 지연 시간이 발생한다. 따라서 효과적인 오프로딩을 위해서는 지능적인 데이터 배치 정책(Placement Policy), 비동기 전송(Asynchronous Transfer), 연산과 데이터 이동(Data Movement) 사이의 조율이 필요하다.

분산 추론 환경(Distributed Inference Environment)에서 KV 캐시 관리는 모델 병렬화(Model Parallelism) 및 통신 효율성(Communication Efficiency)과 밀접하게 연결된다. 텐서 병렬화(Tensor Parallelism)는 키-값 어텐션 헤드를 여러 가속기에 분산할 수 있으며, 파이프라인 병렬화(Pipeline Parallelism)는 서로 다른 트랜스포머 계층을 별도의 장치에 배치한다. 각 가속기는 자신에게 할당된 연산과 관련된 캐시를 유지한다. 효율적인 분산 캐시 관리(Distributed Cache Management)를 위해서는 불필요한 데이터 전송을 최소화하고 메모리 소비량의 균형을 유지하며 여러 장치 간의 실행을 조율해야 한다.

운영 환경의 추론 시스템(Production Inference System)은 KV 캐시 최적화를 연속 배치 처리(Continuous Batching), 요청 스케줄링(Request Scheduling), 자원 할당(Resource Allocation)과 통합해야 한다. 새롭게 유입되는 요청은 사전 채우기 단계에서 캐시 메모리를 요구하며 디코딩 과정에서도 추가적인 메모리 용량이 필요하다. 완료되거나 취소된 요청에 할당된 메모리는 신속하게 해제되어야 한다. 요청 수용 제어(Admission Control)와 캐시 제거 정책(Cache Eviction Policy)은 메모리 고갈(Memory Exhaustion)을 방지하며, 접두사 인식 스케줄링(Prefix-Aware Scheduling)은 동시 작업 부하에서 캐시 재사용률을 향상시키고 중복 연산을 감소시킬 수 있다.

KV 캐시 최적화의 효과는 메모리 활용률, 캐시 적중률(Cache Hit Rate), 첫 번째 토큰 생성 시간, 토큰 간 지연 시간(Inter-Token Latency), 처리량(Throughput), 생성 품질을 통해 평가해야 한다. 성능 측정(Performance Measurement)에는 다양한 프롬프트 길이(Prompt Length), 출력 길이(Output Length), 동시성 수준(Concurrency Level), 문맥 분포(Context Distribution)가 포함되어야 한다. 궁극적으로 KV 캐시 최적화는 트랜스포머의 어텐션 메커니즘(Attention Mechanism)과 실제 메모리 관리 기술을 연결하여 클라우드 인프라(Cloud Infrastructure), 기업용 서버(Enterprise Server), 자원이 제한된 엣지 컴퓨팅 환경(Edge Computing Environment) 전반에서 확장 가능하고 비용 효율적이며 응답성이 높은 LLM 추론을 실현한다.

## 22.02 Quantized Inference

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

양자화 추론(Quantized Inference)은 배포(Deployment) 과정에서 대규모 언어 모델(Large Language Model, LLM)의 매개변수(Parameter)와 연산 표현(Computational Representation)의 수치 정밀도(Numerical Precision)를 낮추는 핵심 최적화 기술이다. 기존의 언어 모델은 일반적으로 16비트 또는 32비트 부동소수점 표현(Floating-Point Representation)을 사용하므로 상당한 메모리 용량과 연산 자원을 요구한다. 양자화(Quantization)는 모델의 기존 예측 능력(Predictive Capability)과 생성 품질(Generation Quality)을 최대한 유지하면서 더 적은 비트로 모델을 동작시킬 수 있도록 한다.

양자화의 기본 원리는 고정밀 수치 값(High-Precision Numerical Value)을 더 작은 표현 가능 값의 집합으로 매핑(Mapping)하는 것이다. 이러한 변환은 일반적으로 스케일링 계수(Scaling Factor)와 양자화 방식에 따른 영점 매개변수(Zero-Point Parameter)를 사용하여 원래의 수치 분포(Numerical Distribution)를 근사한다. 추론 과정에서 양자화된 표현은 호환되는 하드웨어에서 직접 처리되거나 적절한 연산 형식(Computational Format)으로 변환된다. 이러한 접근 방식의 목적은 수치 근사 오차(Numerical Approximation Error)를 최소화하면서 자원 소비량(Resource Consumption)을 감소시키는 것이다.

양자화 추론에 사용되는 일반적인 수치 형식(Numerical Format)에는 FP16, BF16, FP8, INT8, INT4 및 다양한 특수 저비트 표현(Specialized Low-Bit Representation)이 포함된다. FP16과 BF16은 낮은 정밀도의 부동소수점 연산을 제공하며, FP8은 저장 공간과 연산 요구량을 더욱 감소시킨다. INT8과 INT4와 같은 정수 양자화 형식(Integer Quantization Format)은 훨씬 적은 비트를 사용하여 수치 값을 표현한다. 각 형식은 동적 범위(Dynamic Range), 수치 정확도(Numerical Accuracy), 하드웨어 호환성(Hardware Compatibility), 실행 효율성(Execution Efficiency) 측면에서 서로 다른 절충 관계(Trade-off)를 제공한다.

가중치 전용 양자화(Weight-Only Quantization)는 활성화 값(Activation Value)의 정밀도를 상대적으로 높게 유지하면서 모델 매개변수의 정밀도를 낮추는 방식이다. 특히 대규모 트랜스포머 아키텍처(Transformer Architecture)에서 모델 가중치(Model Weights)는 전체 메모리 소비량의 상당 부분을 차지하므로 이러한 접근 방식은 모델 저장 공간과 메모리 대역폭(Memory Bandwidth) 요구량을 크게 감소시킬 수 있다. 가중치 전용 양자화는 메모리에서 모델 가중치를 반복적으로 전송하는 과정이 주요 성능 병목 현상(Performance Bottleneck)이 될 수 있는 자기회귀 디코딩(Autoregressive Decoding)에서 특히 유용하다.

가중치 및 활성화 양자화(Weight and Activation Quantization)는 수치 정밀도 감소를 모델 매개변수뿐만 아니라 중간 활성화 텐서(Intermediate Activation Tensor)까지 확장한다. 이러한 접근 방식은 특수 목적 하드웨어와 최적화된 연산 커널(Optimized Computational Kernel)이 지원되는 경우 행렬 곱셈 연산(Matrix Multiplication Operation)을 가속할 수 있다. 그러나 활성화 분포(Activation Distribution)는 입력 시퀀스(Input Sequence), 모델 계층(Model Layer), 토큰 위치(Token Position)에 따라 빈번하게 변화한다. 따라서 활성화 양자화는 과도한 정보 손실(Information Loss)을 방지하고 안정적인 추론 동작(Inference Behavior)을 유지하기 위해 세심한 수치 보정(Numerical Calibration)이 필요하다.

학습 후 양자화(Post-Training Quantization, PTQ)는 광범위한 재학습(Retraining) 없이 이미 학습된 모델을 낮은 정밀도의 표현으로 변환하는 기술이다. 일반적으로 보정 데이터셋(Calibration Dataset)을 사용하여 수치 분포를 추정하고 적절한 양자화 매개변수(Quantization Parameter)를 결정한다. PTQ는 대규모 언어 모델을 다시 학습하는 데 필요한 막대한 연산 비용(Computational Cost)을 피할 수 있으므로 실용적인 배포 전략(Deployment Strategy)을 제공한다. 이러한 방식의 효과는 보정 품질(Calibration Quality), 모델 아키텍처, 양자화 세분성(Quantization Granularity), 목표 정밀도(Target Precision)에 따라 달라진다.

양자화 인식 학습(Quantization-Aware Training, QAT)은 학습 또는 미세 조정(Fine-Tuning) 과정에 모의 양자화 효과(Simulated Quantization Effect)를 통합하는 방식이다. 최적화 과정에서 모델이 수치 근사 오차에 노출되도록 함으로써 모델 매개변수가 낮은 정밀도의 표현에 적응할 수 있도록 한다. 이러한 접근 방식은 적극적인 양자화(Aggressive Quantization) 환경에서 정확도 유지(Accuracy Retention) 능력을 향상시킬 수 있으며, 특히 기존 학습 후 양자화 방식에서 허용하기 어려운 성능 저하(Performance Degradation)가 발생하는 경우 효과적이다. 그러나 QAT는 추가적인 학습 복잡성(Training Complexity), 연산 비용 및 데이터셋 요구사항을 발생시킨다.

양자화 세분성(Quantization Granularity)은 스케일링 계수와 수치 매핑(Numerical Mapping)이 모델 텐서(Model Tensor) 전반에 어떻게 분포되는지를 결정한다. 텐서 단위 양자화(Per-Tensor Quantization)는 전체 텐서에 공통 스케일링 계수를 적용하는 반면, 채널 단위 양자화(Per-Channel Quantization)는 개별 채널에 독립적인 스케일링 계수를 할당한다. 그룹 단위 양자화(Group-Wise Quantization)는 매개변수를 더 작은 그룹으로 분할하고 각각 독립적인 양자화 매개변수를 적용한다. 일반적으로 더 세밀한 양자화 단위는 수치 근사 정확도를 향상시키지만 추가적인 메타데이터(Metadata), 메모리 오버헤드(Memory Overhead), 연산 복잡성(Computational Complexity)을 발생시킨다.

현대적인 LLM 양자화 알고리즘(LLM Quantization Algorithm)은 특정 가중치와 활성화 값이 수치 정밀도 감소에 대해 나타내는 민감도(Sensitivity)를 고려한다. GPTQ는 근사적인 2차 정보(Approximate Second-Order Information)를 사용하여 가중치 양자화 과정에서 발생하는 오차를 최소화한다. 활성화 인식 가중치 양자화(Activation-aware Weight Quantization, AWQ)는 활성화 통계(Activation Statistics)를 사용하여 중요한 가중치 채널(Weight Channel)을 식별하며, SmoothQuant는 가중치와 활성화 값 사이의 양자화 난이도(Quantization Difficulty)를 재분배한다. 이러한 접근 방식은 모델 성능 저하를 제한하면서 더욱 적극적인 모델 압축(Model Compression)을 가능하게 한다.

혼합 정밀도 추론(Mixed-Precision Inference)은 언어 모델의 서로 다른 구성요소가 양자화에 대해 서로 다른 수준의 민감도를 나타낸다는 점을 활용한다. 어텐션 투영(Attention Projection), 순방향 신경망 계층(Feed-Forward Layer), 정규화 연산(Normalization Operation), 출력 계층(Output Layer)은 허용 가능한 정확도를 유지하기 위해 서로 다른 수치 형식을 요구할 수 있다. 혼합 정밀도 전략(Mixed-Precision Strategy)은 전체 모델의 정밀도를 일률적으로 낮추는 대신 민감한 연산에는 높은 정밀도를 선택적으로 유지하고 상대적으로 민감도가 낮은 구성요소에는 적극적인 양자화를 적용한다.

양자화는 자기회귀 생성(Autoregressive Generation) 과정에서 이전 어텐션 표현(Historical Attention Representation)을 저장하는 키-값 캐시(Key-Value Cache, KV Cache)에도 적용할 수 있다. 캐시 정밀도(Cache Precision)를 낮추면 메모리 소비량과 대역폭 요구량이 감소하며, 특히 긴 문맥 창(Long Context Window)이나 다수의 동시 요청(Concurrent Request)을 처리하는 환경에서 효과적이다. 그러나 캐시된 표현(Cached Representation)에서 발생하는 양자화 오차(Quantization Error)는 후속 어텐션 연산에 영향을 미칠 수 있다. 따라서 효과적인 캐시 양자화(Cache Quantization)는 효율적인 메모리 접근(Memory Access)을 지원하면서 문맥 정보(Contextual Information)를 보존해야 한다.

양자화 추론의 실질적인 이점은 하드웨어 아키텍처(Hardware Architecture)와 소프트웨어 구현(Software Implementation)에 크게 의존한다. 현대적인 GPU와 특수 목적 인공지능 가속기(AI Accelerator)는 저정밀도 행렬 연산(Low-Precision Matrix Operation)을 위한 전용 연산 장치(Dedicated Computational Unit)를 제공할 수 있다. 최적화된 추론 엔진(Inference Engine)은 양자화된 표현을 커널 융합(Kernel Fusion), 효율적인 메모리 배치(Memory Layout), 특수화된 행렬 곱셈 루틴(Specialized Matrix Multiplication Routine)과 결합한다. 적절한 하드웨어와 커널 지원이 없으면 양자화는 메모리 소비량을 감소시키더라도 의미 있는 실행 속도(Execution Speed) 향상을 제공하지 못할 수 있다.

양자화 추론은 엣지 컴퓨팅(Edge Computing)과 자원이 제한된 배포 환경(Resource-Constrained Deployment Environment)에서 특히 중요하다. 더 작은 모델 표현(Model Representation)은 제한된 메모리 용량, 연산 성능(Computational Performance), 전력 예산(Power Budget)을 가진 장치에서도 언어 모델이 동작할 수 있도록 한다. 클라우드(Cloud) 및 기업용 환경(Enterprise Environment)에서는 양자화를 통해 모델 집적도(Model Density)를 높이고 더 높은 요청 동시성(Request Concurrency)을 지원하며 인프라 비용(Infrastructure Cost)을 절감할 수 있다. 이러한 장점은 양자화를 다양한 컴퓨팅 플랫폼(Computing Platform)에 생성형 인공지능(Generative AI) 기능을 배포하기 위한 핵심 기반 기술(Enabling Technology)로 만든다.

양자화 추론의 효과는 연산 성능 측정(Computational Measurement)과 정성적 측정(Qualitative Measurement)을 모두 활용하여 평가해야 한다. 메모리 소비량, 추론 지연 시간(Inference Latency), 토큰 처리량(Token Throughput), 에너지 효율성(Energy Efficiency), 배포 비용(Deployment Cost)은 혼란도(Perplexity), 추론 정확도(Reasoning Accuracy), 사실적 일관성(Factual Consistency), 작업별 성능(Task-Specific Performance)과 함께 검토되어야 한다. 궁극적으로 양자화는 수치 정밀도, 모델 지능(Model Intelligence), 하드웨어 역량(Hardware Capability), 운영 요구사항(Operational Requirement) 사이의 균형을 유지하여 확장 가능하고 경제적으로 지속 가능한 LLM 배포를 실현하는 시스템 수준의 최적화 전략(System-Level Optimization Strategy)이다.

## 22.03 Speculative Decoding

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

추측 디코딩(Speculative Decoding)은 대규모 언어 모델(Large Language Model, LLM)의 자기회귀 생성(Autoregressive Generation)을 가속하기 위해 설계된 추론 최적화(Inference Optimization) 기술이다. 기존의 디코딩(Decoding)은 한 번에 하나의 토큰을 생성하므로 새로운 토큰마다 모델을 순차적으로 실행해야 한다. 추측 디코딩은 여러 후보 토큰(Candidate Token)을 미리 예측하고 병렬 연산(Parallel Computation)을 통해 이를 검증함으로써 이러한 순차적 의존성(Sequential Dependency)을 감소시키며, 출력 품질(Output Quality)을 반드시 저하시키지 않으면서 생성 속도(Generation Speed)를 향상시킨다.

추측 디코딩의 근본적인 개발 동기는 트랜스포머 기반 추론(Transformer-Based Inference)의 연산 특성(Computational Characteristics)에서 비롯된다. 자기회귀 디코딩(Autoregressive Decoding) 과정에서는 개별 토큰을 생성하기 위해 가속기 메모리(Accelerator Memory)에 저장된 대규모 모델 가중치(Model Weights)에 반복적으로 접근해야 한다. 이러한 과정은 연산 능력(Computational Capacity)보다 메모리 대역폭(Memory Bandwidth)에 의해 제한되는 경우가 많다. 추측 디코딩은 대상 모델(Target Model)을 한 번 실행할 때 수행되는 유효 연산량(Useful Computation)을 증가시키고자 한다.

일반적인 추측 디코딩 아키텍처(Speculative Decoding Architecture)는 초안 모델(Draft Model)과 대상 모델(Target Model)로 구성된다. 초안 모델은 일반적으로 규모가 작고 연산 비용(Computational Cost)이 낮은 언어 모델로, 여러 후보 토큰을 자기회귀 방식으로 생성한다. 대상 모델은 최종 출력(Final Output)을 결정하는 역할을 수행하는 더 큰 언어 모델이다. 대상 모델은 모든 토큰을 개별적으로 생성하는 대신 한 번의 병렬 순방향 연산(Parallel Forward Pass)을 통해 제안된 토큰 시퀀스(Token Sequence)를 평가한다.

추측 디코딩 과정은 초안 모델이 현재 문맥(Current Context)을 기반으로 사전에 정의된 수의 후보 토큰을 생성하는 단계에서 시작된다. 이러한 토큰은 대상 모델에 전달되며, 대상 모델은 해당 조건부 확률 분포(Conditional Probability Distribution)를 계산한다. 이후 검증 메커니즘(Verification Mechanism)은 제안된 토큰 중 어떤 토큰을 수용할 수 있는지 결정한다. 여러 개의 연속적인 후보 토큰이 수용되면 시스템은 수용된 모든 토큰에 대해 대상 모델을 개별적으로 실행하지 않고도 생성 시퀀스(Generated Sequence)를 확장할 수 있다.

수용 메커니즘(Acceptance Mechanism)은 대상 모델의 통계적 동작(Statistical Behavior)을 보존하는 데 필수적이다. 확률적 추측 샘플링(Probabilistic Speculative Sampling)에서는 초안 모델과 대상 모델에서 계산된 후보 토큰의 확률 관계에 따라 해당 토큰의 수용 여부가 결정된다. 후보 토큰이 거부되면 적절하게 보정된 확률 분포(Corrected Probability Distribution)에서 대체 토큰(Replacement Token)을 샘플링(Sampling)한다. 이러한 절차가 올바르게 구현되면 최종 생성 시퀀스가 대상 모델의 원래 확률 분포(Original Distribution)를 따르도록 보장할 수 있다.

추측 디코딩은 탐욕적 디코딩(Greedy Decoding)과 같은 결정론적 생성 전략(Deterministic Generation Strategy)도 지원할 수 있다. 이러한 구성에서 대상 모델은 제안된 각 토큰이 자신이 선호하는 다음 토큰 예측(Next-Token Prediction)과 일치하는지 검증한다. 일치하는 후보 토큰은 불일치가 발생할 때까지 수용되며, 불일치가 발생한 지점에서는 대상 모델이 적절한 대체 토큰을 제공한다. 이러한 접근 방식은 대상 모델의 순차적 순방향 연산(Sequential Forward Pass) 횟수를 감소시키면서 기존 탐욕적 디코딩의 결과를 재현할 수 있다.

추측 디코딩의 효과는 대상 모델에 의해 성공적으로 검증된 제안 토큰의 비율을 나타내는 수용률(Acceptance Rate)에 크게 의존한다. 일반적으로 수용률이 높을수록 각 검증 주기(Verification Cycle)에서 더 많은 토큰을 생성할 수 있다. 그러나 초안 토큰(Draft Token)을 생성하고 거부된 후보 토큰을 검증하는 데 필요한 연산 비용도 고려해야 한다. 대상 모델과의 일치도가 낮은 초안 모델은 의미 있는 추론 가속(Inference Acceleration)을 달성하지 못하면서 추가적인 오버헤드(Overhead)를 발생시킬 수 있다.

따라서 초안 모델 선택(Draft Model Selection)은 중요한 엔지니어링 의사결정(Engineering Decision)에 해당한다. 효과적인 초안 모델은 대상 모델보다 훨씬 낮은 실행 비용(Execution Cost)을 유지하면서 충분히 정확한 예측을 제공해야 한다. 동일한 모델 계열(Model Family)에 속하는 소규모 모델은 토큰화 방식(Tokenization Scheme)과 유사한 언어적 표현(Linguistic Representation)을 공유할 수 있으므로 적절한 호환성(Compatibility)을 제공하는 경우가 많다. 지식 증류(Knowledge Distillation)는 초안 모델과 대상 모델의 확률 분포 사이의 일치도를 더욱 향상시킬 수 있다.

추측 길이(Speculation Length)는 대상 모델의 검증이 수행되기 전에 생성되는 후보 토큰의 수를 결정한다. 추측 길이가 길어지면 단일 검증 주기에서 더 많은 토큰을 수용할 기회가 증가하지만, 초안 연산량(Draft Computation)과 잠재적으로 낭비되는 검증 작업량(Verification Work)도 증가한다. 적응형 추측 디코딩(Adaptive Speculative Decoding)은 최근 수용률, 문맥 복잡성(Contextual Complexity), 사용 가능한 연산 자원(Computational Resource), 현재 추론 작업 부하(Inference Workload) 조건에 따라 추측 길이를 동적으로 조정한다.

현대적인 추측 디코딩은 기존의 이중 모델 아키텍처(Two-Model Architecture)를 넘어 다양한 방식으로 확장되고 있다. 자기 추측 디코딩(Self-Speculative Decoding)은 대상 모델 자체의 선택된 계층(Selected Layer)이나 단순화된 실행 경로(Simplified Execution Path)를 사용하여 예비 토큰 예측(Preliminary Token Prediction)을 생성한다. 다른 접근 방식에서는 대상 모델 아키텍처에 연결된 보조 예측 헤드(Auxiliary Prediction Head) 또는 경량 모듈(Lightweight Module)을 활용한다. 이러한 방법은 공유 내부 표현(Shared Internal Representation)을 활용하면서 독립적인 초안 모델을 유지하는 데 필요한 메모리 오버헤드(Memory Overhead)를 감소시킬 수 있다.

다중 토큰 예측(Multi-Token Prediction)과 트리 기반 추측 디코딩(Tree-Based Speculative Decoding)은 후보 생성 전략(Candidate Generation Strategy)의 범위를 더욱 확장한다. 트리 기반 접근 방식은 단일 선형 시퀀스(Linear Sequence)를 제안하는 대신 여러 개의 가능한 후속 토큰 시퀀스(Token Continuation)를 구성하고 특수화된 어텐션 마스크(Specialized Attention Mask)를 사용하여 이를 검증한다. 이러한 방식은 수용 가능한 후속 시퀀스를 식별할 확률을 증가시키지만 추가적인 연산 및 메모리 요구량을 발생시킨다. 따라서 실질적인 가속 효과를 달성하기 위해서는 효율적인 후보 선택(Candidate Selection)과 트리 구성(Tree Construction)이 필수적이다.

키-값 캐시(Key-Value Cache, KV Cache) 관리는 추측 디코딩 효율성(Speculative Decoding Efficiency)과 밀접하게 관련되어 있다. 초안 생성(Draft Generation)과 대상 모델 검증(Target Model Verification) 모두 후보 토큰에 대한 캐시된 어텐션 표현(Cached Attention Representation)을 요구할 수 있다. 제안된 토큰이 거부되면 해당 추측 캐시 항목(Speculative Cache Entry)을 폐기하거나 이전 상태로 되돌려야 한다. 수용된 토큰은 후속 생성 과정에서 계속 사용할 수 있다. 효율적인 캐시 할당(Cache Allocation), 동기화(Synchronization), 롤백 메커니즘(Rollback Mechanism)은 불필요한 메모리 소비와 반복 연산을 방지한다.

하드웨어 활용률(Hardware Utilization)과 작업 부하 특성(Workload Characteristics)은 추측 디코딩의 실질적인 성능 향상 효과를 결정한다. 기존 디코딩이 메모리 대역폭에 의해 제한되는 경우 병렬 검증(Parallel Verification)은 연산 자원 활용률(Computational Utilization)을 향상시킬 수 있다. 그러나 대규모 배치 처리(Batching)가 적용된 추론 작업 부하는 이미 높은 가속기 활용률(Accelerator Utilization)을 달성하고 있을 수 있으므로 추측 디코딩의 상대적인 이점이 감소할 수 있다. 따라서 추가적인 초안 모델 실행, 커널 실행(Kernel Launch), 메모리 전송(Memory Transfer), 동기화 오버헤드(Synchronization Overhead)를 전체 추론 파이프라인(Inference Pipeline) 내에서 평가해야 한다.

운영 환경의 추론 엔진(Production Inference Engine)은 추측 디코딩을 연속 배치 처리(Continuous Batching), 요청 스케줄링(Request Scheduling), 양자화 추론(Quantized Inference), 분산 모델 실행(Distributed Model Execution)과 통합해야 한다. 서로 다른 요청은 상당히 다른 수용률과 생성 패턴(Generation Pattern)을 나타낼 수 있다. 적응형 스케줄링 메커니즘(Adaptive Scheduling Mechanism)은 예상되는 성능 향상 효과에 따라 추측 연산(Speculative Computation)을 할당할 수 있다. 자원이 제한된 환경(Resource-Constrained Environment)에서는 초안 모델에 필요한 추가 메모리와 사용 가능한 메모리 용량 및 동시 요청(Concurrent Request) 요구사항 사이의 균형을 유지해야 한다.

추측 디코딩의 성능은 생성 지연 시간(Generation Latency), 검증 주기당 수용 토큰 수(Accepted Tokens per Verification Cycle), 토큰 처리량(Token Throughput), 메모리 소비량(Memory Consumption), 에너지 효율성(Energy Efficiency), 출력 분포 충실도(Output Distribution Fidelity)를 사용하여 평가해야 한다. 대표적인 벤치마크(Benchmark)에는 다양한 프롬프트 길이(Prompt Length), 생성 작업(Generation Task), 샘플링 구성(Sampling Configuration), 동시성 수준(Concurrency Level)이 포함되어야 한다. 궁극적으로 추측 디코딩은 순차적 토큰 생성(Sequential Token Generation)을 더욱 병렬화된 실행 과정(Parallel Execution Process)으로 전환함으로써 높은 응답성(Responsiveness), 확장성(Scalability), 비용 효율성(Cost Efficiency)을 갖춘 LLM 추론을 실현하기 위한 중요한 기술적 기반을 제공한다.

## 22.04 Batching and Throughput

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

배치 처리(Batching)와 처리량 최적화(Throughput Optimization)는 여러 요청을 효율적으로 처리하도록 설계된 대규모 언어 모델(Large Language Model, LLM) 추론 시스템(Inference System)의 핵심 구성요소이다. 개별 추론 요청(Inference Request)은 사용 가능한 가속기 자원(Accelerator Resource)의 일부만 활용할 수 있지만, 배치 처리는 여러 요청을 하나의 공유 연산 작업 부하(Shared Computational Workload)로 결합한다. 이러한 접근 방식은 하드웨어 활용률(Hardware Utilization)을 향상시키고 토큰당 평균 연산 비용(Average Computational Cost per Token)을 감소시키며 추론 인프라(Inference Infrastructure)의 전체 처리 용량(Processing Capacity)을 증가시킨다.

처리량(Throughput)은 지정된 시간 동안 완료된 연산 작업량(Computational Workload)을 나타낸다. LLM 추론에서 처리량은 일반적으로 초당 입력 토큰 수(Input Tokens per Second), 초당 출력 토큰 수(Output Tokens per Second) 또는 초당 완료 요청 수(Completed Requests per Second)로 측정된다. 이러한 측정 지표는 시스템 성능(System Performance)의 서로 다른 측면을 나타내므로 작업 부하 특성(Workload Characteristics)에 따라 해석해야 한다. 높은 전체 처리량(Aggregate Throughput)은 하드웨어 자원을 비례적으로 증가시키지 않고도 추론 인프라가 더 많은 동시 사용자(Concurrent User)를 지원할 수 있도록 한다.

배치 처리의 기본 원리는 동일한 모델 아키텍처(Model Architecture)를 통해 여러 입력 시퀀스(Input Sequence)를 동시에 처리하는 것이다. 독립적인 요청마다 모델 가중치(Model Weights)를 반복적으로 불러오는 대신, 배치 실행(Batched Execution)은 여러 시퀀스가 가중치 접근(Weight Access)과 연산 작업(Computational Operation)을 공유할 수 있도록 한다. 이를 통해 산술 집약도(Arithmetic Intensity)가 증가하고 더욱 효율적인 행렬 곱셈(Matrix Multiplication)이 가능해진다. 결과적으로 배치 처리는 충분히 활용되지 않는 가속기 자원을 생산적인 연산 용량(Computational Capacity)으로 전환할 수 있다.

정적 배치 처리(Static Batching)는 추론이 시작되기 전에 여러 요청을 수집하여 고정된 실행 그룹(Fixed Execution Group)으로 구성하는 전통적인 접근 방식이다. 배치 내의 모든 요청은 각 생성 작업(Generation Task)이 완료될 때까지 함께 처리된다. 정적 배치 처리는 구현(Implementation)과 자원 할당(Resource Allocation)을 단순화하지만 요청마다 서로 다른 시퀀스 길이(Sequence Length)를 가지는 경우 비효율적일 수 있다. 짧은 요청은 먼저 완료되더라도 연산 자원이 상대적으로 긴 시퀀스에 계속 할당된 상태로 유지될 수 있다.

동적 배치 처리(Dynamic Batching)는 유입되는 요청과 사용 가능한 연산 용량에 따라 배치 구성(Batch Composition)을 조정함으로써 자원 활용률(Resource Utilization)을 향상시킨다. 추론 엔진(Inference Engine)은 사전에 정의된 배치 크기(Batch Size)에만 의존하는 대신 설정 가능한 스케줄링 간격(Configurable Scheduling Interval) 내에서 요청을 수집한다. 이러한 접근 방식은 변동하는 트래픽 패턴(Fluctuating Traffic Pattern)과 이질적인 작업 부하(Heterogeneous Workload)에 대응할 수 있다. 그러나 더 큰 배치를 구성하기 위해 대기하는 과정에서 개별 요청의 대기열 지연 시간(Queuing Latency)이 추가로 발생할 수 있다.

반복 단계 수준의 배치 처리(Iteration-Level Batching)라고도 불리는 연속 배치 처리(Continuous Batching)는 자기회귀 생성(Autoregressive Generation) 과정에서 추론 엔진이 활성 배치(Active Batch)를 동적으로 변경할 수 있도록 한다. 완료된 요청은 즉시 제거되며, 새롭게 수용된 요청은 후속 디코딩 반복 단계(Decoding Iteration)에 참여할 수 있다. 이러한 메커니즘은 완료된 시퀀스가 연산 자원을 불필요하게 점유하는 것을 방지한다. 연속 배치 처리는 가변적인 프롬프트 길이(Variable Prompt Length)와 예측하기 어려운 출력 길이(Unpredictable Output Length)를 가진 작업 부하에서 특히 효과적이다.

사전 채우기 단계(Prefill Phase)와 디코딩 단계(Decode Phase)는 서로 다른 배치 처리 요구사항(Batching Requirement)을 발생시킨다. 사전 채우기는 입력 토큰을 병렬로 처리하며 상당한 연산 용량을 요구하는 경우가 많은 반면, 디코딩은 각 활성 시퀀스(Active Sequence)에 대해 개별 토큰을 생성하며 메모리 대역폭(Memory Bandwidth)에 크게 의존하는 경우가 많다. 적절한 스케줄링 없이 이러한 단계를 결합하면 상호 간섭(Interference)이 발생할 수 있다. 따라서 효율적인 추론 엔진은 서로 다른 자원 소비 패턴(Resource Consumption Pattern)에 따라 사전 채우기와 디코딩 작업 부하를 조율한다.

분할 사전 채우기(Chunked Prefill)는 긴 입력 프롬프트를 더 작은 연산 구간(Computational Segment)으로 분할하여 활성 디코딩 요청(Active Decoding Request)과 함께 스케줄링할 수 있도록 한다. 이러한 메커니즘이 없으면 긴 프롬프트를 처리하는 과정에서 기존 사용자의 토큰 생성(Token Generation)이 일시적으로 중단될 수 있다. 사전 채우기 연산을 여러 실행 반복 단계(Execution Iteration)에 분산함으로써 분할 사전 채우기는 더욱 일관된 토큰 간 지연 시간(Inter-Token Latency)을 유지하고 전체 가속기 활용률(Accelerator Utilization)을 향상시키며 장문 문맥 추론 작업 부하(Long-Context Inference Workload)를 지원한다.

배치 크기 선택(Batch Size Selection)은 처리량, 지연 시간(Latency), 메모리 소비량(Memory Consumption) 사이의 근본적인 절충 관계(Trade-off)를 포함한다. 일반적으로 더 큰 배치는 연산 병렬성(Computational Parallelism)을 증가시키고 더 많은 요청에서 모델 가중치 접근을 공유함으로써 전체 처리량을 향상시킨다. 그러나 활성화 값 저장 공간(Activation Storage), 키-값 캐시(Key-Value Cache, KV Cache) 요구량, 스케줄링 복잡성(Scheduling Complexity)도 증가시킨다. 일정 수준을 초과하면 추가적인 배치 처리에 따른 성능 향상 효과가 감소하거나 사용 가능한 메모리 용량(Memory Capacity)을 초과할 수 있다.

KV 캐시 관리(KV Cache Management)는 다수의 동시 추론 요청(Concurrent Inference Request)을 지원할 때 특히 중요하다. 각 활성 시퀀스는 이전 어텐션 표현(Historical Attention Representation)을 유지하기 위한 메모리를 요구하며, 생성 과정이 진행됨에 따라 캐시 소비량(Cache Consumption)이 증가한다. 페이징 어텐션(PagedAttention), 접두사 캐싱(Prefix Caching), 캐시 양자화(Cache Quantization)는 메모리 오버헤드(Memory Overhead)를 감소시키고 할당 효율성(Allocation Efficiency)을 향상시키는 데 기여한다. 이러한 메커니즘은 가속기 메모리를 비례적으로 증가시키지 않고도 추론 엔진이 더 큰 실효 배치 크기(Effective Batch Size)를 유지할 수 있도록 한다.

요청 스케줄링(Request Scheduling)은 사용 가능한 연산 자원이 서로 경쟁하는 추론 작업 부하 사이에 어떻게 분배되는지를 결정한다. 스케줄링 정책(Scheduling Policy)은 요청 도착 순서(Arrival Order), 프롬프트 길이, 예상 생성 길이(Expected Generation Length), 요청 우선순위(Request Priority), 서비스 수준 요구사항(Service-Level Requirement)을 고려할 수 있다. 요청 수용 제어(Admission Control)는 과도한 요청으로 인해 메모리 용량이 초과되거나 지연 시간이 허용 가능한 한계 이상으로 증가하는 것을 방지한다. 공정 스케줄링(Fair Scheduling)은 장시간 실행되는 요청이나 높은 우선순위의 요청이 다른 작업 부하를 무기한 지연시키는 것도 방지한다.

분산 추론(Distributed Inference)은 배치 처리와 처리량 최적화를 여러 가속기와 컴퓨팅 노드(Computing Node)로 확장한다. 텐서 병렬화(Tensor Parallelism)와 파이프라인 병렬화(Pipeline Parallelism)는 모델 연산(Model Computation)을 분산시키며, 복제된 모델 인스턴스(Replicated Model Instance)는 독립적인 요청 그룹(Request Group)이 동시에 실행될 수 있도록 한다. 부하 분산 메커니즘(Load Balancing Mechanism)은 사용 가능한 처리 용량과 작업 부하 조건에 따라 유입 트래픽(Incoming Traffic)을 분배한다. 효율적인 처리량 확장(Throughput Scaling)을 달성하기 위해서는 통신 오버헤드(Communication Overhead)와 동기화 비용(Synchronization Cost)을 세심하게 제어해야 한다.

운영 환경의 추론 시스템(Production Inference System)은 변화하는 트래픽 패턴과 자원 가용성(Resource Availability)에 대응하는 적응형 스케줄링 전략(Adaptive Scheduling Strategy)을 점차 적극적으로 활용하고 있다. 토큰 기반 스케줄링(Token-Based Scheduling)은 요청 수에만 의존하는 대신 하나의 실행 반복 단계에서 처리되는 전체 토큰 수를 제한한다. 자동 확장(Automatic Scaling)은 수요에 따라 추론 복제본(Inference Replica)의 수를 조정할 수 있다. 이러한 메커니즘은 변동하는 작업 부하(Fluctuating Workload)에서도 예측 가능한 서비스 성능(Service Performance)을 유지하면서 자원 할당 효율성을 향상시킨다.

처리량 평가(Throughput Evaluation)는 전체 시스템 성능(Aggregate System Performance)과 개별 사용자 경험(Individual User Experience)을 모두 고려해야 한다. 첫 번째 토큰 생성 시간(Time to First Token, TTFT), 출력 토큰당 시간(Time Per Output Token, TPOT), 토큰 간 지연 시간, 요청 완료 시간(Request Completion Time), 꼬리 지연 시간(Tail Latency)은 토큰 처리량(Token Throughput)과 함께 필수적인 측정 지표를 제공한다. 유효 처리량(Goodput)은 지정된 서비스 수준 목표(Service-Level Objective, SLO)를 충족하는 유효 처리 용량을 측정한다. 대표적인 벤치마크(Benchmark)는 다양한 시퀀스 길이, 동시성 수준(Concurrency Level), 요청 도착률(Request Arrival Rate), 하드웨어 구성(Hardware Configuration)을 검토해야 한다.

궁극적으로 배치 처리와 처리량 최적화는 모델 실행(Model Execution), 메모리 관리(Memory Management), 연산 스케줄링(Computational Scheduling), 서빙 인프라(Serving Infrastructure)를 통합하는 시스템 수준의 엔지니어링(System-Level Engineering) 분야이다. 과도한 배치 처리는 응답성(Responsiveness)을 저하시킬 수 있으므로 단순히 전체 처리량(Raw Throughput)을 극대화하는 것만으로는 효과적인 추론 서비스(Inference Service)를 보장할 수 없다. 성공적인 최적화는 다양한 LLM 배포 환경(Deployment Environment)에서 연산 효율성(Computational Efficiency), 지연 시간 요구사항(Latency Requirement), 서비스 신뢰성(Service Reliability), 에너지 소비량(Energy Consumption), 운영 비용(Operational Cost) 사이의 균형을 유지하는 것이다.

## 22.05 Low Latency LLM Serving

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

저지연 대규모 언어 모델 서빙(Low-Latency Large Language Model Serving, Low-Latency LLM Serving)은 모델 품질(Model Quality), 서비스 신뢰성(Service Reliability), 연산 효율성(Computational Efficiency)을 유지하면서 엄격한 시간 요구사항(Timing Requirement) 내에 생성된 응답을 제공하는 엔지니어링 분야이다. 전체 처리량(Aggregate Throughput)을 주로 강조하는 오프라인 추론 작업 부하(Offline Inference Workload)와 달리, 대화형 응용 시스템(Interactive Application)은 신속한 응답 시작(Response Initiation)과 일관된 토큰 생성(Token Generation)을 요구한다. 이러한 요구사항으로 인해 지연 시간 최적화(Latency Optimization)는 생성형 인공지능(Generative AI)의 실제 배포에 필수적인 요소가 된다.

종단 간 추론 지연 시간(End-to-End Inference Latency)은 네트워크 통신(Network Communication), 요청 대기열 처리(Request Queuing), 토큰화(Tokenization), 프롬프트 처리(Prompt Processing), 자기회귀 디코딩(Autoregressive Decoding), 응답 전송(Response Transmission)을 포함하는 여러 구성요소로 이루어진다. 각 구성요소는 사용자가 경험하는 전체 응답 시간에 영향을 미친다. 따라서 다른 시스템 구성요소에서 상당한 지연이 발생하는 경우 모델 실행(Model Execution)만을 최적화하는 것은 제한적인 효과를 제공할 수 있다. 효과적인 저지연 서빙을 위해서는 전체 추론 파이프라인(Inference Pipeline)에 걸친 통합 최적화(Coordinated Optimization)가 필요하다.

첫 번째 토큰 생성 시간(Time to First Token, TTFT)은 요청 제출(Request Submission) 시점부터 첫 번째 생성 토큰이 전달되기까지의 시간 간격을 측정한다. 출력 토큰당 시간(Time Per Output Token, TPOT)은 후속 토큰을 생성하는 데 필요한 평균 시간을 나타내며, 토큰 간 지연 시간(Inter-Token Latency, ITL)은 연속적인 출력 토큰 사이의 개별 시간 간격을 측정한다. 이러한 측정 지표(Metric)는 초기 응답성(Initial Responsiveness)과 생성 일관성(Generation Consistency)을 구분하며 대화형 추론 성능(Interactive Inference Performance)을 평가하기 위한 기반을 제공한다.

사전 채우기 단계(Prefill Phase)는 모델이 첫 번째 출력 토큰을 생성하기 전에 입력 프롬프트(Input Prompt)를 처리해야 하므로 초기 응답 지연 시간(Initial Response Latency)에 큰 영향을 미친다. 긴 프롬프트, 검색된 문서(Retrieved Document), 방대한 대화 기록(Conversation History)은 연산 요구량(Computational Requirement)을 증가시킨다. 접두사 캐싱(Prefix Caching), 효율적인 어텐션 커널(Attention Kernel), 프롬프트 압축(Prompt Compression), 최적화된 토큰화(Optimized Tokenization)는 이러한 오버헤드(Overhead)를 감소시킬 수 있다. 그러나 프롬프트 길이를 줄이는 과정에서 정확한 생성에 필요한 문맥 정보(Contextual Information)가 제거되어서는 안 된다.

디코딩 단계(Decode Phase)는 후속 출력 토큰(Output Token)이 얼마나 빠르게 생성되는지를 결정한다. 자기회귀 디코딩은 모델 가중치(Model Weights)와 이전 어텐션 표현(Historical Attention Representation)에 반복적으로 접근하므로 성능이 메모리 대역폭(Memory Bandwidth)에 의해 제한되는 경우가 많다. 양자화 추론(Quantized Inference), 최적화된 키-값 캐시(Key-Value Cache, KV Cache) 관리, 추측 디코딩(Speculative Decoding)은 이러한 병목 현상(Bottleneck)을 완화할 수 있다. 이러한 기술의 효과는 모델 아키텍처(Model Architecture), 하드웨어 역량(Hardware Capability), 작업 부하 특성(Workload Characteristics)에 따라 달라진다.

스트리밍 응답 전달(Streaming Response Delivery)은 생성된 토큰이나 텍스트 조각(Text Fragment)을 사용할 수 있는 즉시 전송함으로써 체감 응답성(Perceived Responsiveness)을 향상시킨다. 사용자는 전체 응답이 완료될 때까지 기다리는 대신 생성 과정이 진행되는 동안 응답을 읽기 시작할 수 있다. 스트리밍(Streaming)이 반드시 전체 연산 지연 시간(Total Computational Latency)을 감소시키는 것은 아니지만 체감 대기 시간(Perceived Waiting Time)을 줄일 수 있다. 효율적인 스트리밍을 위해서는 버퍼링(Buffering), 네트워크 전송(Network Transmission), 요청 취소 처리(Cancellation Handling), 클라이언트 측 렌더링(Client-Side Rendering) 사이의 조율이 필요하다.

요청 스케줄링(Request Scheduling)은 동시 작업 부하(Concurrent Workload) 환경에서 예측 가능한 추론 지연 시간(Inference Latency)을 유지하는 데 핵심적인 역할을 수행한다. 연속 배치 처리(Continuous Batching)는 가속기 활용률(Accelerator Utilization)을 향상시키며, 지연 시간 인식 스케줄링(Latency-Aware Scheduling)은 시간 요구사항과 사용 가능한 자원에 따라 요청의 우선순위를 결정한다. 지나치게 큰 배치(Batch)는 대기열 지연 시간(Queuing Delay)과 토큰 생성 간격(Token Generation Interval)을 증가시킬 수 있다. 효과적인 스케줄링은 전체 처리량과 개별 응답 시간(Individual Response Time), 서비스 수준 목표(Service-Level Objective, SLO) 사이의 균형을 유지해야 한다.

분할 사전 채우기(Chunked Prefill)와 분리형 추론(Disaggregated Inference)은 프롬프트 처리와 토큰 생성 사이의 상호 간섭(Interference)을 감소시키기 위한 아키텍처적 접근 방식을 제공한다. 분할 사전 채우기는 긴 프롬프트를 더 작은 실행 구간(Execution Segment)으로 분할하는 반면, 분리형 추론은 사전 채우기와 디코딩 연산을 별도의 자원 풀(Resource Pool)에 할당한다. 이러한 접근 방식은 독립적인 자원 최적화(Independent Resource Optimization)를 가능하게 하지만 장치 간 KV 캐시 데이터 전송 과정에서 추가적인 통신 지연 시간(Communication Latency)이 발생할 수 있다.

최적화된 추론 런타임(Optimized Inference Runtime)은 커널 융합(Kernel Fusion), 효율적인 어텐션 구현(Attention Implementation), 그래프 기반 실행(Graph-Based Execution), 특수화된 행렬 곱셈 루틴(Specialized Matrix Multiplication Routine)을 통해 실행 오버헤드(Execution Overhead)를 감소시킨다. 커널 융합은 여러 연산을 결합하여 중간 메모리 전송(Intermediate Memory Transfer)과 커널 실행 오버헤드(Kernel Launch Overhead)를 줄인다. CUDA 그래프(CUDA Graphs)는 호환되는 작업 부하에서 CPU 측 스케줄링 비용(CPU-Side Scheduling Cost)을 더욱 감소시킬 수 있다. 이러한 최적화 기술은 반복적인 자기회귀 디코딩 단계(Autoregressive Decoding Iteration)에서 특히 중요하다.

하드웨어 선택(Hardware Selection)은 달성 가능한 서빙 지연 시간(Serving Latency)에 상당한 영향을 미친다. 고대역폭 메모리(High-Bandwidth Memory, HBM), 충분한 가속기 메모리 용량(Accelerator Memory Capacity), 효율적인 수치 연산(Numerical Computation), 고속 상호 연결(High-Speed Interconnect)은 응답성이 높은 모델 실행을 지원한다. 텐서 병렬화(Tensor Parallelism)는 모델 연산을 여러 가속기에 분산함으로써 연산 시간을 감소시킬 수 있지만 집단 통신(Collective Communication)은 동기화 오버헤드(Synchronization Overhead)를 발생시킨다. 따라서 하드웨어 구성(Hardware Configuration)은 실제 작업 부하 요구사항(Workload Requirement)을 반영해야 한다.

모델 라우팅(Model Routing)은 지연 시간과 인프라 비용(Infrastructure Cost)을 제어하기 위한 또 다른 메커니즘을 제공한다. 요청은 작업 복잡성(Task Complexity), 요구되는 추론 능력(Reasoning Capability), 응답 시간 제약 조건(Response-Time Constraint)에 따라 서로 다른 모델로 전달될 수 있다. 소규모 모델(Smaller Model)은 비교적 단순한 요청을 효율적으로 처리할 수 있으며, 대규모 모델(Larger Model)은 더욱 복잡한 작업을 처리한다. 효과적인 모델 라우팅을 위해서는 불필요한 지연이나 응답 품질 저하(Response Quality Degradation)를 방지할 수 있는 신뢰성 높은 작업 분류(Task Classification), 품질 평가(Quality Evaluation), 대체 처리 메커니즘(Fallback Mechanism)이 필요하다.

운영 환경의 서빙 아키텍처(Production Serving Architecture)는 콜드 스타트 지연 시간(Cold-Start Latency), 트래픽 변동(Traffic Fluctuation), 자원 경합(Resource Contention) 문제도 해결해야 한다. 빈번하게 사용되는 모델을 가속기 메모리에 상주시킴으로써 초기화 지연 시간(Initialization Delay)을 감소시킬 수 있으며, 사전에 준비된 추론 복제본(Warm Inference Replica)은 수요 증가 시 서비스 준비 상태(Readiness)를 향상시킨다. 예측 기반 자동 확장(Predictive Autoscaling)과 부하 분산(Load Balancing)은 사용 가능한 인스턴스(Instance)에 작업 부하를 분배한다. 요청 수용 제어(Admission Control)와 역압력 메커니즘(Backpressure Mechanism)은 과도한 수요로 인해 추론 서비스가 불안정해지는 것을 방지한다.

꼬리 지연 시간(Tail Latency)은 평균 응답 시간(Average Response Time)이 개별 사용자에게 발생하는 심각한 지연을 드러내지 못할 수 있기 때문에 특히 중요하다. P95 및 P99 지연 시간과 같은 백분위수 기반 측정(Percentile-Based Measurement)은 높은 요구량을 가진 작업 부하에서 성능 변동성(Performance Variability)을 보여준다. 모니터링(Monitoring)에는 대기열 깊이(Queue Depth), 캐시 활용률(Cache Utilization), 가속기 점유율(Accelerator Occupancy), 네트워크 지연(Network Delay), 요청 실패(Request Failure)가 포함되어야 한다. 이러한 측정 지표는 엔지니어가 병목 현상을 식별하고 서비스 수준 목표(Service-Level Objective, SLO)의 충족 여부를 지속적으로 관리할 수 있도록 한다.

저지연 서빙은 실행 속도(Execution Speed)를 향상시키는 동시에 생성 품질(Generation Quality), 보안(Security), 운영 신뢰성(Operational Reliability)을 유지해야 한다. 적극적인 양자화(Aggressive Quantization), 문맥 축소(Context Reduction), 모델 라우팅은 적절한 검증(Validation) 없이 적용될 경우 정확도 저하(Accuracy Degradation)를 발생시킬 수 있다. 따라서 대표적인 벤치마크(Benchmark)는 실제 트래픽 패턴(Traffic Pattern)과 배포 조건(Deployment Condition)에서 지연 시간, 처리량(Throughput), 추론 정확도(Reasoning Accuracy), 사실적 일관성(Factual Consistency), 에너지 소비량(Energy Consumption), 요청당 비용(Cost per Request)을 측정해야 한다.

궁극적으로 저지연 LLM 서빙은 모델 최적화(Model Optimization), KV 캐시 관리(KV Cache Management), 양자화 추론, 추측 디코딩, 연속 배치 처리, 분산 실행(Distributed Execution), 인프라 오케스트레이션(Infrastructure Orchestration)을 하나의 통합 서빙 아키텍처(Unified Serving Architecture)로 결합한다. 이러한 접근 방식의 목적은 단순히 토큰 생성 속도(Token Generation Speed)를 극대화하는 것이 아니라 운영 제약 조건(Operational Constraint) 내에서 예측 가능하고 응답성이 높은 지능(Responsive Intelligence)을 제공하는 것이다. 이러한 역량은 실제 운영 수준의 대규모 언어 모델 운영(Production-Grade LLMOps)을 실현하기 위한 필수적인 기술적 기반(Technical Foundation)을 구축한다.
