# AI Coprocessor

[English](#english) | [Русский](#русский)

## English

**An intelligent coprocessor for large language models.**

A research project developing a heterogeneous collection of specialized intelligent tools that run on ordinary CPUs and offload work from large neural networks. Not a replacement for an LLM, but an assistant that understands instructions, answers simple questions, searches information, filters large text collections, uses tools and learns from verified experience.

### Objective

Minimize computation per correctly completed task. Delegate complex reasoning to a large LLM and repetitive operations to specialized algorithms. Target platform: Linux, x86-64, AVX2, older Xeon CPUs, CPU-only, with independent tasks potentially distributed across home PCs.

### Initial concept (research 001)

| Component | Candidate |
|---|---|
| Language core | RWKV |
| Alternatives | Mamba, Hymba, small Transformer |
| Search | BM25 / SPLADE |
| Filtering | LLMLingua-2 |
| Action selection | Vowpal Wabbit / contextual bandits |
| Memory | External index and skill library |
| Tools | MCP |
| Complex tasks | Large LLM |

Learning is divided into memory updates, online router learning and separate periodic language-core fine-tuning. Updating all weights after every request is unnecessary.

### Current concept (research 002)

We do not select a single best architecture. The large LLM acts as a manager; specialized models and algorithms are executors with independent MCP interfaces.

| Role | Candidates |
|---|---|
| Predictor and pattern analyst | N-gram, PPM, CTW |
| Archiver | PAQ |
| Recognizer | Weightless NN |
| Observer and forecaster | Reservoir Computing, NGRC |
| Simulator | FNO |
| Event and stream analyst | LSTM, Mamba |
| Assistant | RWKV |
| Executor | Hymba |
| Expert | Transformer |
| Search, filtering, routing | BM25, SPLADE, LLMLingua-2, Vowpal Wabbit |
| Memory and exact operations | SQLite, Python, C, Bash |

Roles are hypotheses, not proven optima. RWKV is no longer a mandatory central language core.

### Research catalog

| No. | Research | Description | Status |
|---|---|---|---|
| 001 | [CPU-efficient adaptive AI coprocessor](research/001-cpu-efficient-adaptive-ai-coprocessor.en.md) | From weather forecasting and statistical language models to RWKV, Mamba, Hymba, search, filtering, routing and continual learning. Comparative tables, scientific sources, hypotheses and architecture selection. | Analytical review |
| 002 | [Assigning roles to AI architectures](research/002-heterogeneous-ai-tool-roles.en.md) | Specialized executors, tool interfaces, 10 GB log analysis scenario and heterogeneous architecture. | Engineering hypothesis |
| 003 | [Continual development and plasticity](research/003-continual-plasticity.en.md) | CBP, Replay, O-LoRA, Nested Learning, CatBoost, 100/1,000/10,000-cycle tests. | Review and plan |
| 004 | [Adaptive CPU/GPU allocation](research/004-adaptive-cpu-scheduling.en.md) | Xeon/RTX 3050 observations, threads, memory and parallel executors. | Observations and hypotheses |
| 005 | [Model catalog and benchmark](research/005-model-catalog-and-benchmark.en.md) | 13 architectures, ready-made weights and engines, test automation. | Plan |
| 006 | [AI computational optimization methodology](research/006-computational-optimization-methodology.en.md) | Full Forecaster experience: RAM-only, I/O, profiling, 11 mistakes and 18 optimization steps. | Observations and methodology |
| 007 | [Experience-driven AI](research/007-experience-driven-ai.en.md) | Learning from own and others' errors; ExpeL, Agent-R, Sentry, XferAgent, AgentHER. | Review and plan |
| 008 | [TTT-MLP practical applications](research/008-ttt-mlp-practical-applications.en.md) | CPU measurements, adaptive stream prediction, limitations and validation plan. | Local observations and hypotheses |
| 009 | [Reasoning–Generation Decoupling](research/009-reasoning-generation-decoupling.en.md) | Delegate verbalization of completed reasoning to a small model. | Engineering hypothesis |
| 010 | [Fundamental intellectual operations](research/010-fundamental-intellectual-operations.en.md) | Minimum sufficient compute per operation; classification and validation plan. | Engineering hypothesis |
| 011 | [Ternary weights and step control](research/011-ternary-step-neural-network.md) | C11/AVX2, MLP and structured zero-block skipping | Experiment |
| 012 | [Hybrid ternary autotuning](research/012-hybrid-ternary-autotuning.md) | Automatic format and kernel selection, CUDA-ready | CPU experiment |

### Topics covered in research 001

- Dynamical-system forecasting: LIM, Reservoir Computing, NGRC, ConvLSTM, FNO, FourCastNet.
- Inexpensive token prediction: N-gram, PPM, CTW, PAQ, Weightless NN, ESN.
- Generative architectures: LSTM, RWKV, Mamba, Hymba, Transformer, FNet (encoder).
- Large corpus processing: BEIR, BM25, SPLADE, LLMLingua-2.
- Delegation and learning: RouteLLM, Vowpal Wabbit, Voyager, ExpeL, SkillCraft (candidate for verification), LoRA, QLoRA, MeZO.

### Three optimization directions

1. Select a specialized executor for each task.
2. Adaptively allocate computational resources among executors.
3. Continually acquire skills while retaining plasticity and previous knowledge.

### Methodology

When developing engines, apply [methodology 006](research/006-computational-optimization-methodology.en.md): first eliminate unnecessary work, copying and writes, then tune device selection, thread count and vectorization. Measure stages separately and verify correctness.

Start with the end goal → find existing research → formulate a hypothesis → seek supporting and contradictory evidence → select a solution → only then experiment. Record published results, our predictions and original measurements separately.

### Status

December 14, 2026 — the initial concept from research 001 was revised: research 002 proposes heterogeneous executors instead of a single language core. Research 003–005 covers plasticity, CPU/GPU observations and automated benchmark planning. No controlled coprocessor tests yet; the related user experiment is documented separately. AVX2 advantage and scientific novelty require verification.

---

## Русский

**Интеллектуальный сопроцессор для больших языковых моделей.**

Исследовательский проект по созданию гетерогенного набора специализированных интеллектуальных инструментов, которые работают на обычном CPU и разгружают большую нейросеть. Не замена LLM, а помощник: понимает инструкции, отвечает на простые вопросы, ищет информацию, фильтрует большие массивы текста, использует инструменты и учится на проверенном опыте.

### Цель

Минимизировать вычисления на одну корректно выполненную задачу. Сложные рассуждения делегировать большой LLM, повторяющиеся операции — специализированным алгоритмам. Целевая платформа: Linux, x86-64, AVX2, старые Xeon, CPU-only, возможность распределения независимых задач между домашними ПК.

### Первоначальная концепция (исследование 001)

| Компонент | Кандидат |
|---|---|
| Языковое ядро | RWKV |
| Альтернативы | Mamba, Hymba, малый Transformer |
| Поиск | BM25 / SPLADE |
| Фильтрация | LLMLingua-2 |
| Выбор действий | Vowpal Wabbit / contextual bandits |
| Память | Внешний индекс и библиотека навыков |
| Инструменты | MCP |
| Сложные задачи | Большая LLM |

Обучение разделено на обновление памяти, потоковое обучение маршрутизатора и отдельное периодическое дообучение языкового ядра. Не требуется изменять все веса после каждого запроса.

### Текущая концепция (исследование 002)

Не выбираем единственную лучшую архитектуру. Большая LLM выступает руководителем, а специализированные модели и алгоритмы — исполнителями с независимыми интерфейсами MCP.

| Роль | Кандидаты |
|---|---|
| Предсказатель и аналитик закономерностей | N-gram, PPM, CTW |
| Архиватор | PAQ |
| Распознаватель | Weightless NN |
| Наблюдатель и прогнозист | Reservoir Computing, NGRC |
| Симулятор | FNO |
| Аналитик событий и потоков | LSTM, Mamba |
| Помощник | RWKV |
| Исполнитель | Hymba |
| Эксперт | Transformer |
| Поиск, фильтрация, маршрутизация | BM25, SPLADE, LLMLingua-2, Vowpal Wabbit |
| Память и точные операции | SQLite, Python, C, Bash |

Роли — гипотезы, а не доказанные оптимумы. Языковое ядро RWKV больше не является обязательным центром системы.

### Каталог исследований

| № | Исследование | Описание | Статус |
|---|---|---|---|
| 001 | [Архитектура адаптивного ИИ-сопроцессора для CPU](research/001-cpu-efficient-adaptive-ai-coprocessor.md) | От методов прогнозирования погоды и статистических языковых моделей до RWKV, Mamba, Hymba, поиска, фильтрации, маршрутизации и непрерывного обучения. Сравнительные таблицы, научные источники, гипотезы и выбор архитектуры. | Аналитический обзор |
| 002 | [Распределение ролей между архитектурами ИИ](research/002-heterogeneous-ai-tool-roles.md) | Каталог специализированных исполнителей, интерфейсы инструментов, сценарий анализа 10 ГБ логов и переход к гетерогенной архитектуре. | Инженерная гипотеза |
| 003 | [Непрерывное развитие и пластичность](research/003-continual-plasticity.md) | CBP, Replay, O-LoRA, Nested Learning, CatBoost, тесты 100/1000/10000 циклов. | Обзор и план |
| 004 | [Адаптивное распределение CPU/GPU](research/004-adaptive-cpu-scheduling.md) | Наблюдения Xeon/RTX 3050, потоки, память, параллельные исполнители. | Наблюдения и гипотезы |
| 005 | [Каталог моделей и тестовый стенд](research/005-model-catalog-and-benchmark.md) | 13 архитектур, готовые веса и движки, автоматизация тестов. | План |
| 006 | [Методология оптимизации вычислений ИИ](research/006-computational-optimization-methodology.md) | Полный практический опыт Forecaster: RAM-only, I/O, профилирование, 11 ошибок и 18 шагов оптимизации. | Наблюдения и методология |
| 007 | [ИИ на основе опыта](research/007-experience-driven-ai.md) | Обучение на своих и чужих ошибках; ExpeL, Agent-R, Sentry, XferAgent, AgentHER. | Обзор и план |
| 008 | [Практическое применение TTT-MLP](research/008-ttt-mlp-practical-applications.md) | Замеры CPU, адаптивное прогнозирование потоков, ограничения и план проверки. | Наблюдения и гипотезы |
| 009 | [Разделение рассуждения и генерации](research/009-reasoning-generation-decoupling.md) | Делегирование формулировки готового решения малой модели. | Инженерная гипотеза |
| 010 | [Фундаментальные операции интеллекта](research/010-fundamental-intellectual-operations.md) | Минимальная достаточная мощность для каждой операции, классификация и план проверки. | Инженерная гипотеза |
| 011 | [Троичные веса и управление шагом](research/011-ternary-step-neural-network.md) | C11/AVX2, MLP, структурный пропуск блоков | Эксперимент |
| 012 | [Гибридный автотюнер](research/012-hybrid-ternary-autotuning.md) | Выбор FP32/INT8/packed2 по слоям и размеру, CUDA-стенд | Эксперимент CPU |

#### Направления, рассмотренные в исследовании 001

- Прогнозирование динамических систем: LIM, Reservoir Computing, NGRC, ConvLSTM, FNO, FourCastNet.
- Дешёвое прогнозирование токенов: N-gram, PPM, CTW, PAQ, Weightless NN, ESN.
- Генеративные архитектуры: LSTM, RWKV, Mamba, Hymba, Transformer, FNet (энкодер).
- Обработка больших корпусов: BEIR, BM25, SPLADE, LLMLingua-2.
- Делегирование и обучение: RouteLLM, Vowpal Wabbit, Voyager, ExpeL, SkillCraft (кандидат для проверки), LoRA, QLoRA, MeZO.

### Три направления оптимизации

1. Выбор специализированного исполнителя для каждой задачи.
2. Адаптивное распределение вычислительных ресурсов между исполнителями.
3. Непрерывное приобретение навыков с сохранением пластичности и старых знаний.

### Методология

При разработке движков применять [методологию 006](research/006-computational-optimization-methodology.md): сначала исключать ненужную работу, копирование и запись, затем подбирать устройство, потоки и векторизацию. Измерять этапы отдельно и проверять корректность.

Начинаем с конечной цели → ищем существующие исследования → формулируем гипотезу → ищем подтверждения и опровержения → выбираем решение → только затем проводим эксперимент. Отдельно фиксируем результаты авторов, наши прогнозы и собственные измерения.

### Статус

14 декабря 2026 г. — первоначальная концепция исследования 001 пересмотрена: исследование 002 предлагает набор разнородных исполнителей вместо единственного языкового ядра. Добавлены исследования 003–005: пластичность, наблюдения по CPU/GPU и план автоматического стенда. Собственных контролируемых тестов сопроцессора пока нет; смежный эксперимент пользователя задокументирован отдельно. Преимущество на AVX2 и научная новизна всей системы требуют проверки.


## FNA — постоянная функция, сменяемая рабочая память (16.12.2026)
[Каноническая спецификация FNA/1](https://github.com/denis-linux/AGI/blob/main/FUNCTIONAL-NEUROPROCESSOR-ARCHITECTURE.md). Нейропроцессор сохраняет основную функцию и проверенные базовые навыки, но получает новый доступный опыт. LLM2 управляет рабочей памятью: KEEP/EVICT/LOAD, выбор источников, детализация, поиск пробелов. Контроллер проверяет права, оригиналы, закреплённые факты и бюджет. EVICT исключает из prompt, не удаляет архив. Для недостатка информации — запрос памяти, для недостатка способности — обращение к специалисту. Простой поиск и проверенный алгоритм могут использовать программный fast path. Это способ снабжения текущих алгоритмов опытом, не изменение их назначения, не изменение весов и не новая реализация. Проверка кандидатов и ограничения остаются обязательными.

## HSI/1 — semantic coprocessor research candidate
[Canonical architecture](https://github.com/denis-linux/AGI/blob/main/SEMANTIC-INTELLIGENCE.md). Compare CPU dictionary lookup, typed semantic handles, frequency/Markov next-concept prediction and small-model selection before large LLM generation. Preserve original definitions, slots, version checks and fallback. Measure actual end-to-end tokens, quality, latency, RAM and energy. Proposed, not implemented.

## IFA/SLA — offloading and timely decisions
[Canonical architecture](https://github.com/denis-linux/AGI/blob/main/INTELLIGENCE-FIRST-ARCHITECTURE.md): offload service work, benchmark verified end-to-end decisions before deadlines; compare reactive and adaptive lookahead. No removal of necessary reasoning or safeguards. Proposed.
