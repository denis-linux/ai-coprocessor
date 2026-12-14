# 005. Каталог готовых моделей и автоматический тестовый стенд

Цель: использовать готовые реализации, проверять каждую архитектуру на назначенной роли, не обучать всё с нуля.

| Архитектура | Кандидат | Обучение | Тест |
|---|---|---|---|
| N-gram | [KenLM](https://github.com/kpu/kenlm) | Корпус; не online из коробки | Следующая команда |
| PPM | [PyPPMd](https://github.com/miurahr/pyppmd) | Адаптивное | Сжатие; прогноз требует отдельного интерфейса |
| CTW | [Реализации](https://github.com/topics/context-tree-weighting) | Адаптивное | Вероятность события |
| PAQ | [PAQ8PX](https://github.com/hxim/paq8px) | Адаптивное | Сжатие без потерь |
| Weightless NN | [WiSARD](https://github.com/IAZero/wisardpkg) | На своих данных | Классификация ошибок |
| Reservoir | [ReservoirPy](https://github.com/reservoirpy/reservoirpy) | Readout | Аномалии |
| NGRC | [Код авторов](https://github.com/quantinfo/ng-rc-paper-code) | На данных | Временные ряды |
| FNO | [NeuralOperator](https://github.com/neuraloperator/neuraloperator) | По физической задаче | Симуляция |
| LSTM | [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) | Обычно требуется | События |
| RWKV | [RWKV-7 0.4B](https://huggingface.co/fla-hub/rwkv7-0.4B-world) | Кандидат с весами | Ответы |
| Mamba | [130M](https://huggingface.co/state-spaces/mamba-130m) | Базовые веса | Последовательности |
| Hymba | [1.5B Instruct](https://huggingface.co/nvidia/Hymba-1.5B-Instruct) | Веса | Вызов функций |
| Transformer | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Веса | Контрольная модель |

Ссылки — кандидаты из обсуждения, доступность, лицензии, точные ревизии и CPU runtime необходимо проверить. Базовые веса не гарантируют instruction following. Размер только весов FP16/INT4: Mamba 260/65 МБ, RWKV 800/200 МБ, Qwen около 980/245 МБ, Hymba 3000/750 МБ; INT4 теоретический, не гарантия наличия формата.

## Стенд
Hardware Detection → Model Downloader → Model Runner → Functional Benchmark → CPU Autotuning → Parallel Benchmark → Report Generator (JSON/CSV/HTML). Изолировать зависимости, фиксировать версии и хеши, проверять ошибки скачивания, сохранять отчёты и не скрывать пропуски. CPU-first; GPU опционально. Использовать методику 004.

Предлагаемая структура: install.sh, run.sh, benchmark.sh, engines/ (13 адаптеров), datasets/, scheduler/, models/, results/. Целевой интерфейс: `bash benchmark.sh --all --auto-tune` (ещё не реализован).

Первый этап: N-gram, Reservoir, Mamba 130M, RWKV 400M, Qwen 500M. Hymba после проверки CPU. Для каждой роли сравнить с простым алгоритмом и подходящим эталоном; не сравнивать несопоставимые метрики разных задач. Добавить Plasticity Benchmark из исследования 003.

Статус: план, модели не скачаны, скрипты не созданы, тесты не запускались.
